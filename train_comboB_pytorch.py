#!/usr/bin/env python3
"""Train the "Combo B" deep-redundancy probe (see PMRID_arch_mod.md's per-block ablation
section for how these candidates were selected, and light_and_ai_vp.md's "逐 block 消融候选的
cycle 数探测" section for the light/ai_vp side's dummy structural-bypass compile+cycle
validation this follows up on): full network, nothing frozen, warm-started from the current
best block-drop checkpoint (models/checkpoints_resize_blockdrop/epoch_best_178.ckp) with:

  - enc3/enc4 each truncated from 2 blocks down to 1 (models/net_torch.py::drop_encoder_blocks,
    same mechanism as the earlier [2,2,4,4]->[2,2,2,2] change, just carried one block further
    to [2,2,1,1]) -- the "enc3.1"/"enc4.1" units from the ablation ranking.
  - dec1's decode_conv dropped entirely, replaced with nn.Identity()
    (models/net_torch.py::drop_decoder_decode_conv) -- the "dec1.decode_conv" unit.

This is "Combo B" = Combo A (enc4.1 + dec1.decode_conv, near-lossless on both
dataset/test and dataset/benchmark in the ablation) + enc3.1 (a small but real cost on both
datasets) -- light's dummy structural-bypass probe found Combo B's extra cycle win (another
3.69% on top of Combo A's 2.71%) worth testing against real PSNR, which is what this script
does. Combo A itself is not trained separately here -- if Combo B's real PSNR cost turns out
too large, Combo A (drop only enc3.1 from --encoder-num-blocks, i.e. pass [2,2,2,1] instead of
[2,2,1,1], and keep the same dec1 drop) is the fallback, re-run with that flag.

Same convention as train_blockdrop_pytorch.py (and train_dw3x3_pytorch.py/
train_resize_upsample_pytorch.py before it): a new dedicated script per architecture probe,
reusing train_pytorch.py's/train_resize_upsample_pytorch.py's existing helpers rather than
modifying either of them, and reusing the same per-epoch instrumentation (every-epoch
checkpoint + auto-updating best-checkpoint + epoch_history.csv with mean_loss and the
R/Gr/Gb/B channel-bias check).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.training_pytorch import CleanRawImages, DataAug
from models.net_torch import (
    Network, crop_encoder_depthwise_weights, drop_encoder_blocks, drop_decoder_decode_conv,
)
from run_benchmark_pytorch import KSigma
from train_pytorch import add_data_aug_args, build_data_aug_options, get_loss_l1
from train_resize_upsample_pytorch import (
    BIAS_CHECK_BENCHMARK, BIAS_CHECK_SAMPLE, load_bias_check_sample, compute_channel_bias,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, required=True)
    add_data_aug_args(parser)
    parser.add_argument('--init-ckp', type=Path,
                         default=Path('models/checkpoints_resize_blockdrop/epoch_best_178.ckp'),
                         help='checkpoint to warm-start from -- its encoder depthwise weights '
                              'get center-cropped to --encoder-kernel-size (no-op if already '
                              'that size), its encoder blocks truncated to '
                              '--encoder-num-blocks, and its decoder decode_conv(s) dropped '
                              'per --disable-decode-conv. Ignored if --resume-ckp is given.')
    parser.add_argument('--resume-ckp', type=Path, default=None,
                         help='continue training from a checkpoint already at the CURRENT '
                              'architecture flags -- e.g. a previous (interrupted) run\'s '
                              'epoch_N.ckp -- instead of warm-starting from --init-ckp. Loaded '
                              'with a plain strict load_state_dict, no conversion needed.')
    parser.add_argument('--start-epoch', type=int, default=0,
                         help='epoch number to start counting/logging/naming checkpoints from '
                              '-- set to (previous run\'s last completed epoch + 1) when using '
                              '--resume-ckp so epoch numbers and epoch_history.csv stay '
                              'consistent across the combined run instead of restarting at 0')
    parser.add_argument('--resume-best-loss', type=float, default=float('inf'),
                         help='best loss carried over from a previous run (with --resume-ckp) '
                              'so best-checkpoint tracking doesn\'t spuriously reset')
    parser.add_argument('--resume-best-epoch', type=int, default=None,
                         help='epoch number of the carried-over best checkpoint (e.g. a '
                              'previous run\'s epoch_best_92.ckp -> 92), so that file gets '
                              'cleaned up if this run finds a new best')
    parser.add_argument('--encoder-kernel-size', type=int, default=3,
                         help='kernel size of the encoder depthwise convs -- see '
                              'models/net_torch.py::Network. Default 3 matches --init-ckp\'s '
                              'own architecture (the already-adopted dw3x3 change), not a '
                              'further change here.')
    parser.add_argument('--encoder-num-blocks', type=int, nargs=4, default=[2, 2, 1, 1],
                         metavar=('ENC1', 'ENC2', 'ENC3', 'ENC4'),
                         help='block count per encoder stage -- see models/net_torch.py::Network. '
                              'Default [2,2,1,1] is Combo B (enc3/enc4 each truncated one '
                              'further block, from the already-adopted [2,2,2,2]); pass '
                              '[2,2,2,1] for Combo A instead (drop only enc4.1, keep enc3.1).')
    parser.add_argument('--disable-decode-conv', nargs='*', default=['dec1'],
                         choices=['dec1', 'dec2', 'dec3', 'dec4'],
                         help='which DecoderStage(s) to drop decode_conv entirely (replaced '
                              'with nn.Identity) -- see models/net_torch.py::drop_decoder_'
                              'decode_conv. Default [dec1] matches both Combo A and Combo B '
                              '(light_and_ai_vp.md\'s 2026-12-14 section) -- dec1.decode_conv '
                              'was near-lossless on both dataset/test and dataset/benchmark in '
                              'the ablation ranking (PMRID_arch_mod.md 第24节).')
    parser.add_argument('--batch-size', default=4, type=int)
    parser.add_argument('--ckp-dir', default=Path('models/checkpoints_comboB'), type=Path)
    parser.add_argument('--learning-rate', dest='lr', default=1e-4, type=float,
                         help='same order of magnitude as the dw3x3/blockdrop/ResizeUpsample '
                              'warm-started fine-tunes before this one -- see '
                              'PMRID_arch_mod.md\'s QAT section for why a 10x larger LR was '
                              'tried and made things worse elsewhere')
    parser.add_argument('--num-epoch', default=200, type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                         help='defaults to cuda if available, else cpu')
    parser.add_argument('--bias-check-benchmark', type=Path, default=BIAS_CHECK_BENCHMARK,
                         help='benchmark.json/meta_info.json used for the per-epoch R/Gr/Gb/B '
                              'channel-bias check (see PMRID_arch_mod.md 方案A)')
    parser.add_argument('--bias-check-sample', default=BIAS_CHECK_SAMPLE,
                         help='sample name (substring match against meta.name) within '
                              '--bias-check-benchmark to run the per-epoch bias check on')
    args = parser.parse_args()

    args.ckp_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    decoder_use_decode_conv = tuple(
        stage not in args.disable_decode_conv for stage in ('dec1', 'dec2', 'dec3', 'dec4')
    )

    net = Network(
        encoder_kernel_size=args.encoder_kernel_size,
        encoder_num_blocks=tuple(args.encoder_num_blocks),
        decoder_use_decode_conv=decoder_use_decode_conv,
    )
    if args.resume_ckp is not None:
        resume_sd = torch.load(args.resume_ckp, map_location='cpu')
        net.load_state_dict(resume_sd, strict=True)
        tqdm.write(f"resumed from {args.resume_ckp} (strict load OK)")
    else:
        init_sd = torch.load(args.init_ckp, map_location='cpu')
        init_sd = drop_encoder_blocks(init_sd, tuple(args.encoder_num_blocks))
        init_sd = crop_encoder_depthwise_weights(init_sd, args.encoder_kernel_size)
        init_sd = drop_decoder_decode_conv(init_sd, decoder_use_decode_conv)
        net.load_state_dict(init_sd, strict=True)
        tqdm.write(f"warm-started from {args.init_ckp} "
                   f"(encoder truncated to {tuple(args.encoder_num_blocks)} blocks, "
                   f"depthwise kernel {args.encoder_kernel_size}x{args.encoder_kernel_size}, "
                   f"decode_conv disabled for {args.disable_decode_conv})")
    net.to(device)

    optimizer = optim.Adam(net.parameters(), lr=args.lr)

    aug_opts = build_data_aug_options(args)
    train_aug = DataAug(aug_opts, device=device)
    train_ds = CleanRawImages(data_dir=args.data_dir, opts=aug_opts)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    bias_sample_canonical, bias_sample_iso, bias_crop_bounds = load_bias_check_sample(
        args.bias_check_benchmark, args.bias_check_sample)
    bias_ksigma = KSigma(
        K_coeff=[0.0005995267, 0.00868861],
        B_coeff=[7.11772e-7, 6.514934e-4, 0.11492713],
        anchor=1600,
    )

    epoch_history_path = args.ckp_dir / 'epoch_history.csv'
    if not epoch_history_path.exists():
        with open(epoch_history_path, 'w') as f:
            f.write('epoch,mean_loss,bias_R,bias_Gr,bias_Gb,bias_B\n')

    global_step = 0
    best_loss = args.resume_best_loss
    best_epoch = args.resume_best_epoch
    for epoch in range(args.start_epoch, args.start_epoch + args.num_epoch):
        net.train()
        epoch_losses = []
        for imgs, g_means in tqdm(train_loader, dynamic_ncols=True):
            imgs, gt, norm_k = train_aug.transform(imgs, g_means)

            optimizer.zero_grad()
            pred = net(imgs)
            loss = get_loss_l1(pred, gt, norm_k)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())
            if global_step % 100 == 0:
                tqdm.write(f"clock: {epoch}, loss: {loss.item()}")
            global_step += 1

        epoch_loss = float(np.mean(epoch_losses))
        bias_R, bias_Gr, bias_Gb, bias_B = compute_channel_bias(
            net, bias_sample_canonical, bias_sample_iso, bias_ksigma,
            aug_opts.inp_scale, device, bias_crop_bounds,
        )
        tqdm.write(
            f"epoch {epoch} mean loss: {epoch_loss:.4f}  "
            f"bias R={bias_R:.6f} Gr={bias_Gr:.6f} Gb={bias_Gb:.6f} B={bias_B:.6f}"
        )
        with open(epoch_history_path, 'a') as f:
            f.write(f'{epoch},{epoch_loss},{bias_R},{bias_Gr},{bias_Gb},{bias_B}\n')

        net.eval()
        state_dict = net.state_dict()
        torch.save(state_dict, args.ckp_dir / f"epoch_{epoch}.ckp")

        if epoch_loss < best_loss:
            if best_epoch is not None:
                old_best_path = args.ckp_dir / f"epoch_best_{best_epoch}.ckp"
                if old_best_path.exists():
                    old_best_path.unlink()
            torch.save(state_dict, args.ckp_dir / f"epoch_best_{epoch}.ckp")
            best_loss, best_epoch = epoch_loss, epoch
            tqdm.write(f"new best checkpoint: epoch {epoch}, mean loss {epoch_loss:.4f}")


if __name__ == "__main__":
    main()

# vim: ts=4 sw=4 sts=4 expandtab
