#!/usr/bin/env python3
"""Train the "减通道数" (channel-width reduction) probe (see light_and_ai_vp.md's "减通道数：
实操方案与第一版探测" section for the light/ai_vp side's dummy-truncated structural probe this
follows up on, and PMRID_arch_mod.md's "当前（Combo B 之后）网络结构通道数一览" section for the
base channel table this scales): full network, nothing frozen, warm-started from the current
best Combo B checkpoint (models/checkpoints_comboB/epoch_best_186.ckp).

Originally tried as a single blanket --channel-scale (0.75) applied to every affected layer
(enc2/enc3/enc4's out+mid widths, encdec, dec1/dec2/dec3's out widths) -- that run's real PSNR
cost was unacceptable (PMRID_arch_mod.md 第26节). The per-layer zero-training sensitivity
analysis that followed (第28节) found most of those layers were never actually safe to scale
uniformly -- only `enc3_out`/`enc3_mid`/`dec1_out` tolerate a 50% cut with negligible cost; the
rest (`enc2_out`/`enc2_mid`/`dec2_out`/`dec3_out`) are genuinely sensitive and should be left
at their original width. This script now defaults to exactly that non-uniform combination (第28
节"方案1") via --channel-scale-overrides, rather than a single scale applied everywhere --
pass --channel-scale-overrides with different DIM=SCALE pairs to try a different combination
(see models/net_torch.py::_CHANNEL_SCALE_BASE_WIDTHS for the full list of valid dimension
names), with --channel-scale still controlling the scale for any dimension NOT named in the
overrides (default 1.0, i.e. untouched).

Same convention as train_comboB_pytorch.py (and train_blockdrop_pytorch.py/
train_dw3x3_pytorch.py/train_resize_upsample_pytorch.py before it): a new dedicated script per
architecture probe, reusing train_pytorch.py's/train_resize_upsample_pytorch.py's existing
helpers rather than modifying either of them, and reusing the same per-epoch instrumentation
(every-epoch checkpoint + auto-updating best-checkpoint + epoch_history.csv with mean_loss and
the R/Gr/Gb/B channel-bias check).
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
    compute_channel_widths, crop_channel_weights,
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
                         default=Path('models/checkpoints_comboB/epoch_best_186.ckp'),
                         help='checkpoint to warm-start from -- its encoder depthwise weights '
                              'get center-cropped to --encoder-kernel-size, encoder blocks '
                              'truncated to --encoder-num-blocks, decoder decode_conv(s) '
                              'dropped per --disable-decode-conv, and finally every '
                              'channel_scale-affected tensor cropped to the new (floored-to-16) '
                              'widths. Ignored if --resume-ckp is given.')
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
                              'Default [2,2,1,1] matches --init-ckp\'s own architecture (Combo B, '
                              'already adopted), not a further change here.')
    parser.add_argument('--disable-decode-conv', nargs='*', default=['dec1'],
                         choices=['dec1', 'dec2', 'dec3', 'dec4'],
                         help='which DecoderStage(s) to drop decode_conv entirely -- default '
                              '[dec1] matches --init-ckp\'s own architecture (Combo B, already '
                              'adopted), not a further change here.')
    parser.add_argument('--channel-scale', type=float, default=1.0,
                         help='width multiplier for any channel_scale-affected dim NOT named '
                              'in --channel-scale-overrides -- see models/net_torch.py::'
                              'compute_channel_widths for the full list of affected dims and '
                              'why conv0/enc1/dec4-output/out0/out1 are excluded entirely. '
                              'Default 1.0 (untouched) since the non-uniform overrides below '
                              'already cover the only dims found safe to scale.')
    parser.add_argument('--channel-scale-overrides', nargs='*', default=[
        'enc3_out=0.5', 'enc3_mid=0.5', 'dec1_out=0.5',
    ], metavar='DIM=SCALE', help='per-dimension scale overrides, e.g. "enc3_out=0.5" -- takes '
                              'precedence over --channel-scale for the named dim. Each scaled '
                              'width is floored to the nearest multiple of 16 (`light`\'s '
                              'depthwise codegen requires Co %% 16 == 0 -- see light_and_ai_vp.'
                              'md\'s "减通道数" section for how this constraint was discovered). '
                              'Default is PMRID_arch_mod.md 第28节"方案1": only the three dims '
                              'the per-layer sensitivity analysis found safe to cut (每个代价都 '
                              '<0.1dB on dataset/benchmark at this fraction), everything else '
                              'left at its original width.')
    parser.add_argument('--batch-size', default=4, type=int)
    parser.add_argument('--ckp-dir', default=Path('models/checkpoints_channelscale_partial'), type=Path,
                         help='default is a NEW directory, distinct from the earlier uniform-'
                              '0.75x run\'s models/checkpoints_channelscale/ -- this is a '
                              'different architecture (non-uniform widths), not a continuation '
                              'of that run, and must not share/overwrite its epoch_N.ckp files.')
    parser.add_argument('--learning-rate', dest='lr', default=1e-4, type=float,
                         help='same order of magnitude as the Combo B/blockdrop/dw3x3/'
                              'ResizeUpsample warm-started fine-tunes before this one -- see '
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
    channel_scale_overrides = {}
    for item in args.channel_scale_overrides:
        dim_name, _, scale_str = item.partition('=')
        channel_scale_overrides[dim_name] = float(scale_str)
    channel_widths = compute_channel_widths(args.channel_scale, overrides=channel_scale_overrides)

    net = Network(
        encoder_kernel_size=args.encoder_kernel_size,
        encoder_num_blocks=tuple(args.encoder_num_blocks),
        decoder_use_decode_conv=decoder_use_decode_conv,
        channel_widths=channel_widths,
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
        init_sd = crop_channel_weights(init_sd, net.state_dict())
        net.load_state_dict(init_sd, strict=True)
        tqdm.write(f"warm-started from {args.init_ckp} "
                   f"(encoder truncated to {tuple(args.encoder_num_blocks)} blocks, "
                   f"depthwise kernel {args.encoder_kernel_size}x{args.encoder_kernel_size}, "
                   f"decode_conv disabled for {args.disable_decode_conv}, "
                   f"channel_scale={args.channel_scale} overrides={channel_scale_overrides} "
                   f"-> {channel_widths})")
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
