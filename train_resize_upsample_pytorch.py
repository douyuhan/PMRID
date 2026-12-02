#!/usr/bin/env python3
"""Fine-tune only the new ResizeUpsample module in each DecoderStage, warm-started from
a checkpoint trained against the OLD ConvTranspose2d architecture (e.g. models/torch_pretrained.ckp).

Context (see PMRID_arch_mod.md 方案A for the full writeup): the original
`DecoderStage.upsample = nn.ConvTranspose2d(in, out, kernel_size=2, stride=2)` measured at
99.6% wait / bandwidth-bound on the target AI SoC. A first attempt replaced it with a
mathematically EXACT reparameterization (pointwise conv + PixelShuffle, see
models/net_torch.py git history / 第11节) -- but `light`'s compiler has no DepthToSpace
support at all (confirmed by an actual `lightc compile` failure), so that graph can't be
deployed. `models/net_torch.py::ResizeUpsample` (1x1 conv + nearest-neighbor resize)
replaces it instead, since ONNX `Resize` (`star.resize`) IS in `light`'s supported-op list
(第12节) -- but unlike PixelShuffle, nearest-neighbor resize is NOT an exact reparameterization
of ConvTranspose2d, so the new `upsample.conv` weights need real training, not just a
tensor conversion.

Scope is narrow by default: everything else in the network (encoder, decode_conv,
proj_conv, out0/out1) is loaded from `--init-ckp` and FROZEN; only the 4 new
`dec{1..4}.upsample.conv` modules are trained. This is meant to adapt just the new op to
its already-converged neighbors, not retrain the network -- consistent with this
project's established practice (QAT/JDD fine-tunes are also narrow, warm-started
adaptations, not from-scratch retrains). The new conv is warm-started via
`ResizeUpsample.from_conv_transpose_avg_tensors` (averages the old ConvTranspose2d's 4
per-sub-position channel-mixing matrices into one) rather than random init, since that's
a much better starting point than scratch, even though it can't be exact (a shared-weight
resize-conv structurally cannot reproduce per-sub-position variation at all).

**`--unfreeze-downstream`** (see PMRID_arch_mod.md 第16节): three independent runs at this
narrow scope (20/85/200 epochs, same hyperparameters, only the noise RNG differs since
this script doesn't seed one) all landed in the same ~39.50-39.58dB band, never closing
the ~0.4-0.5dB gap to the lossless (PixelShuffle) architecture -- i.e. this isn't an
undertrained-epochs problem, it's a structural ceiling: each upsample's output feeds
directly into a FROZEN downstream layer (the next stage's `decode_conv`, or `out0`/`out1`
for `dec4`) that was trained around the old ConvTranspose2d's specific output statistics,
and the frozen layer can't adapt to the new op's slightly different distribution no matter
how long the upsample alone trains. This flag additionally unfreezes `dec2.decode_conv`,
`dec3.decode_conv`, `dec4.decode_conv`, and `out0`/`out1` -- every layer that directly
consumes an upsample's output -- so the network can adapt those statistics-dependent
layers too, instead of only asking the new op to fit around them. (`dec1.decode_conv` and
every stage's `proj_conv` are deliberately left out: they consume `encdec`'s or the
encoder's output, never an upsample's, so they're not downstream of this change at all.)

Data augmentation / KSigma calibration options (--k-coeff/--b-coeff/--iso-range/...) are
shared with train_pytorch.py via add_data_aug_args/build_data_aug_options -- defaults are
the Reno 10x calibration, matching this repo's only actual target sensor.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.benchmark import BenchmarkLoader
from dataset.training_pytorch import CleanRawImages, DataAug
from models.net_torch import Network, ResizeUpsample
from run_benchmark_pytorch import KSigma
from train_pytorch import add_data_aug_args, build_data_aug_options, get_loss_l1
from utils import RawUtils

DECODER_STAGES = ['dec1', 'dec2', 'dec3', 'dec4']

# fixed real test sample used for the cheap per-epoch R/Gr/Gb/B channel-bias check (see
# PMRID_arch_mod.md 方案A -- a B-channel raw-domain bias this small gets amplified ~2.8x by
# this sample's own WB gain into a visible dark-region color cast). This is NOT a substitute
# for the full dataset/benchmark PSNR/SSIM evaluation (too slow to run every epoch, ~5-12min);
# it's a cheap (~1-2s), single-image proxy specifically for tracking this one failure mode
# epoch-to-epoch.
BIAS_CHECK_BENCHMARK = Path('dataset/test/meta_info.json')
BIAS_CHECK_SAMPLE = '260409_real_NT_HDR_off_dyn_0005_256x_4'


def load_bias_check_sample(benchmark_json: Path, sample_name: str):
    """Returns (input_bayer_canonical_rggb, iso, crop_bounds) for the fixed bias-check
    sample -- computed once before training, reused every epoch."""
    loader = BenchmarkLoader(benchmark_json)
    for input_bayer, gt_bayer, meta in loader:
        if sample_name in meta.name:
            canonical = RawUtils.to_canonical_rggb(input_bayer, pattern=meta.bayer_pattern)
            H, W = canonical.shape
            y0, y1 = int(H * 0.02), int(H * 0.18)
            x0, x1 = int(W * 0.30), int(W * 0.60)
            y0, y1, x0, x1 = y0 - y0 % 2, y1 - y1 % 2, x0 - x0 % 2, x1 - x1 % 2
            return canonical, meta.ISO, (y0, y1, x0, x1)
    raise ValueError(f'sample {sample_name!r} not found in {benchmark_json}')


def compute_channel_bias(net, input_canonical, iso, ksigma, inp_scale, device, crop_bounds):
    """Runs `net` (whatever its current training state is) on the fixed bias-check sample,
    exactly like run_benchmark_pytorch.py's Denoiser.run, and returns the (R, Gr, Gb, B)
    raw-domain means over `crop_bounds` -- cheap enough (~1-2s) to call once per epoch."""
    H, W = input_canonical.shape
    ph, pw = (32 - ((H // 2) % 32)) // 2, (32 - ((W // 2) % 32)) // 2
    bayer_01 = np.pad(input_canonical, [(2 * ph, 2 * ph), (2 * pw, 2 * pw)], mode='reflect')
    rggb = RawUtils.bayer2rggb(bayer_01).clip(0, 1)
    inp_rggb_01 = rggb.transpose(2, 0, 1)[np.newaxis]
    inp_rggb = ksigma(inp_rggb_01, iso) * inp_scale

    was_training = net.training
    net.eval()
    with torch.no_grad():
        inp_t = torch.from_numpy(np.ascontiguousarray(inp_rggb, dtype=np.float32)).to(device)
        pred_t = net(inp_t)[0] / inp_scale
        pred = pred_t.cpu().numpy().transpose(1, 2, 0)
    if was_training:
        net.train()

    pred = ksigma(pred, iso, inverse=True)
    pred = pred[ph:-ph, pw:-pw]
    pred_bayer = RawUtils.rggb2bayer(pred)

    y0, y1, x0, x1 = crop_bounds
    crop = pred_bayer[y0:y1, x0:x1]
    return (
        float(crop[0::2, 0::2].mean()),
        float(crop[0::2, 1::2].mean()),
        float(crop[1::2, 0::2].mean()),
        float(crop[1::2, 1::2].mean()),
    )


def load_warmstart(net: Network, init_ckp: Path):
    """Load `init_ckp` (old ConvTranspose2d architecture) into `net` (new ResizeUpsample
    architecture): everything except the 4 upsample modules loads directly via
    `load_state_dict`; those 4 get warm-started from the old ConvTranspose2d weights via
    `from_conv_transpose_avg_tensors`. Asserts the missing/unexpected keys from the
    non-strict load are *exactly* the expected set -- same "verify, don't assume" pattern
    as NetworkDemosaic.from_pretrained / train_qat_pytorch.py's extract_float_state_dict.
    """
    old_sd = dict(torch.load(init_ckp, map_location='cpu'))

    ct_tensors = {}
    for stage in DECODER_STAGES:
        w_key, b_key = f'{stage}.upsample.weight', f'{stage}.upsample.bias'
        assert w_key in old_sd and b_key in old_sd, (
            f'{init_ckp} is missing {w_key}/{b_key} -- is this already a ResizeUpsample '
            f'checkpoint? load_warmstart only accepts the OLD ConvTranspose2d architecture.'
        )
        ct_tensors[stage] = (old_sd.pop(w_key), old_sd.pop(b_key))

    missing, unexpected = net.load_state_dict(old_sd, strict=False)
    expected_missing = {f'{s}.upsample.conv.{p}' for s in DECODER_STAGES for p in ('weight', 'bias')}
    assert set(missing) == expected_missing, f'missing keys mismatch: got {set(missing)}, expected {expected_missing}'
    assert not unexpected, f'unexpected keys in checkpoint: {unexpected}'

    for stage in DECODER_STAGES:
        ct_weight, ct_bias = ct_tensors[stage]
        warm = ResizeUpsample.from_conv_transpose_avg_tensors(ct_weight, ct_bias)
        getattr(net, stage).upsample.load_state_dict(warm.state_dict())


#  layers that directly consume some dec{i}.upsample's output (see module docstring for
#  why dec1.decode_conv and every proj_conv are excluded -- they consume encdec's / the
#  encoder's output instead, never an upsample's)
DOWNSTREAM_OF_UPSAMPLE_PREFIXES = ['dec2.decode_conv.', 'dec3.decode_conv.', 'dec4.decode_conv.', 'out0.', 'out1.']


def freeze_except_upsample(net: Network, unfreeze_downstream: bool = False):
    trainable_prefixes = [f'{s}.upsample.conv.' for s in DECODER_STAGES]
    if unfreeze_downstream:
        trainable_prefixes += DOWNSTREAM_OF_UPSAMPLE_PREFIXES

    trainable = []
    for name, param in net.named_parameters():
        if any(name.startswith(p) for p in trainable_prefixes):
            param.requires_grad = True
            trainable.append(name)
        else:
            param.requires_grad = False
    return trainable


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, required=True)
    add_data_aug_args(parser)
    parser.add_argument('--init-ckp', type=Path, default=Path('models/torch_pretrained.ckp'),
                         help='checkpoint (OLD ConvTranspose2d architecture) to warm-start from -- '
                              'ignored if --resume-ckp is given')
    parser.add_argument('--resume-ckp', type=Path, default=None,
                         help='continue training from a checkpoint already in the CURRENT '
                              '(ResizeUpsample) architecture -- e.g. a previous run\'s '
                              'epoch_N.ckp -- instead of warm-starting from --init-ckp. Loaded '
                              'with a plain strict load_state_dict (no averaging/conversion '
                              'needed, unlike --init-ckp). Optimizer momentum is NOT restored '
                              '(checkpoints only ever saved net.state_dict()) -- a minor, '
                              'expected perturbation, not a bug.')
    parser.add_argument('--start-epoch', type=int, default=0,
                         help='epoch number to start counting/logging/naming checkpoints from '
                              '-- set this to (previous run\'s last epoch + 1) when using '
                              '--resume-ckp so epoch numbers and epoch_history.csv stay '
                              'consistent across the combined run instead of restarting at 0')
    parser.add_argument('--resume-best-loss', type=float, default=float('inf'),
                         help='best loss carried over from a previous run (with --resume-ckp) '
                              'so best-checkpoint tracking doesn\'t spuriously reset -- only '
                              'meaningful if the loss is computed the same way as before (same '
                              '--unfreeze-downstream setting across the combined run)')
    parser.add_argument('--resume-best-epoch', type=int, default=None,
                         help='epoch number of the carried-over best checkpoint (e.g. the '
                              'previous run\'s epoch_best_92.ckp -> 92), so that file gets '
                              'cleaned up if this run finds a new best -- leave unset to just '
                              'keep the old best file around even if superseded')
    parser.add_argument('--batch-size', default=4, type=int)
    parser.add_argument('--ckp-dir', default=Path('models/checkpoints_resize_upsample'), type=Path)
    parser.add_argument('--learning-rate', dest='lr', default=1e-4, type=float,
                         help='only the 4 new upsample.conv modules train, everything else is '
                              'frozen -- a higher LR than QAT\'s 1e-5 is reasonable here since '
                              'these params are only warm-started (averaged), not already '
                              'converged for this exact function')
    parser.add_argument('--num-epoch', default=10, type=int)
    parser.add_argument('--save-every', default=1, type=int)
    parser.add_argument('--unfreeze-downstream', action='store_true',
                         help='also unfreeze dec2/dec3/dec4.decode_conv + out0/out1 (every '
                              'layer directly consuming some upsample\'s output), not just '
                              'the 4 new upsample.conv modules -- see module docstring / '
                              'PMRID_arch_mod.md 第16节 for why the narrow (default) scope '
                              'hit a hard ceiling around 39.5dB across 3 independent runs')
    parser.add_argument('--downstream-lr', type=float, default=None,
                         help='separate (smaller) LR for the unfrozen downstream layers -- '
                              'they were part of the original converged checkpoint, unlike '
                              'upsample.conv which only has an approximate warm start, so a '
                              'single shared --learning-rate risks undoing their convergence '
                              'just as fast as it trains the new op. Defaults to --learning-rate '
                              '/ 10 when --unfreeze-downstream is set; ignored otherwise.')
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

    net = Network()
    if args.resume_ckp is not None:
        resume_sd = torch.load(args.resume_ckp, map_location='cpu')
        missing, unexpected = net.load_state_dict(resume_sd, strict=False)
        assert not missing and not unexpected, (
            f'--resume-ckp {args.resume_ckp} is not a current-architecture checkpoint '
            f'(missing={missing}, unexpected={unexpected}) -- use --init-ckp instead if this '
            f'is an OLD ConvTranspose2d checkpoint'
        )
        tqdm.write(f"resumed from {args.resume_ckp} (strict load OK)")
    else:
        load_warmstart(net, args.init_ckp)
    trainable = freeze_except_upsample(net, unfreeze_downstream=args.unfreeze_downstream)
    tqdm.write(f"trainable params: {trainable}")
    net.to(device)

    if args.unfreeze_downstream:
        downstream_lr = args.downstream_lr if args.downstream_lr is not None else args.lr / 10
        upsample_params, downstream_params = [], []
        for name, param in net.named_parameters():
            if not param.requires_grad:
                continue
            if any(name.startswith(p) for p in DOWNSTREAM_OF_UPSAMPLE_PREFIXES):
                downstream_params.append(param)
            else:
                upsample_params.append(param)
        tqdm.write(f"LR groups: upsample.conv={args.lr}, downstream={downstream_lr}")
        optimizer = optim.Adam([
            {'params': upsample_params, 'lr': args.lr},
            {'params': downstream_params, 'lr': downstream_lr},
        ])
    else:
        optimizer = optim.Adam((p for p in net.parameters() if p.requires_grad), lr=args.lr)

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

        save_regular = (epoch % args.save_every == 0)
        is_new_best = epoch_loss < best_loss
        if save_regular or is_new_best:
            net.eval()
            state_dict = net.state_dict()

            if save_regular:
                torch.save(state_dict, args.ckp_dir / f"epoch_{epoch}.ckp")

            if is_new_best:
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
