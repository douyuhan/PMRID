#!/usr/bin/env python3
"""Per-layer, zero-training channel-width sensitivity analysis (see light_and_ai_vp.md's "减
通道数：从一刀切倍率到逐层敏感度分析" section, 2026-12-16): the uniform 0.75x channel_scale
probe (PMRID_arch_mod.md 第26节) turned out to have an unacceptable subjective quality cost,
traced to three layers (enc2_mid/dec2_out/dec3_out) that got floored to an effective 0.50x
instead of the intended 0.75x by `light`'s Co%16==0 constraint -- but the deeper lesson was
that a SINGLE blanket ratio applied to every layer was never actually validated per-layer in
the first place; the other layers (enc3/enc4/encdec/dec1) only "looked safe" because they
happened not to hit the 16-alignment floor, not because anyone checked. This script is the
direct channel-count analogue of ablate_blocks_pytorch.py's per-block ablation ranking
(PMRID_arch_mod.md 第24节) -- same "event mask a candidate, measure real PSNR/SSIM on a real
dataset, no retraining" methodology, just at per-dimension/per-channel granularity instead of
per-block.

Method: for each of the 10 channel_scale-affected dimensions (models/net_torch.py::
_CHANNEL_SCALE_BASE_WIDTHS -- enc2/enc3/enc4's out+mid, encdec's out, dec1/dec2/dec3's out),
rank that dimension's channels by the L2 weight norm of whichever conv layer(s) PRODUCE into
that channel space (standard filter-pruning-style importance: a channel whose producing
weight rows are all near-zero carries little signal regardless of how much any downstream
layer tries to read it), then zero out the LEAST important channels (weight + bias, at every
producing layer simultaneously) for several candidate keep-fractions and measure the resulting
PSNR/SSIM drop -- no retraining, no reshaping, just masking rows to zero on a copy of the
already-trained resize_comboB_best186 weights. Zeroing a channel at its point of production is
sufficient to make it truly zero everywhere downstream (conv/depthwise/pointwise are linear
per input channel), so consumer-side weights never need touching.

A dimension/fraction whose PSNR drop is small is a genuine candidate for that fraction's width
reduction; a dimension that's already expensive at the gentlest fraction (0.875x) should
probably not be touched at all. This produces a per-layer "how far can I go" curve instead of
assuming every layer tolerates the same ratio -- exactly the gap the uniform 0.75x probe
exposed.

Important caveat (same one ablate_blocks_pytorch.py's docstring makes for block ablation):
this is diagnostic/ranking data from a checkpoint that was never trained to concentrate
importance into fewer channels -- it answers "which layers are LEAST likely to need their
full width", not "what the real PSNR will be after actually retraining at the chosen widths".
Real training at whatever widths this analysis recommends is still required before adopting
anything (same as every other architecture change in this project).

Usage:
  conda run -n AIISP_init python channel_sensitivity_pytorch.py \
      models/checkpoints_comboB/epoch_best_186.ckp \
      --benchmark dataset/test/meta_info.json dataset/benchmark/benchmark.json \
      --keep-fractions 0.875 0.75 0.625 0.5 \
      --out-csv <scratchpad>/channel_sensitivity.csv
"""
import argparse
import csv
from pathlib import Path

import torch
from tqdm import tqdm

from ablate_blocks_pytorch import evaluate_psnr_ssim
from models.net_torch import _CHANNEL_SCALE_BASE_WIDTHS
from run_benchmark_pytorch import Denoiser, KSigma
from dataset.benchmark import BenchmarkLoader


def get_producer_groups(net, dim_name):
    """Return a list of "groups", where each group is a list of nn.Conv2d modules that
    together produce into one independently-ranked-and-masked channel space. Most
    dimensions are a single group; the *_mid dimensions return one group PER BLOCK in that
    encoder stage, because (unlike *_out) each block's mid-channel activation is its own
    private intermediate tensor, never shared/added across blocks -- but
    models/net_torch.py::Network passes a single shared mid_channels to every block in a
    stage, so a real width reduction would apply the same target width to every block's
    (independently-ranked) mid channels simultaneously, which is what evaluating all of a
    stage's per-block groups together at the same keep-fraction models.
    """
    if dim_name.endswith('_mid'):
        stage = getattr(net, dim_name[:-len('_mid')])
        return [[block.conv1.pointwise] for block in stage]

    if dim_name == 'encdec_out':
        return [[net.encdec.pointwise]]

    # NOTE: this check must come AFTER the 'encdec_out' check above -- 'encdec_out' also
    # starts with 'enc' (it's "enc" + "dec", not an encoder stage), so checking the enc*
    # prefix first would incorrectly route it into getattr(net, 'encdec') with a
    # (nonexistent) `.proj` attribute, since net.encdec is a plain Conv2D Sequential, not
    # an EncoderStage.
    if dim_name.endswith('_out') and dim_name[:-len('_out')] in ('enc2', 'enc3', 'enc4'):
        stage = getattr(net, dim_name[:-len('_out')])
        # block 0's proj is always a real separable conv (stride=2, never Identity -- see
        # EncoderBlock.__init__); every block's conv2.pointwise also writes into this same
        # shared out_channels space (residual-chained, so block i>0's output channel c IS
        # block 0's output channel c, refined by each subsequent block's conv2 contribution).
        producers = [stage[0].proj.pointwise] + [block.conv2.pointwise for block in stage]
        return [producers]

    if dim_name.endswith('_out') and dim_name.startswith('dec'):
        stage = getattr(net, dim_name[:-len('_out')])
        # DecoderStage.forward: x + y, where x = upsample(decode_conv(inp)) and
        # y = proj_conv(skip) -- both upsample.conv (plain nn.Conv2d, the ResizeUpsample's
        # own channel-mixing conv) and proj_conv.pointwise write into the shared output.
        return [[stage.upsample.conv, stage.proj_conv.pointwise]]

    raise ValueError(f'unknown dimension {dim_name!r}')


def rank_channels_ascending(producers) -> torch.Tensor:
    """Combined L2-weight-norm importance score per output channel, summed across every
    producer in the group (several layers can additively write into the same channel) --
    the standard filter-pruning importance metric. Returns channel indices sorted ASCENDING
    (least important first), so the caller can zero a prefix of this to drop the bottom-N."""
    num_channels = producers[0].weight.shape[0]
    scores = torch.zeros(num_channels)
    for m in producers:
        w = m.weight.detach()
        scores += w.reshape(w.shape[0], -1).norm(dim=1)
    return torch.argsort(scores)


def zero_channels(producers, indices):
    """Zero weight+bias row `indices` on every module in `producers`, in place. Returns a
    restore list of (module, original_weight, original_bias) so the caller can undo this
    after evaluation -- this script never permanently modifies the checkpoint on disk."""
    backups = []
    for m in producers:
        backups.append((m, m.weight.data.clone(), m.bias.data.clone() if m.bias is not None else None))
        m.weight.data[indices] = 0
        if m.bias is not None:
            m.bias.data[indices] = 0
    return backups


def restore_channels(backups):
    for m, w, b in backups:
        m.weight.data.copy_(w)
        if b is not None:
            m.bias.data.copy_(b)


def evaluate_dim_at_fraction(net, dim_name, keep_fraction, bm_loader, denoiser):
    groups = get_producer_groups(net, dim_name)
    all_backups = []
    try:
        for producers in groups:
            num_channels = producers[0].weight.shape[0]
            order = rank_channels_ascending(producers)
            num_keep = max(1, round(num_channels * keep_fraction))
            num_zero = num_channels - num_keep
            if num_zero > 0:
                all_backups.extend(zero_channels(producers, order[:num_zero]))
        return evaluate_psnr_ssim(denoiser, bm_loader)
    finally:
        restore_channels(all_backups)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path,
                         help='checkpoint to analyze (its own encoder_kernel_size/'
                              'encoder_num_blocks/decoder_use_decode_conv are auto-detected, '
                              'same as Denoiser) -- should be a checkpoint at channel_scale=1.0 '
                              '(the full, un-shrunk widths), e.g. '
                              'models/checkpoints_comboB/epoch_best_186.ckp')
    parser.add_argument('--benchmark', type=Path, nargs='+',
                         default=[Path('dataset/test/meta_info.json'), Path('dataset/benchmark/benchmark.json')],
                         help='one or more benchmark.json/meta_info.json datasets to evaluate '
                              'on -- cross-checked against each other the same way '
                              'PMRID_arch_mod.md 第24节 cross-checked dataset/test vs '
                              'dataset/benchmark, since a single 8-sample dataset can give a '
                              'noise-dominated ranking for some dimensions')
    parser.add_argument('--keep-fractions', type=float, nargs='+', default=[0.875, 0.75, 0.625, 0.5],
                         help='candidate keep-fractions to test per dimension (e.g. 0.75 keeps '
                              'the top 75%% most important channels, zeroing the bottom 25%%)')
    parser.add_argument('--dims', nargs='+', default=list(_CHANNEL_SCALE_BASE_WIDTHS.keys()),
                         help='which dimensions to analyze -- defaults to all 10 channel_scale-'
                              'affected dimensions (see models/net_torch.py::'
                              '_CHANNEL_SCALE_BASE_WIDTHS)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out-csv', type=Path, default=None,
                         help='optional path to also write the full result table as CSV')
    args = parser.parse_args()

    unknown_dims = [d for d in args.dims if d not in _CHANNEL_SCALE_BASE_WIDTHS]
    if unknown_dims:
        raise SystemExit(f"unknown dimension(s) {unknown_dims}; candidates are {list(_CHANNEL_SCALE_BASE_WIDTHS.keys())}")

    ksigma = KSigma(
        K_coeff=[0.0005995267, 0.00868861],
        B_coeff=[7.11772e-7, 6.514934e-4, 0.11492713],
        anchor=1600,
    )
    denoiser = Denoiser(args.model, ksigma, device=args.device)

    fieldnames = ['dataset', 'dim', 'base_width', 'keep_fraction', 'kept_channels',
                  'psnr', 'ssim', 'd_psnr', 'd_ssim']
    csv_file = None
    csv_writer = None
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        # write incrementally (one row flushed per evaluation, not buffered until the end)
        # -- a full sweep (dims x fractions x datasets) can run for hours, and this way an
        # interrupted run still leaves every result computed so far on disk instead of
        # losing all of it, the same reason every training script in this project saves a
        # checkpoint every epoch rather than only at the end.
        csv_file = open(args.out_csv, 'w', newline='')
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

    try:
        for bm_path in args.benchmark:
            bm_loader = BenchmarkLoader(bm_path.resolve())
            baseline_psnr, baseline_ssim = evaluate_psnr_ssim(denoiser, bm_loader)
            print(f"\n=== {bm_path.name} ({len(bm_loader)} samples) === "
                  f"baseline PSNR={baseline_psnr:.4f} SSIM={baseline_ssim:.6f}")
            if csv_writer is not None:
                csv_writer.writerow({
                    'dataset': bm_path.name, 'dim': 'baseline', 'base_width': '',
                    'keep_fraction': 1.0, 'kept_channels': '',
                    'psnr': baseline_psnr, 'ssim': baseline_ssim, 'd_psnr': 0.0, 'd_ssim': 0.0,
                })
                csv_file.flush()

            for dim_name in tqdm(args.dims, desc=f'{bm_path.name} dims'):
                base_width = _CHANNEL_SCALE_BASE_WIDTHS[dim_name]
                for frac in args.keep_fractions:
                    psnr, ssim = evaluate_dim_at_fraction(denoiser.net, dim_name, frac, bm_loader, denoiser)
                    d_psnr, d_ssim = psnr - baseline_psnr, ssim - baseline_ssim
                    kept = max(1, round(base_width * frac))
                    tqdm.write(
                        f"{dim_name:12s} keep={frac:.3f} ({kept:3d}/{base_width:3d})  "
                        f"PSNR={psnr:.4f} ({d_psnr:+.4f})  SSIM={ssim:.6f} ({d_ssim:+.6f})"
                    )
                    if csv_writer is not None:
                        csv_writer.writerow({
                            'dataset': bm_path.name, 'dim': dim_name, 'base_width': base_width,
                            'keep_fraction': frac, 'kept_channels': kept,
                            'psnr': psnr, 'ssim': ssim, 'd_psnr': d_psnr, 'd_ssim': d_ssim,
                        })
                        csv_file.flush()
    finally:
        if csv_file is not None:
            csv_file.close()
            print(f"\nwrote result table (incrementally, row-by-row) to {args.out_csv}")


if __name__ == "__main__":
    main()

# vim: ts=4 sw=4 sts=4 expandtab
