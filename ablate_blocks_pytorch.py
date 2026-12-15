#!/usr/bin/env python3
"""Per-block ablation PSNR ranking (see PMRID_arch_mod.md / light_and_ai_vp.md's "一个重要的
方法论澄清" section): instead of guessing which stage has the most "spare" block count from a
"most blocks" heuristic (how `enc3`/`enc4` were originally picked), skip each ablatable
residual unit one at a time -- reconnect its residual directly, i.e. pretend that unit's
learned transform were exactly zero -- and measure the resulting PSNR/SSIM drop on a real
benchmark set, with NO retraining. A unit whose ablation costs little PSNR is a genuine
redundancy candidate; this produces a full-network importance ranking instead of a guess.

Ablatable units -- every residual sub-module in models/net_torch.py::Network whose output
shape equals its input shape, so "ablating" it is just replacing its forward with identity:
  - enc{1..4}.{1..num_blocks-1}: every encoder block except each stage's first (stride=2,
    channel-changing) block, which can't be skipped since input/output shapes differ.
  - dec{1..4}.decode_conv: each DecoderStage's own DecoderBlock (in_channels == out_channels,
    a plain residual -- see DecoderStage.__init__).
  - out0: the standalone DecoderBlock right before the final 16->4 conv (out1).
conv0/out1 (dense, channel-changing) and each stage's first encoder block (stride=2,
channel-changing, no residual to fall back on) are never ablatable candidates.

This only answers "is `--encoder-num-blocks [2,2,2,2]`-style block dropping still safe
elsewhere" for the units above -- it does NOT probe decoder sub-splitting (dropping just one
of decode_conv's two internal sub-convs, a differently-shaped change the ai_vp doc explicitly
flags as needing separate splice logic) or channel-count reduction.

Usage:
  conda run -n AIISP_init python ablate_blocks_pytorch.py \
      models/checkpoints_resize_blockdrop/epoch_best_178.ckp \
      --benchmark dataset/test/meta_info.json \
      --out-csv <scratchpad>/ablation_ranking.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import skimage.metrics
from tqdm import tqdm

from run_benchmark_pytorch import Denoiser, KSigma
from dataset.benchmark import BenchmarkLoader
from utils import RawUtils


def list_ablatable_units(net) -> list:
    units = []
    for stage_name in ('enc1', 'enc2', 'enc3', 'enc4'):
        stage = getattr(net, stage_name)
        for block_idx in range(1, len(stage)):
            units.append(f'{stage_name}.{block_idx}')
    for stage_name in ('dec1', 'dec2', 'dec3', 'dec4'):
        units.append(f'{stage_name}.decode_conv')
    units.append('out0')
    return units


def evaluate_psnr_ssim(denoiser: Denoiser, bm_loader: BenchmarkLoader):
    psnrs, ssims = [], []
    for input_bayer, gt_bayer, meta in bm_loader:
        pattern = meta.bayer_pattern
        input_bayer, gt_bayer = RawUtils.to_canonical_rggb(input_bayer, gt_bayer, pattern=pattern)

        pred_bayer = denoiser.run(input_bayer, iso=meta.ISO)

        _, pred_rgb, gt_rgb = RawUtils.bayer2rgb(
            input_bayer, pred_bayer, gt_bayer,
            wb_gain=meta.wb_gain, CCM=meta.CCM,
        )
        _, pred_rgb, gt_rgb = RawUtils.to_canonical_rggb(input_bayer, pred_rgb, gt_rgb, pattern=pattern)

        for x0, y0, x1, y1 in meta.ROIs:
            pred_patch = pred_rgb[y0:y1, x0:x1]
            gt_patch = gt_rgb[y0:y1, x0:x1]
            psnrs.append(float(skimage.metrics.peak_signal_noise_ratio(gt_patch, pred_patch, data_range=1.0)))
            ssims.append(float(skimage.metrics.structural_similarity(gt_patch, pred_patch, channel_axis=-1, data_range=1.0)))

    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path,
                         help='checkpoint to ablate (its own encoder_kernel_size/'
                              'encoder_num_blocks are auto-detected, same as Denoiser)')
    parser.add_argument('--benchmark', type=Path, default=Path('dataset/test/meta_info.json'),
                         help='benchmark.json/meta_info.json to evaluate PSNR/SSIM on')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out-csv', type=Path, default=None,
                         help='optional path to also write the ranking as CSV')
    parser.add_argument('--combo', nargs='+', default=None, metavar='UNIT',
                         help='instead of the full one-at-a-time sweep, ablate ALL of these '
                              'units simultaneously and report just that one combined result '
                              '-- single-unit ablation drops can interact, so this checks '
                              'whether a candidate combination of cheap-looking units is still '
                              'cheap when dropped together, before committing to a real '
                              'retrain of that combination')
    args = parser.parse_args()

    ksigma = KSigma(
        K_coeff=[0.0005995267, 0.00868861],
        B_coeff=[7.11772e-7, 6.514934e-4, 0.11492713],
        anchor=1600,
    )
    denoiser = Denoiser(args.model, ksigma, device=args.device)
    bm_loader = BenchmarkLoader(args.benchmark.resolve())

    units = list_ablatable_units(denoiser.net)
    modules_by_name = dict(denoiser.net.named_modules())

    baseline_psnr, baseline_ssim = evaluate_psnr_ssim(denoiser, bm_loader)
    print(f"baseline (no ablation): PSNR={baseline_psnr:.4f}  SSIM={baseline_ssim:.6f}")

    if args.combo is not None:
        unknown = [u for u in args.combo if u not in modules_by_name]
        if unknown:
            raise SystemExit(f"unknown unit(s) {unknown}; candidates are {units}")
        patched = [modules_by_name[u] for u in args.combo]
        for module in patched:
            module.forward = lambda x: x
        try:
            psnr, ssim = evaluate_psnr_ssim(denoiser, bm_loader)
        finally:
            for module in patched:
                del module.forward
        d_psnr, d_ssim = psnr - baseline_psnr, ssim - baseline_ssim
        print(f"combo {args.combo}: PSNR={psnr:.4f} ({d_psnr:+.4f})  SSIM={ssim:.6f} ({d_ssim:+.6f})")
        return

    print(f"ablating {len(units)} candidate units on {len(bm_loader)} benchmark samples: {units}")

    results = []
    for unit in tqdm(units, desc='ablating'):
        module = modules_by_name[unit]
        module.forward = lambda x: x
        try:
            psnr, ssim = evaluate_psnr_ssim(denoiser, bm_loader)
        finally:
            del module.forward

        d_psnr = psnr - baseline_psnr
        d_ssim = ssim - baseline_ssim
        results.append((unit, psnr, ssim, d_psnr, d_ssim))
        tqdm.write(f"{unit:16s} PSNR={psnr:.4f} ({d_psnr:+.4f})  SSIM={ssim:.6f} ({d_ssim:+.6f})")

    # rank by PSNR drop, least-damaging (most redundant) first
    results.sort(key=lambda r: -r[3])

    print("\n=== ranking (least PSNR drop first = most redundant) ===")
    print(f"{'unit':16s} {'PSNR':>8s} {'dPSNR':>8s} {'SSIM':>10s} {'dSSIM':>10s}")
    for unit, psnr, ssim, d_psnr, d_ssim in results:
        print(f"{unit:16s} {psnr:8.4f} {d_psnr:+8.4f} {ssim:10.6f} {d_ssim:+10.6f}")

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['unit', 'psnr', 'ssim', 'd_psnr', 'd_ssim'])
            w.writerow(['baseline', baseline_psnr, baseline_ssim, 0.0, 0.0])
            for row in results:
                w.writerow(row)
        print(f"\nwrote ranking CSV to {args.out_csv}")


if __name__ == "__main__":
    main()

# vim: ts=4 sw=4 sts=4 expandtab
