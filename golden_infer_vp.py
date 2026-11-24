#!/usr/bin/env python3
"""Golden-reference generator for the PMRID -> ai_vp_v0.6.1 deployment
(see ai_vp_v0.6.1/PMRID_plan.md).

This does NOT reimplement tile_infer.py's pipeline -- it reuses its verified
pieces directly (RawUtils.to_canonical_rggb/bayer2rggb/rggb2bayer, the
KSigma class with the same K/B/anchor coefficients, and tile_infer's own
tile_positions/ownership_bounds tiling math), and only adds dump hooks so
every stage's numeric value is written to disk. Run this in the SAME Python
environment you already use for tile_infer.py (needs torch/cv2/skimage per
requirements.txt, in addition to onnx/onnxruntime) -- not the ai_vp repo's
lean `vp` conda env, which only has onnx/onnxruntime and is not meant to
carry PMRID's full training-side dependency stack.

Output layout, per processed sample, under --out-dir/<sample-name>/:
  meta.json                              -- ISO/pattern/tile grid/ksigma coeffs/tile list
  stage_input_bayer01_canonical.npy      -- fp32, post to_canonical_rggb, pre margin-pad
  stage_rggb01.npy                       -- fp32, post margin-pad + bayer2rggb + clip
  stage_rggb_normalized.npy              -- fp32, post KSigma-normalize * inp_scale (network's own input domain, full frame)
  tile_{i:02d}_{j:02d}_input.npy         -- fp16 (1,4,tile_h,tile_w), EXACT bytes fed to the ONNX session
  tile_{i:02d}_{j:02d}_output.npy        -- fp16 (1,4,tile_h,tile_w), EXACT bytes returned by the ONNX session
  stage_pred_rggb_normalized.npy         -- fp32, stitched tile outputs, pre un-scale
  stage_pred_rggb01.npy                  -- fp32, post /inp_scale + KSigma-denormalize + margin crop
  stage_pred_bayer01_canonical.npy       -- fp32, post rggb2bayer (still in canonical-RGGB orientation)

The tile_*.npy pair is the actual unit to bit-compare the VP-side C/RVM/RVV
forward pass against: feed tile_NN_MM_input.npy's bytes into the VP kernel
and diff its output against tile_NN_MM_output.npy. The stage_*.npy arrays
let you validate the pre/post-processing (KSigma, bayer2rggb, mirror pad)
independently of the network itself, against ai_denoise_hw.cpp's math.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from utils import RawUtils
from dataset.benchmark import BenchmarkLoader
from run_benchmark_pytorch import KSigma
import tile_infer as ti

# Same literal coefficients tile_infer.py's main() constructs KSigma with --
# these are PMRID's dataset-wide calibrated noise-model coefficients, not
# specific to this ONNX export, so they're duplicated here rather than
# imported (tile_infer.py doesn't expose them as a separate constant).
KSIGMA_K_COEFF = [0.0005995267, 0.00868861]
KSIGMA_B_COEFF = [7.11772e-7, 6.514934e-4, 0.11492713]
KSIGMA_ANCHOR = 1600
INP_SCALE = 256.0


def tiled_infer_rggb_dump(sess, input_name, rggb, tile_h, tile_w, margin, np_dtype, dump_dir):
    """Same tiling/stitching scheme as tile_infer.tiled_infer_rggb, but also
    saves each tile's exact (1, 4, tile_h, tile_w) ONNX input/output tensor."""
    H, W = rggb.shape[:2]

    pad_h, pad_w = max(0, tile_h - H), max(0, tile_w - W)
    if pad_h or pad_w:
        rggb = np.pad(rggb, [(0, pad_h), (0, pad_w), (0, 0)], mode='reflect')
    Hp, Wp = rggb.shape[:2]

    stride_h = max(tile_h - 2 * margin, 1)
    stride_w = max(tile_w - 2 * margin, 1)
    ys = ti.tile_positions(Hp, tile_h, stride_h)
    xs = ti.tile_positions(Wp, tile_w, stride_w)
    y_bounds = ti.ownership_bounds(ys, tile_h, Hp)
    x_bounds = ti.ownership_bounds(xs, tile_w, Wp)

    out = np.zeros((Hp, Wp, 4), np.float32)
    tiles_meta = []
    for i, y0 in enumerate(ys):
        for j, x0 in enumerate(xs):
            tile_in = rggb[y0:y0 + tile_h, x0:x0 + tile_w].transpose(2, 0, 1)[np.newaxis].astype(np_dtype)
            tile_out = sess.run(None, {input_name: tile_in})[0]

            np.save(dump_dir / f'tile_{i:02d}_{j:02d}_input.npy', tile_in)
            np.save(dump_dir / f'tile_{i:02d}_{j:02d}_output.npy', tile_out)

            oy0, oy1 = y_bounds[i], y_bounds[i + 1]
            ox0, ox1 = x_bounds[j], x_bounds[j + 1]
            tile_out_hwc = tile_out[0].transpose(1, 2, 0).astype(np.float32)
            out[oy0:oy1, ox0:ox1] = tile_out_hwc[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]

            tiles_meta.append({
                'i': i, 'j': j, 'y0': int(y0), 'x0': int(x0),
                'ownership': [int(oy0), int(oy1), int(ox0), int(ox1)],
            })

    grid_info = f'{len(ys)}x{len(xs)} tiles (tile {tile_h}x{tile_w}, margin {margin}, stride {stride_h}x{stride_w})'
    return out[:H, :W], grid_info, tiles_meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--onnx', type=Path, default=Path('models/torch_pretrained_fp16_256x256.onnx'))
    p.add_argument('--benchmark', type=Path, default=Path('dataset/test/meta_info.json'))
    p.add_argument('--out-dir', type=Path, default=Path('golden_out'))
    p.add_argument('--margin', type=int, default=32, help='same meaning as tile_infer.py --margin')
    p.add_argument('--sample-index', type=int, default=0, help='first meta_info.json entry to process')
    p.add_argument('--num-samples', type=int, default=1, help='how many consecutive entries to process')
    args = p.parse_args()

    sess = ort.InferenceSession(str(args.onnx), providers=['CPUExecutionProvider'])
    assert len(sess.get_inputs()) == 1 and len(sess.get_outputs()) == 1, \
        'this script assumes a plain single-input/single-output graph (no --bake-ksigma, no --jdd)'
    input_name = sess.get_inputs()[0].name
    onnx_dtype = sess.get_inputs()[0].type
    assert onnx_dtype == 'tensor(float16)', f'expected an fp16-I/O ONNX graph, got {onnx_dtype}'
    tile_h, tile_w = sess.get_inputs()[0].shape[2:]

    ksigma = KSigma(K_coeff=KSIGMA_K_COEFF, B_coeff=KSIGMA_B_COEFF, anchor=KSIGMA_ANCHOR)

    loader = BenchmarkLoader(args.benchmark.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (input_bayer, gt_bayer, meta) in enumerate(loader):
        if idx < args.sample_index:
            continue
        if idx >= args.sample_index + args.num_samples:
            break

        sample_dir = args.out_dir / meta.name
        sample_dir.mkdir(parents=True, exist_ok=True)

        pattern = meta.bayer_pattern
        input_bayer_canonical = RawUtils.to_canonical_rggb(input_bayer, pattern=pattern)

        pad = args.margin
        bayer_01 = np.pad(input_bayer_canonical, [(2 * pad, 2 * pad), (2 * pad, 2 * pad)], mode='reflect')
        rggb_01 = RawUtils.bayer2rggb(bayer_01).clip(0, 1)
        rggb_norm = (ksigma(rggb_01, meta.ISO) * INP_SCALE).astype(np.float32)

        np.save(sample_dir / 'stage_input_bayer01_canonical.npy', input_bayer_canonical.astype(np.float32))
        np.save(sample_dir / 'stage_rggb01.npy', rggb_01.astype(np.float32))
        np.save(sample_dir / 'stage_rggb_normalized.npy', rggb_norm)

        pred_rggb_norm, grid_info, tiles_meta = tiled_infer_rggb_dump(
            sess, input_name, rggb_norm, tile_h, tile_w, args.margin, ti.NP_DTYPE['fp16'], sample_dir,
        )
        np.save(sample_dir / 'stage_pred_rggb_normalized.npy', pred_rggb_norm)

        pred_rggb_01 = ksigma(pred_rggb_norm / INP_SCALE, meta.ISO, inverse=True)
        pred_rggb_01 = pred_rggb_01[pad:-pad, pad:-pad]
        pred_bayer_canonical = RawUtils.rggb2bayer(pred_rggb_01)
        np.save(sample_dir / 'stage_pred_rggb01.npy', pred_rggb_01.astype(np.float32))
        np.save(sample_dir / 'stage_pred_bayer01_canonical.npy', pred_bayer_canonical.astype(np.float32))

        meta_out = {
            'name': meta.name,
            'ISO': meta.ISO,
            'bayer_pattern': pattern,
            'raw_bitWidth': meta.raw_bitWidth,
            'shape': list(meta.shape),
            'margin': args.margin,
            'tile_h': tile_h,
            'tile_w': tile_w,
            'inp_scale': INP_SCALE,
            'grid_info': grid_info,
            'tiles': tiles_meta,
            'ksigma': {'K_coeff': KSIGMA_K_COEFF, 'B_coeff': KSIGMA_B_COEFF, 'anchor': KSIGMA_ANCHOR},
            'note': ('stage_*_canonical arrays are in to_canonical_rggb space (the '
                     f'{pattern} -> RGGB flip for this sample has already been applied); '
                     'tile_*_input/output.npy are the exact fp16 bytes fed to/read from the '
                     'ONNX session, pre-stitching.'),
        }
        (sample_dir / 'meta.json').write_text(json.dumps(meta_out, indent=2))
        print(f'[{meta.name}] ISO={meta.ISO} pattern={pattern} {grid_info} -> {sample_dir}')


if __name__ == '__main__':
    main()

# vim: ts=4 sw=4 sts=4 expandtab
