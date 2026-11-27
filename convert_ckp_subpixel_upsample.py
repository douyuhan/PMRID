#!/usr/bin/env python3
"""Convert a PMRID checkpoint trained against the OLD architecture (DecoderStage.upsample
was a plain nn.ConvTranspose2d(in, out, kernel_size=2, stride=2)) into one compatible with
the current models/net_torch.py (DecoderStage.upsample is SubPixelUpsample: a pointwise
Conv2d(in, out*4, 1) + nn.PixelShuffle(2)).

This is a LOSSLESS reparameterization, not a retrain: ConvTranspose2d with kernel_size ==
stride and no padding has zero spatial overlap between output blocks, so it's really just
4 independent pointwise (channel-mixing) maps -- one per sub-pixel position -- interleaved
into the 2x grid, which is exactly what PixelShuffle does. See PMRID_arch_mod.md 方案A for
the full rationale (ConvTranspose measured at 99.6% wait / bandwidth-bound on the target
AI SoC; replacing it with a pointwise conv + pure data-movement op should map more cheaply).

Only the 4 dec1..dec4 `upsample.{weight,bias}` keys are touched; every other key (encoder,
decode_conv, proj_conv, out0/out1, and anything a subclass like NetworkDemosaic adds) is
copied through unchanged -- so this works on any checkpoint built on top of the shared
Network/DecoderStage (base denoise checkpoints, JDD, QAT, ...), not just the one checkpoint
this was first tried on.

Usage:
    conda run -n AIISP_init python convert_ckp_subpixel_upsample.py \\
        models/torch_pretrained.ckp models/torch_pretrained_subpixel.ckp
"""
import argparse

import torch

from models.net_torch import Network

DECODER_STAGES = ['dec1', 'dec2', 'dec3', 'dec4']


def convert_state_dict(sd: dict) -> dict:
    new_sd = dict(sd)
    for stage in DECODER_STAGES:
        w_key = f'{stage}.upsample.weight'
        b_key = f'{stage}.upsample.bias'
        if w_key not in sd:
            # already converted, or this checkpoint doesn't have this stage -- leave as-is
            continue
        weight = sd[w_key]  # ConvTranspose2d layout: (Cin, Cout, 2, 2)
        bias = sd[b_key]    # (Cout,)
        assert weight.dim() == 4 and weight.shape[2:] == (2, 2), \
            f'{w_key} has unexpected shape {tuple(weight.shape)}, expected (Cin, Cout, 2, 2)'
        cin, cout = weight.shape[0], weight.shape[1]

        # oc = co*4 + kh*2 + kw, matching nn.PixelShuffle's expected channel grouping
        new_weight = weight.permute(1, 2, 3, 0).reshape(cout * 4, cin, 1, 1).contiguous()
        new_bias = bias.reshape(cout, 1).expand(cout, 4).reshape(-1).contiguous()

        del new_sd[w_key]
        del new_sd[b_key]
        new_sd[f'{stage}.upsample.conv.weight'] = new_weight
        new_sd[f'{stage}.upsample.conv.bias'] = new_bias
    return new_sd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src', help='old-architecture checkpoint path (state_dict)')
    parser.add_argument('dst', help='output path for the converted checkpoint')
    parser.add_argument('--skip-load-check', action='store_true',
                         help='skip the strict-load sanity check into Network() after conversion '
                              '(needed for checkpoints built on a subclass, e.g. NetworkDemosaic, '
                              'since a plain Network() load would report spurious missing/unexpected keys)')
    args = parser.parse_args()

    sd = torch.load(args.src, map_location='cpu')
    assert isinstance(sd, dict), f'expected a raw state_dict, got {type(sd)}'

    new_sd = convert_state_dict(sd)
    torch.save(new_sd, args.dst)
    print(f'converted {args.src} -> {args.dst}')

    if not args.skip_load_check:
        net = Network()
        missing, unexpected = net.load_state_dict(new_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f'strict load check failed: missing={missing} unexpected={unexpected}\n'
                f'(pass --skip-load-check if {args.src} is built on a Network subclass, e.g. NetworkDemosaic)'
            )
        print('strict load into Network() OK')


if __name__ == '__main__':
    main()
