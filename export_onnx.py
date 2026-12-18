#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.net_torch import (
    Network, infer_encoder_kernel_size, infer_encoder_num_blocks, infer_decoder_use_decode_conv,
    infer_channel_widths,
)

# same defaults as run_benchmark_pytorch.py/tile_infer.py's KSigma(...) instantiation
# (Reno 10x noise calibration); overridable via --k-coeff/--b-coeff/--anchor/--v for a
# different sensor's calibration.
DEFAULT_K_COEFF = [0.0005995267, 0.00868861]
DEFAULT_B_COEFF = [7.11772e-7, 6.514934e-4, 0.11492713]
DEFAULT_ANCHOR = 1600.0
DEFAULT_V = 959.0


def parse_args():
    parser = argparse.ArgumentParser(description="Export a trained PMRID PyTorch checkpoint to a fixed-shape ONNX graph")
    parser.add_argument('model', type=Path, help='path to the pytorch checkpoint (state_dict), e.g. models/torch_pretrained.ckp')
    parser.add_argument('--output', type=Path, default=None, help='output .onnx path; defaults to <model>_<dtype>_<height>x<width>[_ksigma].onnx next to the checkpoint')
    parser.add_argument('--height', type=int, default=256, help='network input height (in RGGB-plane space) baked into the exported graph; must be a multiple of 16 (the network downsamples 16x via 4 encoder stages, each stride-2; the matching ConvTranspose2d decoder stages upsample back exactly, so 16 -- not 32 -- is the true architectural minimum, confirmed empirically). Going well below the 256 default costs quality for a different reason: at e.g. height=16 the bottleneck feature map is 1x1, losing nearly all spatial context')
    parser.add_argument('--width', type=int, default=256, help='network input width (in RGGB-plane space) baked into the exported graph; must be a multiple of 16 (see --height)')
    parser.add_argument('--opset', type=int, default=13, help='ONNX opset version')
    parser.add_argument(
        '--dtype', type=str, default='fp32', choices=['fp32', 'fp16', 'int8'],
        help="data type for the exported graph's weights and input/output tensors. fp32 is the "
             "normal export. fp16 exports fp32 first, then casts the *exported graph* (weights + "
             "tensor dtypes) to float16 as a separate graph-rewrite step -- CPU PyTorch has no fast "
             "fp16 Conv2d kernel, so the model is never actually run in fp16 during export/tracing. "
             "Resize/Upsample nodes (the decoder's upsample op) are explicitly kept out of "
             "onnxconverter_common's float16 block list and run natively in fp16 -- its default "
             "would otherwise wrap every Resize in 3 Cast nodes (fp16 in/out), measured as a real "
             "bottleneck on the ai_vp target; the 'scales' input is patched back to its original "
             "float32 constant since ONNX requires that regardless of Resize's own X/Y dtype. "
             "int8 is a reserved placeholder, see below.",
    )
    parser.add_argument(
        '--bake-ksigma', action='store_true',
        help="also export the ISO-dependent KSigma normalize/denormalize affine transform "
             "(run_benchmark_pytorch.py's KSigma) into the graph, instead of leaving it to be "
             "applied externally in numpy. When set, the exported graph takes a *second* input "
             "'iso' (a 1-element tensor) alongside 'input', and internally does "
             "normalize(iso) -> network -> denormalize(iso). ISO stays a genuine runtime input "
             "either way (never baked in as a fixed constant) -- this flag only decides whether "
             "the affine math itself lives inside the graph or in the calling script.",
    )
    parser.add_argument('--k-coeff', type=float, nargs=2, default=DEFAULT_K_COEFF, metavar=('A', 'B'), help='KSigma K(iso) = A*iso + B (only used with --bake-ksigma)')
    parser.add_argument('--b-coeff', type=float, nargs=3, default=DEFAULT_B_COEFF, metavar=('A', 'B', 'C'), help='KSigma Sigma(iso) = A*iso^2 + B*iso + C (only used with --bake-ksigma)')
    parser.add_argument('--anchor', type=float, default=DEFAULT_ANCHOR, help='KSigma anchor ISO the network was trained at (only used with --bake-ksigma)')
    parser.add_argument('--v', type=float, default=DEFAULT_V, help='KSigma V normalization constant (only used with --bake-ksigma)')
    parser.add_argument('--dummy-iso', type=float, default=3200.0, help='ISO value used for the trace/verification dummy input (only used with --bake-ksigma); any value works since ISO is a real graph input, not baked in -- this just needs to be a realistic, non-anchor value so verification actually exercises the affine transform (at iso==anchor it collapses to the identity)')
    return parser.parse_args()


def load_net(model_path: Path) -> Network:
    state_dict = torch.load(str(model_path), map_location='cpu')
    # auto-detect encoder_kernel_size/encoder_num_blocks/decoder_use_decode_conv/
    # channel_widths from the checkpoint itself -- see run_benchmark_pytorch.py::Denoiser
    # for the same fix and why it's needed.
    net = Network(
        encoder_kernel_size=infer_encoder_kernel_size(state_dict),
        encoder_num_blocks=infer_encoder_num_blocks(state_dict),
        decoder_use_decode_conv=infer_decoder_use_decode_conv(state_dict),
        channel_widths=infer_channel_widths(state_dict),
    )
    net.load_state_dict(state_dict)
    return net.eval()


class KSigmaModule(nn.Module):
    """Traceable torch port of run_benchmark_pytorch.py's KSigma. K(iso)/Sigma(iso) are
    evaluated with plain tensor ops (Horner form of the same low-degree polynomials
    np.poly1d would compute) so torch.onnx.export can trace them like any other op --
    there's no python-level branching on iso's *value*, only on `inverse` (fixed per
    call site at trace time, not a runtime input)."""

    def __init__(self, k_coeff, b_coeff, anchor: float, v: float):
        super().__init__()
        self.k_coeff = k_coeff
        self.b_coeff = b_coeff
        self.anchor = anchor
        self.v = v

    def _K(self, iso):
        a, b = self.k_coeff
        return a * iso + b

    def _Sigma(self, iso):
        a, b, c = self.b_coeff
        return a * iso ** 2 + b * iso + c

    def forward(self, img_01, iso, inverse: bool):
        k, sigma = self._K(iso), self._Sigma(iso)
        k_a, sigma_a = self._K(self.anchor), self._Sigma(self.anchor)

        cvt_k = k_a / k
        cvt_b = (sigma / (k ** 2) - sigma_a / (k_a ** 2)) * k_a

        img = img_01 * self.v
        if not inverse:
            img = img * cvt_k + cvt_b
        else:
            img = (img - cvt_b) / cvt_k
        return img / self.v


class NetworkWithKSigma(nn.Module):
    """Wraps Network with KSigmaModule so the exported graph does the full
    normalize -> denoise -> denormalize pipeline, given the tile and its ISO."""

    def __init__(self, net: Network, ksigma: KSigmaModule, inp_scale=256.0):
        super().__init__()
        self.net = net
        self.ksigma = ksigma
        self.inp_scale = inp_scale

    def forward(self, rggb_01, iso):
        x = self.ksigma(rggb_01, iso, inverse=False) * self.inp_scale
        pred = self.net(x) / self.inp_scale
        return self.ksigma(pred, iso, inverse=True)


def main():
    opt = parse_args()

    if opt.dtype == 'int8':
        print(
            "--dtype int8 is not implemented yet: int8 needs calibration-based post-training "
            "quantization (representative raw RGGB tiles + a scale/zero-point calibration pass, "
            "e.g. via onnxruntime.quantization.quantize_static), not a plain dtype cast like fp16. "
            "Export fp32 or fp16 here first, then run that separate quantization step on it."
        )
        return

    for dim_name, dim in (('height', opt.height), ('width', opt.width)):
        if dim % 16 != 0:
            raise ValueError(f'--{dim_name} must be a multiple of 16 (network downsamples 4x by 2x each stage), got {dim}')

    net = load_net(opt.model)
    # PMRID's network operates on 4-channel RGGB planes, not raw bayer or 3-channel RGB
    dummy_rggb = torch.randn(1, 4, opt.height, opt.width, dtype=torch.float32)

    if opt.bake_ksigma:
        ksigma = KSigmaModule(opt.k_coeff, opt.b_coeff, opt.anchor, opt.v)
        model = NetworkWithKSigma(net, ksigma).eval()
        dummy_iso = torch.tensor([opt.dummy_iso], dtype=torch.float32)
        dummy_args = (dummy_rggb, dummy_iso)
        input_names = ['input', 'iso']
    else:
        model = net
        dummy_args = (dummy_rggb,)
        input_names = ['input']

    suffix = '_ksigma' if opt.bake_ksigma else ''
    output_path = opt.output or opt.model.with_name(f'{opt.model.stem}_{opt.dtype}_{opt.height}x{opt.width}{suffix}.onnx')

    # Always trace/export in float32 (see --dtype help above for why); for --dtype fp16 we
    # export to a temp fp32 file first, then convert that graph to fp16 and remove the temp file.
    export_path = output_path if opt.dtype == 'fp32' else output_path.with_suffix('.fp32tmp.onnx')
    torch.onnx.export(
        model, dummy_args, str(export_path),
        input_names=input_names, output_names=['output'],
        opset_version=opt.opset,
        dynamo=False,  # this graph is static (no control flow); skip the dynamo exporter to avoid the extra onnxscript dependency
    )

    if opt.dtype == 'fp16':
        import onnx
        from onnxconverter_common import float16 as onnx_float16
        model_fp32 = onnx.load(str(export_path))
        # onnxconverter_common's DEFAULT_OP_BLOCK_LIST keeps Resize/Upsample themselves in
        # float32 unconditionally (a blanket default -- some runtimes historically lacked fp16
        # Resize kernels -- not something specific to this graph's nearest-neighbor resize),
        # which wraps every DecoderStage.upsample's Resize in 3 Cast nodes (fp16->fp32 in,
        # fp32->fp16 out) measured as a real bottleneck on the ai_vp target. Resize's own X/Y
        # tensors support float16 per the ONNX spec, so drop Resize/Upsample from the block
        # list to let them convert like any other op.
        block_list = set(onnx_float16.DEFAULT_OP_BLOCK_LIST) - {'Resize', 'Upsample'}
        # Resize's 'scales' input must stay tensor(float) regardless of X/Y's dtype (a separate
        # ONNX type constraint) -- keep each Resize's scales-producing Constant out of the
        # conversion so its own value stays float32.
        name_to_node = {out: n for n in model_fp32.graph.node for out in n.output}
        scales_producer_names = []
        for n in model_fp32.graph.node:
            if n.op_type == 'Resize' and len(n.input) > 2 and n.input[2]:
                producer = name_to_node.get(n.input[2])
                if producer is not None:
                    scales_producer_names.append(producer.name)
        model_fp16 = onnx_float16.convert_float_to_float16(
            model_fp32, keep_io_types=False,
            op_block_list=list(block_list), node_block_list=scales_producer_names,
        )
        # The node_block_list above only keeps the scales Constant's own value in float32 --
        # convert_float_to_float16 still force-casts that value to float16 before feeding it to
        # the (now-unblocked) Resize node, which is exactly backwards. Patch the graph by hand:
        # point each Resize's scales input straight at the original float32 Constant and drop
        # the now-redundant Cast.
        name_to_node = {out: n for n in model_fp16.graph.node for out in n.output}
        redundant_cast_names = set()
        for n in model_fp16.graph.node:
            if n.op_type == 'Resize' and len(n.input) > 2 and n.input[2]:
                cast_node = name_to_node.get(n.input[2])
                if cast_node is not None and cast_node.op_type == 'Cast':
                    n.input[2] = cast_node.input[0]
                    redundant_cast_names.add(cast_node.name)
        remaining_nodes = [n for n in model_fp16.graph.node if n.name not in redundant_cast_names]
        del model_fp16.graph.node[:]
        model_fp16.graph.node.extend(remaining_nodes)
        onnx.save(model_fp16, str(output_path))
        export_path.unlink()

    ksigma_note = f', ksigma baked in (iso is a graph input)' if opt.bake_ksigma else ''
    print(f'Exported to {output_path} (dtype={opt.dtype}, shape=1x4x{opt.height}x{opt.width}{ksigma_note})')

    # verify the exported graph reproduces the PyTorch (float32) output, within the dtype's precision
    import onnxruntime as ort
    sess = ort.InferenceSession(str(output_path), providers=['CPUExecutionProvider'])
    onnx_dtype = np.float16 if opt.dtype == 'fp16' else np.float32
    feed = {'input': dummy_rggb.numpy().astype(onnx_dtype)}
    if opt.bake_ksigma:
        feed['iso'] = dummy_iso.numpy().astype(onnx_dtype)
    onnx_out = sess.run(None, feed)[0]
    with torch.no_grad():
        torch_out = model(*dummy_args).numpy()
    diff = np.abs(onnx_out.astype(np.float64) - torch_out.astype(np.float64)).max()
    print(f'ONNX ({opt.dtype}) vs PyTorch float32 max abs diff: {diff:.3e}')


if __name__ == '__main__':
    main()

# vim: ts=4 sw=4 sts=4 expandtab
