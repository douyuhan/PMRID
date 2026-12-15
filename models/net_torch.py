#!/usr/bin/env python3
import torch
import torch.nn as nn
from collections import OrderedDict

import numpy as np


def Conv2D(
        in_channels: int, out_channels: int,
        kernel_size: int, stride: int, padding: int,
        is_seperable: bool = False, has_relu: bool = False,
):
    modules = OrderedDict()

    if is_seperable:
        modules['depthwise'] = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride, padding,
            groups=in_channels, bias=False,
        )
        modules['pointwise'] = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1, stride=1, padding=0, bias=True,
        )
    else:
        modules['conv'] = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding,
            bias=True,
        )
    if has_relu:
        modules['relu'] = nn.ReLU()

    return nn.Sequential(modules)


class EncoderBlock(nn.Module):

    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, stride: int = 1, kernel_size: int = 5):
        super().__init__()

        padding = kernel_size // 2
        self.conv1 = Conv2D(in_channels, mid_channels, kernel_size=kernel_size, stride=stride, padding=padding, is_seperable=True, has_relu=True)
        self.conv2 = Conv2D(mid_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, is_seperable=True, has_relu=False)

        self.proj = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels else
            Conv2D(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, is_seperable=True, has_relu=False)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        proj = self.proj(x)

        x = self.conv1(x)
        x = self.conv2(x)

        x = x + proj
        return self.relu(x)


def EncoderStage(in_channels: int, out_channels: int, num_blocks: int, kernel_size: int = 5):

    blocks = [
        EncoderBlock(
            in_channels=in_channels,
            mid_channels=out_channels//4,
            out_channels=out_channels,
            stride=2,
            kernel_size=kernel_size,
        )
    ]
    for _ in range(num_blocks-1):
        blocks.append(
            EncoderBlock(
                in_channels=out_channels,
                mid_channels=out_channels//4,
                out_channels=out_channels,
                stride=1,
                kernel_size=kernel_size,
            )
        )

    return nn.Sequential(*blocks)


class DecoderBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()

        padding = kernel_size // 2
        self.conv0 = Conv2D(
            in_channels, out_channels, kernel_size=kernel_size, padding=padding,
            stride=1, is_seperable=True, has_relu=True,
        )
        self.conv1 = Conv2D(
            out_channels, out_channels, kernel_size=kernel_size, padding=padding,
            stride=1, is_seperable=True, has_relu=False,
        )

    def forward(self, x):
        inp = x
        x = self.conv0(x)
        x = self.conv1(x)
        x = x + inp
        return x


class ResizeUpsample(nn.Module):
    """2x upsample replacing nn.ConvTranspose2d(in, out, kernel_size=2, stride=2),
    via a 1x1 conv (channel mixing) followed by nearest-neighbor resize.

    NOT a lossless reparameterization (unlike the PixelShuffle-based SubPixelUpsample
    tried first -- see PMRID_arch_mod.md 第11节): `light`'s compiler has no DepthToSpace
    support at all (confirmed by an actual `lightc compile` failure), while ONNX `Resize`
    (`star.resize`) is in its supported-op list -- so this needs fine-tuning, not a pure
    weight conversion, but it is the path that's actually known to compile. See 第12节.

    Conv is applied BEFORE the resize (at the lower resolution), not after: for a 1x1
    conv and nearest-neighbor resize, both are linear operators in different domains
    (channel vs. spatial) that commute, so the output is identical either order -- doing
    the conv first operates on 4x fewer pixels, which is strictly cheaper.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, x):
        return self.upsample(self.conv(x))

    @classmethod
    def from_conv_transpose_avg_tensors(cls, ct_weight: torch.Tensor, ct_bias: torch.Tensor) -> 'ResizeUpsample':
        """Approximate (NOT exact, unlike SubPixelUpsample.from_conv_transpose) warm-start,
        from a ConvTranspose2d(kernel_size=2, stride=2)'s raw weight/bias tensors: average
        its 4 per-sub-position channel-mixing matrices into one. This can't reproduce the
        per-sub-position variation a real ConvTranspose2d learned (that capability doesn't
        exist in a shared-weight resize-conv at all), but it's a much better starting point
        for fine-tuning than random init -- it starts from the network's already-learned
        *average* channel-mixing strength instead of from scratch.
        """
        assert ct_weight.dim() == 4 and ct_weight.shape[2:] == (2, 2), \
            f'expected ConvTranspose2d(kernel_size=2) weight (Cin, Cout, 2, 2), got {tuple(ct_weight.shape)}'
        in_channels, out_channels = ct_weight.shape[0], ct_weight.shape[1]
        module = cls(in_channels, out_channels)
        with torch.no_grad():
            # ct_weight: (Cin, Cout, 2, 2) -> mean over (kh, kw) -> (Cout, Cin, 1, 1)
            avg_weight = ct_weight.mean(dim=(2, 3)).permute(1, 0).unsqueeze(-1).unsqueeze(-1).contiguous()
            module.conv.weight.copy_(avg_weight)
            module.conv.bias.copy_(ct_bias.clone())
        return module


class DecoderStage(nn.Module):

    def __init__(self, in_channels: int, skip_in_channels: int, out_channels: int, use_decode_conv: bool = True):
        super().__init__()

        self.decode_conv = DecoderBlock(in_channels, in_channels, kernel_size=3) if use_decode_conv else nn.Identity()
        self.upsample = ResizeUpsample(in_channels, out_channels)
        self.proj_conv = Conv2D(skip_in_channels, out_channels, kernel_size=3, stride=1, padding=1, is_seperable=True, has_relu=True)

    def forward(self, inputs):
        inp, skip = inputs

        x = self.decode_conv(inp)
        x = self.upsample(x)
        y = self.proj_conv(skip)
        return x + y


class Network(nn.Module):

    def __init__(self, encoder_kernel_size: int = 5, encoder_num_blocks=(2, 2, 4, 4),
                 decoder_use_decode_conv=(True, True, True, True)):
        super().__init__()

        self.conv0 = Conv2D(in_channels=4, out_channels=16, kernel_size=3, padding=1, stride=1, is_seperable=False, has_relu=True)
        self.enc1 = EncoderStage(in_channels=16, out_channels=64, num_blocks=encoder_num_blocks[0], kernel_size=encoder_kernel_size)
        self.enc2 = EncoderStage(in_channels=64, out_channels=128, num_blocks=encoder_num_blocks[1], kernel_size=encoder_kernel_size)
        self.enc3 = EncoderStage(in_channels=128, out_channels=256, num_blocks=encoder_num_blocks[2], kernel_size=encoder_kernel_size)
        self.enc4 = EncoderStage(in_channels=256, out_channels=512, num_blocks=encoder_num_blocks[3], kernel_size=encoder_kernel_size)

        self.encdec = Conv2D(in_channels=512, out_channels=64, kernel_size=3, padding=1, stride=1, is_seperable=True, has_relu=True)
        self.dec1 = DecoderStage(in_channels=64, skip_in_channels=256, out_channels=64, use_decode_conv=decoder_use_decode_conv[0])
        self.dec2 = DecoderStage(in_channels=64, skip_in_channels=128, out_channels=32, use_decode_conv=decoder_use_decode_conv[1])
        self.dec3 = DecoderStage(in_channels=32, skip_in_channels=64, out_channels=32, use_decode_conv=decoder_use_decode_conv[2])
        self.dec4 = DecoderStage(in_channels=32, skip_in_channels=16, out_channels=16, use_decode_conv=decoder_use_decode_conv[3])

        self.out0 = DecoderBlock(in_channels=16, out_channels=16, kernel_size=3)
        self.out1 = Conv2D(in_channels=16, out_channels=4, kernel_size=3, stride=1, padding=1, is_seperable=False, has_relu=False)

    def forward(self, inp):

        conv0 = self.conv0(inp)
        conv1 = self.enc1(conv0)
        conv2 = self.enc2(conv1)
        conv3 = self.enc3(conv2)
        conv4 = self.enc4(conv3)

        conv5 = self.encdec(conv4)

        up3 = self.dec1((conv5, conv3))
        up2 = self.dec2((up3, conv2))
        up1 = self.dec3((up2, conv1))
        x = self.dec4((up1, conv0))

        x = self.out0(x)
        x = self.out1(x)

        pred = inp + x
        return pred


_ENCODER_DEPTHWISE_KEY_PREFIXES = ('enc1.', 'enc2.', 'enc3.', 'enc4.')


def infer_encoder_kernel_size(state_dict: dict) -> int:
    """Read back the encoder_kernel_size a checkpoint was trained with, from the spatial
    shape of any one of its encoder depthwise conv weights (they're all the same size --
    see Network.__init__/EncoderStage/EncoderBlock). Lets scripts that load a checkpoint
    (run_benchmark_pytorch.py, export_onnx.py, tile_infer.py, ...) construct a matching
    Network(encoder_kernel_size=...) instead of hardcoding 5.
    """
    for key, value in state_dict.items():
        if key.startswith(_ENCODER_DEPTHWISE_KEY_PREFIXES) and '.depthwise.weight' in key:
            assert value.dim() == 4 and value.shape[2] == value.shape[3], \
                f'expected a square depthwise conv weight, got {key}: {tuple(value.shape)}'
            return value.shape[2]
    raise ValueError('no encoder depthwise conv weight found in this state_dict')


def crop_encoder_depthwise_weights(state_dict: dict, kernel_size: int) -> dict:
    """Warm-start conversion: center-crop every encoder depthwise conv weight in
    `state_dict` down to `kernel_size` (e.g. 5x5 -> 3x3), leaving every other tensor
    untouched. This is the same center-crop technique `light`'s dummy-weight cycle-count
    probe (`scripts/pmrid_dw3x3_probe_surgery.py`) used to confirm the compile/timing
    behavior of this change ahead of real training -- it throws away each learned
    kernel's outer ring, so it's an approximate warm start for fine-tuning, not an exact
    reparameterization (unlike e.g. ResizeUpsample.from_conv_transpose_avg_tensors above,
    which is algebraically exact for its own conversion).
    """
    converted = {}
    for key, value in state_dict.items():
        if (
            key.startswith(_ENCODER_DEPTHWISE_KEY_PREFIXES) and '.depthwise.weight' in key
            and value.dim() == 4 and value.shape[2] > kernel_size
        ):
            old_k = value.shape[2]
            lo = (old_k - kernel_size) // 2
            value = value[:, :, lo:lo + kernel_size, lo:lo + kernel_size].contiguous()
        converted[key] = value
    return converted


def infer_encoder_num_blocks(state_dict: dict) -> tuple:
    """Read back each encoder stage's block count (enc1..enc4) from the highest block
    index present in the checkpoint's own keys, the same auto-detect role
    infer_encoder_kernel_size plays for kernel_size -- lets scripts that load a
    checkpoint construct a matching Network(encoder_num_blocks=...) instead of
    hardcoding (2, 2, 4, 4).
    """
    counts = []
    for prefix in _ENCODER_DEPTHWISE_KEY_PREFIXES:
        indices = {int(key[len(prefix):].split('.', 1)[0]) for key in state_dict if key.startswith(prefix)}
        assert indices, f'no keys found for stage {prefix!r} in this state_dict'
        counts.append(max(indices) + 1)
    return tuple(counts)


def drop_encoder_blocks(state_dict: dict, encoder_num_blocks) -> dict:
    """Warm-start conversion: keep only the first `encoder_num_blocks[i]` blocks of each
    encoder stage enc{i+1} in `state_dict`, dropping the trailing ones -- matching
    `light`'s structural-bypass probe (`scripts/pmrid_block_drop_probe_surgery.py`),
    which drops the LAST blocks of a stage and reconnects the residual chain to whatever
    block is now last. Unlike crop_encoder_depthwise_weights, no tensor VALUES are
    touched -- EncoderStage indexes its blocks 0..num_blocks-1, so the surviving blocks'
    weights are loaded completely unchanged; this is a pure key filter.
    """
    converted = {}
    for key, value in state_dict.items():
        dropped = False
        for stage_idx, prefix in enumerate(_ENCODER_DEPTHWISE_KEY_PREFIXES):
            if key.startswith(prefix):
                block_idx = int(key[len(prefix):].split('.', 1)[0])
                dropped = block_idx >= encoder_num_blocks[stage_idx]
                break
        if not dropped:
            converted[key] = value
    return converted


_DECODER_STAGE_PREFIXES = ('dec1.', 'dec2.', 'dec3.', 'dec4.')


def infer_decoder_use_decode_conv(state_dict: dict) -> tuple:
    """Read back, per DecoderStage, whether its decode_conv is a real DecoderBlock (has
    weights in the checkpoint) or was dropped to nn.Identity (no params at all) -- the
    same auto-detect role infer_encoder_kernel_size/infer_encoder_num_blocks play for the
    encoder side. Lets scripts that load a checkpoint construct a matching
    Network(decoder_use_decode_conv=...) instead of hardcoding all-True.
    """
    return tuple(
        any(key.startswith(prefix + 'decode_conv.') for key in state_dict)
        for prefix in _DECODER_STAGE_PREFIXES
    )


def drop_decoder_decode_conv(state_dict: dict, decoder_use_decode_conv) -> dict:
    """Warm-start conversion: drop every dec{i+1}.decode_conv.* key in `state_dict` for
    stages where decoder_use_decode_conv[i] is False -- matching `DecoderStage`'s own
    use_decode_conv=False -> nn.Identity() (no params to load). Pure key filter, no
    tensor values touched, same spirit as drop_encoder_blocks -- this is exactly the
    light/ai_vp "Combo B" structural-bypass probe's dec1.decode_conv removal
    (see PMRID_arch_mod.md's per-block ablation section), just applied to real weights
    instead of a dummy ONNX graph.
    """
    converted = {}
    for key, value in state_dict.items():
        dropped = any(
            key.startswith(prefix + 'decode_conv.') and not decoder_use_decode_conv[stage_idx]
            for stage_idx, prefix in enumerate(_DECODER_STAGE_PREFIXES)
        )
        if not dropped:
            converted[key] = value
    return converted


if __name__ == "__main__":
    net = Network()
    # img = mge.tensor(np.random.randn(1, 4, 64, 64).astype(np.float32))
    img = torch.randn(1, 4, 64, 64, device=torch.device('cpu'), dtype=torch.float32)
    out = net(img)

    import IPython; IPython.embed()

# vim: ts=4 sw=4 sts=4 expandtab
