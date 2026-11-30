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

Scope is deliberately narrow: everything else in the network (encoder, decode_conv,
proj_conv, out0/out1) is loaded from `--init-ckp` and FROZEN; only the 4 new
`dec{1..4}.upsample.conv` modules are trained. This is meant to adapt just the new op to
its already-converged neighbors, not retrain the network -- consistent with this
project's established practice (QAT/JDD fine-tunes are also narrow, warm-started
adaptations, not from-scratch retrains). The new conv is warm-started via
`ResizeUpsample.from_conv_transpose_avg_tensors` (averages the old ConvTranspose2d's 4
per-sub-position channel-mixing matrices into one) rather than random init, since that's
a much better starting point than scratch, even though it can't be exact (a shared-weight
resize-conv structurally cannot reproduce per-sub-position variation at all).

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

from dataset.training_pytorch import CleanRawImages, DataAug
from models.net_torch import Network, ResizeUpsample
from train_pytorch import add_data_aug_args, build_data_aug_options, get_loss_l1

DECODER_STAGES = ['dec1', 'dec2', 'dec3', 'dec4']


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


def freeze_except_upsample(net: Network):
    trainable = []
    for name, param in net.named_parameters():
        if any(name.startswith(f'{s}.upsample.conv.') for s in DECODER_STAGES):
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
                         help='checkpoint (OLD ConvTranspose2d architecture) to warm-start from')
    parser.add_argument('--batch-size', default=4, type=int)
    parser.add_argument('--ckp-dir', default=Path('models/checkpoints_resize_upsample'), type=Path)
    parser.add_argument('--learning-rate', dest='lr', default=1e-4, type=float,
                         help='only the 4 new upsample.conv modules train, everything else is '
                              'frozen -- a higher LR than QAT\'s 1e-5 is reasonable here since '
                              'these params are only warm-started (averaged), not already '
                              'converged for this exact function')
    parser.add_argument('--num-epoch', default=10, type=int)
    parser.add_argument('--save-every', default=1, type=int)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                         help='defaults to cuda if available, else cpu')
    args = parser.parse_args()

    args.ckp_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    net = Network()
    load_warmstart(net, args.init_ckp)
    trainable = freeze_except_upsample(net)
    tqdm.write(f"trainable params: {trainable}")
    net.to(device)

    optimizer = optim.Adam((p for p in net.parameters() if p.requires_grad), lr=args.lr)

    aug_opts = build_data_aug_options(args)
    train_aug = DataAug(aug_opts, device=device)
    train_ds = CleanRawImages(data_dir=args.data_dir, opts=aug_opts)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    global_step = 0
    best_loss = float('inf')
    best_epoch = None
    for epoch in range(args.num_epoch):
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
        tqdm.write(f"epoch {epoch} mean loss: {epoch_loss:.4f}")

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
