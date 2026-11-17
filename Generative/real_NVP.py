"""Multiscale Real NVP for CIFAR-10 with diagnostic visualization.

Train: python relearn/real_NVP.py --epochs 20
Offline demo: python relearn/real_NVP.py --smoke-test
Reference: https://arxiv.org/abs/1605.08803
Importing this file does not train, download data, or change directories.
"""
import argparse
import math
from enum import IntEnum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class MaskType(IntEnum):
    CHECKERBOARD = 0
    CHANNEL_WISE = 1


def dataloader(batch_size=32, data_dir="./data", num_workers=0, download=True):
    """CIFAR-10 loaders; augment training images only."""
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    ])
    train = datasets.CIFAR10(data_dir, train=True, download=download, transform=transform)
    test = datasets.CIFAR10(data_dir, train=False, download=download,
                           transform=transforms.ToTensor())
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers))


def checkerboard_mask(height, width, reverse=False, dtype=torch.float32,
                      device=None, requires_grad=False):
    rows = torch.arange(height, device=device)[:, None]
    cols = torch.arange(width, device=device)[None, :]
    mask = ((rows + cols) % 2).to(dtype)
    if reverse:
        mask = 1 - mask
    return mask.reshape(1, 1, height, width).requires_grad_(requires_grad)


def squeeze_2x2(x, reverse=False, alt_order=False):
    """Invertible space/depth permutation with zero log determinant.

    Default groups spatial offsets per channel. Alternative groups channels
    per offset (top-left, bottom-right, top-right, bottom-left) for splitting.
    """
    if x.ndim != 4:
        raise ValueError("Expected a BCHW tensor")
    b, c, h, w = x.shape
    order = [0, 3, 1, 2]
    if reverse:
        if c % 4:
            raise ValueError("Unsqueezing requires channels divisible by four")
        if alt_order:
            inverse_order = [order.index(i) for i in range(4)]
            x = x.reshape(b, 4, c // 4, h, w)[:, inverse_order]
            x = x.permute(0, 2, 1, 3, 4).reshape(b, c, h, w)
        return F.pixel_shuffle(x, 2)
    if h % 2 or w % 2:
        raise ValueError("Squeezing requires even height and width")
    x = F.pixel_unshuffle(x, 2)
    if alt_order:
        x = x.reshape(b, c, 4, h // 2, w // 2)[:, :, order]
        x = x.permute(0, 2, 1, 3, 4).reshape(b, 4 * c, h // 2, w // 2)
    return x


class Scalar(nn.Module):
    """Learned bounded log-scale amplitude, initially one."""
    def __init__(self, channels=1):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        return x * self.log_scale.clamp(-3, 3).exp()


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(), nn.Conv2d(channels, channels, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class Conditioner(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, n_blocks):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            *[ResidualBlock(hidden_channels) for _ in range(n_blocks)],
            nn.ReLU(), nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class CouplingLayer(nn.Module):
    """Affine coupling with a per-image signed log-Jacobian accumulator."""
    def __init__(self, in_channels, hidden_channels, n_blocks,
                 mask_type=MaskType.CHECKERBOARD, reverse_mask=False):
        super().__init__()
        self.mask_type = MaskType(mask_type)
        self.reverse_mask = reverse_mask
        if self.mask_type == MaskType.CHANNEL_WISE and in_channels % 2:
            raise ValueError("Channel-wise coupling needs even channels")
        channels = in_channels if self.mask_type == MaskType.CHECKERBOARD else in_channels // 2
        self.conditioner = Conditioner(channels, 2 * channels, hidden_channels, n_blocks)
        self.rescale = Scalar(channels)

    def forward(self, x, sldj=None, reverse=False):
        if sldj is None:
            sldj = x.new_zeros(x.shape[0])
        if self.mask_type == MaskType.CHECKERBOARD:
            mask = checkerboard_mask(*x.shape[-2:], reverse=self.reverse_mask,
                                     device=x.device, dtype=x.dtype)
            s, t = self.conditioner(x * mask).chunk(2, dim=1)
            s = self.rescale(torch.tanh(s)) * (1 - mask)
            t = t * (1 - mask)
            y = (x - t) * torch.exp(-s) if reverse else x * torch.exp(s) + t
        else:
            first, second = x.chunk(2, dim=1)
            identity, changed = (second, first) if self.reverse_mask else (first, second)
            s, t = self.conditioner(identity).chunk(2, dim=1)
            s = self.rescale(torch.tanh(s))
            changed = (changed - t) * torch.exp(-s) if reverse else changed * torch.exp(s) + t
            y = torch.cat((changed, identity) if self.reverse_mask else (identity, changed), dim=1)
        log_det = s.flatten(1).sum(1)
        return y, sldj - log_det if reverse else sldj + log_det


class RealNVPModule(nn.Module):
    """Checkerboard couplings, squeezed channel couplings, recursive split."""
    def __init__(self, scale_idx, n_scales, in_channels, mid_channels, n_blocks):
        super().__init__()
        self.is_last_block = scale_idx == n_scales - 1
        self.in_couplings = nn.ModuleList([
            CouplingLayer(in_channels, mid_channels, n_blocks,
                          MaskType.CHECKERBOARD, bool(i % 2))
            for i in range(4 if self.is_last_block else 3)
        ])
        if not self.is_last_block:
            self.out_couplings = nn.ModuleList([
                CouplingLayer(4 * in_channels, 2 * mid_channels, n_blocks,
                              MaskType.CHANNEL_WISE, bool(i % 2))
                for i in range(3)
            ])
            self.next_block = RealNVPModule(scale_idx + 1, n_scales,
                                           2 * in_channels, 2 * mid_channels, n_blocks)

    def forward(self, x, sldj=None, reverse=False):
        if reverse:
            if not self.is_last_block:
                x = squeeze_2x2(x, alt_order=True)
                x, factored = x.chunk(2, dim=1)
                x, sldj = self.next_block(x, sldj, reverse=True)
                x = squeeze_2x2(torch.cat((x, factored), dim=1), reverse=True, alt_order=True)
                x = squeeze_2x2(x)
                for coupling in reversed(self.out_couplings):
                    x, sldj = coupling(x, sldj, reverse=True)
                x = squeeze_2x2(x, reverse=True)
            for coupling in reversed(self.in_couplings):
                x, sldj = coupling(x, sldj, reverse=True)
        else:
            for coupling in self.in_couplings:
                x, sldj = coupling(x, sldj)
            if not self.is_last_block:
                x = squeeze_2x2(x)
                for coupling in self.out_couplings:
                    x, sldj = coupling(x, sldj)
                x = squeeze_2x2(x, reverse=True)
                x = squeeze_2x2(x, alt_order=True)
                x, factored = x.chunk(2, dim=1)
                x, sldj = self.next_block(x, sldj)
                x = squeeze_2x2(torch.cat((x, factored), dim=1), reverse=True, alt_order=True)
        return x, sldj


class RealNVP(nn.Module):
    """Image flow with uniform dequantization and constrained logit transform.

    Forward maps [0, 1] BCHW images to same-shaped Gaussian latents. Reverse
    returns continuous images; sample() clamps these for display. Disable
    dequantization for deterministic round-trip checks. Use fit() for training,
    preserving the usual nn.Module.train()/eval() behavior.
    """
    def __init__(self, n_scales=2, in_channels=3, mid_channels=64, n_blocks=4,
                 data_constraint=0.9):
        super().__init__()
        if min(n_scales, in_channels, mid_channels) < 1 or n_blocks < 0:
            raise ValueError("Scales/channels must be positive; blocks nonnegative")
        if not 0 < data_constraint < 1:
            raise ValueError("data_constraint must lie in (0, 1)")
        self.n_scales = n_scales
        self.in_channels = in_channels
        self.register_buffer("data_constraint", torch.tensor(float(data_constraint)))
        self.flows = RealNVPModule(0, n_scales, in_channels, mid_channels, n_blocks)

    def preprocess(self, x, dequantize=True):
        if not x.is_floating_point() or not torch.isfinite(x).all() or (x < 0).any() or (x > 1).any():
            raise ValueError("Images must be finite floating-point values in [0, 1]")
        if dequantize:
            x = (255 * x + torch.rand_like(x)) / 256
        p = self.data_constraint * x + (1 - self.data_constraint) / 2
        logits = torch.log(p) - torch.log1p(-p)
        ldj = (torch.log(self.data_constraint) - torch.log(p) - torch.log1p(-p)).flatten(1).sum(1)
        return logits, ldj

    def forward(self, x, reverse=False, dequantize=True):
        divisor = 2 ** (self.n_scales - 1)
        if x.ndim != 4 or x.shape[1] != self.in_channels or any(d % divisor for d in x.shape[-2:]):
            raise ValueError(f"Expected BCHW with {self.in_channels} channels and spatial sizes divisible by {divisor}")
        if reverse:
            logits, sldj = self.flows(x, reverse=True)
            p = logits.sigmoid()
            images = (p - (1 - self.data_constraint) / 2) / self.data_constraint
            inverse_ldj = (-F.softplus(-logits) - F.softplus(logits)
                           - torch.log(self.data_constraint)).flatten(1).sum(1)
            return images, sldj + inverse_ldj
        logits, sldj = self.preprocess(x, dequantize)
        return self.flows(logits, sldj)

    @torch.no_grad()
    def sample(self, n_samples=16, image_shape=(3, 32, 32), temperature=1.0):
        if n_samples < 1 or temperature <= 0:
            raise ValueError("Sample count and temperature must be positive")
        parameter = next(self.parameters())
        z = torch.randn(n_samples, *image_shape, device=parameter.device,
                        dtype=parameter.dtype) * temperature
        return self(z, reverse=True)[0].clamp(0, 1)

    @torch.no_grad()
    def evaluate(self, loader, max_batches=None):
        was_training = self.training
        self.eval()
        try:
            return _run_epoch(self, loader, max_batches=max_batches)
        finally:
            self.train(was_training)

    def fit(self, train_loader, test_loader=None, epochs=10, lr=1e-3,
            weight_decay=5e-5, max_grad_norm=5.0, output_dir=None,
            max_batches=None):
        """Maximum likelihood training, optionally saving diagnostics/checkpoints."""
        if epochs < 1 or (max_batches is not None and max_batches < 1):
            raise ValueError("epochs and max_batches must be positive")
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        history = {"train_bpd": [], "test_bpd": []}
        diagnostic_batch = next(iter(test_loader if test_loader is not None else train_loader))[0][:16]
        parameter = next(self.parameters())
        fixed_z = torch.randn(diagnostic_batch.shape, device=parameter.device, dtype=parameter.dtype)
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(epochs):
            self.train()
            train_bpd = _run_epoch(self, train_loader, optimizer, max_grad_norm, max_batches)
            test_bpd = self.evaluate(test_loader, max_batches) if test_loader is not None else float("nan")
            history["train_bpd"].append(train_bpd)
            history["test_bpd"].append(test_bpd)
            print(f"Epoch {epoch + 1:03d}: train {train_bpd:.4f}, test {test_bpd:.4f} bits/dim")
            if output_dir is not None:
                fig = plot_diagnostics(self, diagnostic_batch, history, fixed_z)
                fig.savefig(output_dir / f"diagnostics_{epoch + 1:03d}.png", dpi=140)
                plt.close(fig)
                torch.save({"model_state_dict": self.state_dict(), "history": history,
                            "epoch": epoch + 1, "optimizer_state_dict": optimizer.state_dict()},
                           output_dir / "checkpoint.pt")
        return history


class RealNVPLoss(nn.Module):
    """Discrete image NLL in nats, including the D*log(256) correction."""
    def __init__(self, k=256, reduction="mean"):
        super().__init__()
        if k <= 0 or reduction not in ("mean", "sum", "none"):
            raise ValueError("k must be positive; reduction must be mean, sum or none")
        self.k, self.reduction = k, reduction

    def forward(self, z, sldj):
        prior_ll = -0.5 * (z.square() + math.log(2 * math.pi)).flatten(1).sum(1)
        nll = -prior_ll - sldj + math.log(self.k) * z[0].numel()
        return nll.mean() if self.reduction == "mean" else nll.sum() if self.reduction == "sum" else nll


def _run_epoch(model, loader, optimizer=None, max_grad_norm=5.0, max_batches=None):
    loss_fn = RealNVPLoss()
    total, count = 0.0, 0
    device = next(model.parameters()).device
    for batch_idx, (images, _) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        z, sldj = model(images)
        loss = loss_fn(z, sldj)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite negative log likelihood")
        if optimizer is not None:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
        total += loss.item() / (math.log(2) * images[0].numel()) * len(images)
        count += len(images)
    if count == 0:
        raise ValueError("The data loader yielded no batches")
    return total / count


def _image_grid(images, columns=4):
    images = images.detach().cpu().clamp(0, 1)
    n, c, h, w = images.shape
    grid = torch.ones(c, math.ceil(n / columns) * h, columns * w)
    for i, image in enumerate(images):
        row, col = divmod(i, columns)
        grid[:, row * h:(row + 1) * h, col * w:(col + 1) * w] = image
    result = grid.permute(1, 2, 0).numpy()
    return result[..., 0] if c == 1 else result


@torch.no_grad()
def plot_diagnostics(model, images, history=None, fixed_z=None):
    """BPD, generated samples, inputs, reconstructions, latent histogram, error.

    Reconstruction disables dequantization to check actual invertibility.
    Latents use dequantization to reflect training. BPD is a dequantization
    estimate rather than an exact discrete likelihood.
    """
    was_training = model.training
    model.eval()
    try:
        parameter = next(model.parameters())
        images = images[:16].to(device=parameter.device, dtype=parameter.dtype)
        z, forward_ldj = model(images, dequantize=False)
        reconstructed, inverse_ldj = model(z, reverse=True)
        latent, _ = model(images)
        if fixed_z is None:
            fixed_z = torch.randn_like(images)
        samples, _ = model(fixed_z.to(images), reverse=True)
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        if history:
            for key, label in (("train_bpd", "train"), ("test_bpd", "test")):
                values = history.get(key, [])
                if values:
                    axes[0, 0].plot(range(1, len(values) + 1), values, marker="o", label=label)
            axes[0, 0].legend()
        axes[0, 0].set(title="Negative log likelihood", xlabel="Epoch", ylabel="Bits / dimension")
        for ax, batch, title in ((axes[0, 1], samples, "Fixed latent samples"),
                                 (axes[0, 2], images, "Inputs"),
                                 (axes[1, 0], reconstructed, "Inverse reconstructions")):
            ax.imshow(_image_grid(batch), cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        values = latent.flatten().cpu().numpy()
        axes[1, 1].hist(values, bins=60, density=True, alpha=0.6, label="Encoded data")
        points = np.linspace(-4, 4, 200)
        axes[1, 1].plot(points, np.exp(-points**2 / 2) / math.sqrt(2 * math.pi), label="N(0, 1)")
        axes[1, 1].set(title="Latent marginal (pooled)", xlabel="z")
        axes[1, 1].legend()
        errors = (images - reconstructed).abs().flatten(1).amax(1).cpu().numpy()
        axes[1, 2].bar(np.arange(len(errors)), errors)
        axes[1, 2].set(title=f"Round-trip max error: {errors.max():.2e}",
                       xlabel="Image", ylabel="Max absolute error")
        cancellation = (forward_ldj + inverse_ldj).abs().max().item()
        fig.suptitle(f"Real NVP diagnostics | log-det cancellation error: {cancellation:.2e}")
        return fig
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="runs/real_nvp")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--n-scales", type=int, default=2)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny offline epoch on synthetic images")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.smoke_test:
        torch.set_num_threads(1)
        images = torch.randint(0, 256, (8, 3, 8, 8)).float() / 255
        train_loader = test_loader = DataLoader(TensorDataset(images, torch.zeros(8)), batch_size=4)
        args.epochs, args.n_scales, args.hidden_channels, args.n_blocks = 1, 2, 8, 1
    else:
        train_loader, test_loader = dataloader(args.batch_size, args.data_dir, args.num_workers)
    model = RealNVP(args.n_scales, mid_channels=args.hidden_channels, n_blocks=args.n_blocks).to(args.device)
    model.fit(train_loader, test_loader, epochs=args.epochs, lr=args.lr,
              output_dir=args.output_dir, max_batches=args.max_batches)


if __name__ == "__main__":
    main()

