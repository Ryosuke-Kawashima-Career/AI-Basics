"""A small convolutional GAN for MNIST. See GAN_MNIST_guide.md for design notes.

Run: python DeepLearning/GAN_MNIST.py --epochs 10
Offline smoke run: python DeepLearning/GAN_MNIST.py --smoke-test --device cpu
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from itertools import islice
import json
from pathlib import Path
import random
from typing import Optional

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split


def validate_image_size(input_size):
    if input_size not in (28, 32):
        raise ValueError("input_size must be 28 or 32; real and generated sizes must match")


def data_loaders(batch_size=64, data_dir="./data", input_size=28, seed=42,
                 num_workers=0, pin_memory=False) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Return train/validation/test loaders with NCHW images scaled to [-1, 1]."""
    from torchvision import datasets, transforms

    validate_image_size(input_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    operations = []
    if input_size != 28:
        operations.append(transforms.Resize((input_size, input_size)))
    operations.extend([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    transform = transforms.Compose(operations)
    full_train = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    train_dataset, valid_dataset = random_split(
        full_train, [55000, 5000], generator=torch.Generator().manual_seed(seed),
    )
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    train_loader = DataLoader(train_dataset, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **common)
    valid_loader = DataLoader(valid_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, valid_loader, test_loader


class Generator(nn.Module):
    """Map latent vectors [N, z_dim] to grayscale images [N, 1, H, W].

    This is a projection plus decoder; it does not encode an input image.
    hidden_dim controls feature-map width, not the image resolution.
    """
    def __init__(self, input_dim=64, hidden_dim=64, output_dim=1, input_size=28):
        super().__init__()
        validate_image_size(input_size)
        if min(input_dim, hidden_dim, output_dim) < 1:
            raise ValueError("Model dimensions must be positive")
        self.input_dim = input_dim
        self.input_size = input_size
        base_size = input_size // 4
        channels = 2 * hidden_dim
        # Reshape before BatchNorm2d so singleton batches are supported too.
        self.fc = nn.Sequential(
            nn.Linear(input_dim, channels * base_size * base_size, bias=False),
            nn.Unflatten(1, (channels, base_size, base_size)),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        ## Oppositive of Convolution.
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(channels, hidden_dim, 4, 2, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_dim, output_dim, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        if z.ndim != 2 or z.shape[1] != self.input_dim:
            raise ValueError(f"Expected latent vectors [N, {self.input_dim}]")
        return self.deconv(self.fc(z))


class Discriminator(nn.Module):
    """Map images to one unbounded real/fake logit per image."""
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=1, input_size=28):
        super().__init__()
        validate_image_size(input_size)
        if output_dim != 1 or min(input_dim, hidden_dim) < 1:
            raise ValueError("Use positive channel widths and output_dim=1 for binary GAN loss")
        self.input_dim = input_dim
        self.input_size = input_size
        self.conv = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # No BatchNorm in D: predictions do not depend on other images in a batch.
        self.fc = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(2 * hidden_dim * (input_size // 4) ** 2, 1),
        )

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (
                self.input_dim, self.input_size, self.input_size):
            raise ValueError(f"Expected [N, {self.input_dim}, {self.input_size}, {self.input_size}]")
        return self.fc(self.conv(images))


def initialize_weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


@contextmanager
def frozen_parameters(module):
    """Freeze weights while allowing autograd to differentiate through the module."""
    parameters = list(module.parameters())
    previous = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in zip(parameters, previous):
            parameter.requires_grad_(requires_grad)


class GAN:
    def __init__(self, dataset="mnist", n_epochs=10, batch_size=64, input_size=28,
                 z_dim=64, hidden_dim=64, lr=2e-4, device="auto", data_dir="./data",
                 output_dir="results/mnist_gan", seed=42, loaders=None):
        if dataset != "mnist":
            raise ValueError("This example supports dataset='mnist' only")
        if n_epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("Epochs, batch size and learning rate must be positive")
        random.seed(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select --device cpu")
        self.n_epochs, self.batch_size = n_epochs, batch_size
        self.input_size, self.z_dim, self.seed = input_size, z_dim, seed
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = dict(dataset=dataset, z_dim=z_dim, hidden_dim=hidden_dim,
                           input_size=input_size, batch_size=batch_size, lr=lr, seed=seed)
        self.G = Generator(z_dim, hidden_dim, 1, input_size).to(self.device)
        self.D = Discriminator(1, hidden_dim, 1, input_size).to(self.device)
        self.G.apply(initialize_weights)
        self.D.apply(initialize_weights)
        self.G_optimizer = optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.D_optimizer = optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()
        if loaders is None:
            loaders = data_loaders(batch_size, data_dir, input_size, seed,
                                   pin_memory=self.device.type == "cuda")
        self.data_loader, self.val_loader, self.test_loader = loaders
        self.sample_z = torch.randn(16, z_dim, generator=torch.Generator().manual_seed(seed + 1)).to(self.device)
        self.train_history = {"D_loss": [], "G_loss": [], "validation": []}

    def update_discriminator(self, images, fake_images):
        self.D_optimizer.zero_grad(set_to_none=True)
        real_logits = self.D(images)
        fake_logits = self.D(fake_images.detach())
        loss = (self.criterion(real_logits, torch.ones_like(real_logits))
                + self.criterion(fake_logits, torch.zeros_like(fake_logits)))
        loss.backward()
        self.D_optimizer.step()
        return loss.item()

    def update_generator(self, fake_images):
        self.G_optimizer.zero_grad(set_to_none=True)
        self.D_optimizer.zero_grad(set_to_none=True)
        with frozen_parameters(self.D):
            # Recompute D's forward pass after its optimizer step, without detaching G.
            logits = self.D(fake_images)
            loss = self.criterion(logits, torch.ones_like(logits))
            loss.backward()
        self.G_optimizer.step()
        return loss.item()

    def train(self, max_batches: Optional[int] = None, eval_batches: Optional[int] = 10):
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be positive")
        for epoch in range(1, self.n_epochs + 1):
            self.G.train()
            self.D.train()
            totals = {"D_loss": 0.0, "G_loss": 0.0}
            count = 0
            batches = self.data_loader if max_batches is None else islice(self.data_loader, max_batches)
            for images, _ in batches:
                images = images.to(self.device)
                z = torch.randn(images.size(0), self.z_dim, device=self.device)
                fake_images = self.G(z)
                d_loss = self.update_discriminator(images, fake_images)
                g_loss = self.update_generator(fake_images)
                totals["D_loss"] += d_loss * images.size(0)
                totals["G_loss"] += g_loss * images.size(0)
                count += images.size(0)
            if not count:
                raise ValueError("Training loader is empty")
            for name, total in totals.items():
                self.train_history[name].append(total / count)
            metrics = self.evaluate(max_batches=eval_batches)
            self.train_history["validation"].append(metrics)
            print(f"Epoch {epoch}/{self.n_epochs}: D={totals['D_loss']/count:.4f}, "
                  f"G={totals['G_loss']/count:.4f}; validation={metrics}", flush=True)
            self.visualize_process(images, filename=f"epoch_{epoch:03d}.png")
            self.save_checkpoint(epoch)
        (self.output_dir / "history.json").write_text(json.dumps(self.train_history, indent=2), encoding="utf-8")
        return self.train_history

    @torch.no_grad()
    def evaluate(self, loader=None, max_batches=None):
        """Held-out discriminator diagnostics, not a generative-quality score."""
        if max_batches is not None and max_batches < 1:
            raise ValueError("max_batches must be positive")
        was_training = self.G.training, self.D.training
        self.G.eval()
        self.D.eval()
        totals = {"D_loss": 0.0, "real_probability": 0.0, "fake_probability": 0.0}
        count = 0
        rng = torch.Generator().manual_seed(self.seed + 2)
        try:
            loader = self.val_loader if loader is None else loader
            batches = loader if max_batches is None else islice(loader, max_batches)
            for images, _ in batches:
                images = images.to(self.device)
                size = images.size(0)
                z = torch.randn(size, self.z_dim, generator=rng).to(self.device)
                real_logits, fake_logits = self.D(images), self.D(self.G(z))
                loss = (self.criterion(real_logits, torch.ones_like(real_logits))
                        + self.criterion(fake_logits, torch.zeros_like(fake_logits)))
                totals["D_loss"] += loss.item() * size
                totals["real_probability"] += real_logits.sigmoid().sum().item()
                totals["fake_probability"] += fake_logits.sigmoid().sum().item()
                count += size
        finally:
            self.G.train(was_training[0])
            self.D.train(was_training[1])
        if not count:
            raise ValueError("Evaluation loader is empty")
        return {**{name: total / count for name, total in totals.items()}, "images": count}

    @torch.no_grad()
    def visualize_process(self, images, fake_images=None, filename="samples.png"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        was_training = self.G.training
        try:
            self.G.eval()
            if fake_images is None:
                fake_images = self.G(self.sample_z)
        finally:
            self.G.train(was_training)
        number = min(8, images.size(0), fake_images.size(0))
        figure = Figure(figsize=(2 * number, 4))
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, number, squeeze=False)
        for row, batch in enumerate((images, fake_images)):
            batch = (batch.detach().cpu() * 0.5 + 0.5).clamp(0, 1)
            for index in range(number):
                axes[row, index].imshow(batch[index, 0], cmap="gray", vmin=0, vmax=1)
                axes[row, index].axis("off")
                axes[row, index].set_title("Real" if row == 0 else "Generated")
        figure.tight_layout()
        path = self.output_dir / filename
        figure.savefig(path)
        return path

    def save_checkpoint(self, epoch):
        path = self.output_dir / "checkpoint.pt"
        torch.save({"epoch": epoch, "config": self.config,
                    "G": self.G.state_dict(), "D": self.D.state_dict(),
                    "G_optimizer": self.G_optimizer.state_dict(),
                    "D_optimizer": self.D_optimizer.state_dict(),
                    "sample_z": self.sample_z.cpu(), "history": self.train_history}, path)
        return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, choices=[28, 32], default=28)
    parser.add_argument("--z-dim", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results/mnist_gan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true", help="Use synthetic images; no MNIST download")
    options = parser.parse_args(argv)
    if options.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(options.cpu_threads)
    loaders = None
    if options.smoke_test:
        if options.batch_size < 1:
            parser.error("--batch-size must be positive")
        # This checks plumbing only; random images are not digit-training data.
        images = torch.rand(2 * options.batch_size + 1, 1, options.image_size, options.image_size,
                            generator=torch.Generator().manual_seed(options.seed)) * 2 - 1
        dataset = TensorDataset(images, torch.zeros(images.size(0), dtype=torch.long))
        loader = DataLoader(dataset, batch_size=options.batch_size)
        loaders = (loader, loader, loader)
        options.epochs = 1
        if options.max_batches is None:
            options.max_batches = 2
    gan = GAN(n_epochs=options.epochs, batch_size=options.batch_size, input_size=options.image_size,
              z_dim=options.z_dim, hidden_dim=options.width, lr=options.lr, device=options.device,
              data_dir=options.data_dir, output_dir=options.output_dir, seed=options.seed, loaders=loaders)
    gan.train(max_batches=options.max_batches, eval_batches=options.eval_batches)


if __name__ == "__main__":
    main()
