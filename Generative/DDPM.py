"""Hands-on exercise for a denoising diffusion probabilistic model (DDPM).

From the workspace root, run `python relearn/DDPM.py` to preview the
data and verify that the time-conditioned U-Net predicts one noise value
per pixel. The preview uses random weights and a mock noisy input.

Implement the TODOs in this order.

1. Forward diffusion. Mix a clean image with Gaussian noise at a chosen
   timestep. Use the same image and noise at the first and last indices.
   The early result should be closer to the image and the late result
   closer to the noise.
2. Training loss. Predict the exact noise used to create the input.
   For a quick check, use a dummy predictor that returns that noise.
   Its loss should be zero. With the U-Net, try overfitting a fixed
   (image, timestep, noise) batch and watch the loss fall.
3. One reverse step. Use the predicted noise to compute the mean of
   the previous image, then sample around it. Call the step twice on the
   same input. At index zero the results should match.
4. Sampling loop. Start with Gaussian noise and apply the reverse step
   at every index in descending order. Try a three-step schedule and
   trace the calls. The sampler should visit 2, 1, 0 and preserve shape.

Once all four TODOs are complete, run `python relearn/DDPM.py --train`.
It trains on small squares and prints a generated image in the terminal.

The paper's clean image is x_0. Code index 0 is the first *corrupted*
image (x_1 in the paper). The schedule includes T corrupted states.
Training picks one state per image. Sampling walks all T states.
See Equations 4, 7 and 11 and Algorithms 1 and 2.
https://arxiv.org/html/2006.11239
"""

import argparse
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


class SinusoidalPositionalEncoding(nn.Module):
    """Give each diffusion timestep a vector of sine and cosine values."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        bands = torch.arange(half_dim, dtype=torch.float32)
        frequencies = torch.exp(-math.log(10000) * bands / max(half_dim - 1, 1))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angles = time[:, None] * self.frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        return F.pad(embedding, (0, self.dim % 2))


class UNet(nn.Module):
    """Predict noise from a noisy image and its timestep."""

    def __init__(self, channels: int = 1, width: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionalEncoding(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, 2 * width),
        )
        self.enc = nn.Conv2d(channels, width, kernel_size=3, padding=1)
        self.down = nn.Conv2d(width, 2 * width, kernel_size=4, stride=2, padding=1)
        self.mid = nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1)
        self.dec = nn.Conv2d(3 * width, width, kernel_size=3, padding=1)
        self.out = nn.Conv2d(width, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # The skip connection carries fine spatial detail to the decoder.
        skip = F.silu(self.enc(x))
        hidden = self.down(skip)
        # Add the same time embedding at each spatial position.
        time = self.time_mlp(t)[:, :, None, None]
        hidden = F.silu(self.mid(F.silu(hidden + time)))
        hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="nearest")
        hidden = F.silu(self.dec(torch.cat((hidden, skip), dim=1)))
        return self.out(hidden)


def extract(values: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Select one schedule value per image and reshape (B,) to (B, 1, 1, 1)."""
    return values.gather(0, t).reshape(t.shape[0], *([1] * (x.ndim - 1)))


class DDPM(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        # beta is the variance added in one step. alpha_bar is the
        # cumulative fraction of signal variance retained through that step.
        beta = torch.linspace(beta_start, beta_end, timesteps)
        alpha = 1.0 - beta
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha.cumprod(dim=0))

    def forward_diffusion(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Return a noisy image of shape (B, C, H, W).

        Use extract() to look up alpha_bar for each image's timestep.
        The signal scale is sqrt(alpha_bar_t). The noise scale is
        sqrt(1 - alpha_bar_t). This samples the state in a single operation.

        For one pixel with x_start=0.5, noise=-1 and alpha_bar_t=0.81,
        the noisy value is 0.9 * 0.5 + sqrt(0.19) * (-1), about 0.014.
        """
        # Each index in t selects a coefficient for one image. The
        # (B, 1, 1, 1) result broadcasts over the channels and pixels.
        alpha_bar_t = extract(self.alpha_bar, t, x_start)

        # TODO 1a: Take the square root of the retained signal variance.
        single_scale = torch.sqrt(alpha_bar_t)

        # TODO 1b: Take the square root of the remaining variance.
        noise_scale = torch.sqrt(1 - alpha_bar_t)

        # TODO 1c: Multiply x_start and noise by their respective scales.
        # Return their sum, with the same shape as x_start.
        return single_scale * x_start + noise_scale * noise

    def p_losses(
        self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Return a scalar mean squared error for a batch.

        Quick check with a dummy predictor and noise=torch.ones_like(x_start).
        Returning ones from the predictor should give a loss of 0. Returning
        zeros should give a loss of 1.
        """
        # TODO 2a: Call forward_diffusion with the supplied noise so it
        # also serves as the training target.
        x_t = self.forward_diffusion(x_start, t, noise)

        # TODO 2b: Ask self.model to predict the noise from x_t and t.
        predicted_noise = self.model(x_t, t)

        # TODO 2c: Use F.mse_loss to compare the prediction and the target.
        # Return the scalar loss tensor so train_epoch can call backward().
        loss = F.mse_loss(predicted_noise, noise)
        return loss

    @torch.no_grad()
    def p_sample(self, x: torch.Tensor, t_index: int) -> torch.Tensor:
        """Return the previous image in the reverse chain.

        Create a long tensor of shape (B,) filled with t_index on x.device.
        Feed x and those timesteps to the model for the noise prediction.
        The reverse mean is

            (x - beta_t * predicted_noise / sqrt(1 - alpha_bar_t))
                / sqrt(alpha_t)

        All images share t_index, so the schedule entries can be scalars.
        At index 0 return the mean. At higher indices use the variance
        beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t). Add fresh
        standard Gaussian noise scaled by the square root of that variance.
        """
        # TODO 3: Compute the mean and handle the final noise-free step.
        t = torch.full((x.shape[0], ), t_index, device=x.device, dtype=torch.long)
        predicted_noise = self.model(x, t)
        beta_t = self.beta[t_index]
        alpha_t = self.alpha[t_index]
        alpha_bar_t = self.alpha_bar[t_index]
        # Eliminating the noise
        mean = (x - beta_t * predicted_noise / torch.sqrt(alpha_bar_t))
        if t_index == 0:
            return mean
        alpha_bar_prev = self.alpha_bar[t_index-1]
        posterior_variance = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        return mean + torch.sqrt(posterior_variance) * torch.randn_like(x)

    @torch.no_grad()
    def reverse_denoising(self, shape: tuple[int, int, int, int]) -> torch.Tensor:
        """Generate a batch of images of the requested (B, C, H, W) shape.

        Start with torch.randn on the same device and dtype as self.beta.
        Pass the current image to p_sample at each index from T - 1 to 0
        and carry its output into the next iteration.
        """
        # TODO 4: Initialize the reverse chain and return its final state.
        x = torch.randn(shape, device=self.beta.device, dtype=self.beta.dtype)
        for t_index in reversed(range(self.timesteps)):
            x = self.p_sample(x, t_index)
        return x

    def train_epoch(self, loader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
        """Optimize the noise predictor for one pass over a loader of images."""
        self.train()
        total_loss = 0.0
        image_count = 0
        for images in loader:
            images = images.to(device=self.beta.device, dtype=self.beta.dtype)
            t = torch.randint(self.timesteps, (images.shape[0],), device=images.device)
            noise = torch.randn_like(images)

            optimizer.zero_grad()
            loss = self.p_losses(images, t, noise)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.shape[0]
            image_count += images.shape[0]
        return total_loss / image_count


def square_images(count: int) -> torch.Tensor:
    """Return 16x16 grayscale images with a 6x6 square at random positions."""
    pixels = torch.arange(16)
    rows = pixels[None, :, None]
    cols = pixels[None, None, :]
    top = torch.randint(0, 11, (count, 1, 1))
    left = torch.randint(0, 11, (count, 1, 1))
    inside = (rows >= top) & (rows < top + 6) & (cols >= left) & (cols < left + 6)
    return inside[:, None].float() * 2 - 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Practice implementing DDPM on toy images.")
    parser.add_argument("--train", action="store_true", help="Train and sample after the TODOs.")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(0)
    # A shorter toy schedule with a stronger final beta keeps sampling quick.
    diffusion = DDPM(UNet(), timesteps=200, beta_end=0.06)

    if args.train:
        loader = DataLoader(square_images(256), batch_size=32, shuffle=True)
        optimizer = torch.optim.Adam(diffusion.parameters(), lr=1e-3)
        for epoch in range(args.epochs):
            loss = diffusion.train_epoch(loader, optimizer)
            print(f"Epoch {epoch + 1} mean noise MSE = {loss:.4f}")

        diffusion.eval()
        generated = diffusion.reverse_denoising((1, 1, 16, 16))
        for row in generated[0, 0] > 0:
            print("".join("#" if pixel else "." for pixel in row))
        return

    images = square_images(2)
    t = torch.tensor([0, diffusion.timesteps - 1])
    with torch.no_grad():
        predicted_noise = diffusion.model(torch.randn_like(images), t)
    print(f"Mock batch shape {tuple(images.shape)} at timesteps {t.tolist()}")
    print(f"Predicted noise shape {tuple(predicted_noise.shape)}")
    print("Start with TODO 1 in forward_diffusion.")


if __name__ == "__main__":
    main()
