import os
import random
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from tqdm import tqdm
from IPython.display import Image, display_png

class SpectralNorm:
    def __init__(self, name, bound=False):
        self.name = name
        self.bound = bound

    def compute_weight(self, module):
        weight = getattr(module, self.name + "_orig")
        u = getattr(module, self.name + "_u")
        size = weight.size()
        weight_mat = weight.contiguous().view(size[0], -1)
        with torch.no_grad():
            v = weight_mat.t() @ u
            v = v / v.norm()
            u = weight_mat @ v
            u = u / u.norm()
        sigma = u @ weight_mat @ v
        if self.bound:
            weight_sn = weight / (sigma + 1e-6) * torch.clamp(sigma, max=1)
        else:
            weight_sn = weight / sigma
        return weight_sn, u

    @staticmethod
    def apply(module, name, bound):
        fn = SpectralNorm(name, bound)
        weight = getattr(module, name)
        del module._parameters[name]
        module.register_parameter(name + "_orig", weight)
        input_size = weight.size(0)
        u = weight.new_empty(input_size).normal_()
        module.register_buffer(name, weight)
        module.register_buffer(name + "_u", u)
        module.register_forward_pre_hook(fn)
        return fn

    def __call__(self, module, input):
        weight_sn, u = self.compute_weight(module)
        setattr(module, self.name, weight_sn)
        setattr(module, self.name + "_u", u)


def spectral_norm(module, init=True, std=1, bound=False):
    if init:
        nn.init.normal_(module.weight, 0, std)
    if hasattr(module, "bias") and module.bias is not None:
        module.bias.data.zero_()
    SpectralNorm.apply(module, "weight", bound=bound)
    return module


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, n_class=None, downsample=False):
        super().__init__()
        self.conv1 = spectral_norm(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False if n_class is not None else True,
            )
        )
        self.conv2 = spectral_norm(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False if n_class is not None else True,
            ),
            std=1e-10,
            bound=True,
        )

        self.class_embed = None
        if n_class is not None:
            class_embed = nn.Embedding(n_class, out_channels * 2 * 2)
            class_embed.weight.data[:, : out_channels * 2] = 1
            class_embed.weight.data[:, out_channels * 2 :] = 0
            self.class_embed = class_embed

        self.skip = None
        if in_channels != out_channels or downsample:
            self.skip = nn.Sequential(
                spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))
            )

        self.downsample = downsample

    def forward(self, x, class_id=None):
        out = self.conv1(x)

        if self.class_embed is not None:
            embed = self.class_embed(class_id).view(x.shape[0], -1, 1, 1)
            weight1, weight2, bias1, bias2 = embed.chunk(4, 1)
            out = weight1 * out + bias1

        out = F.leaky_relu(out, negative_slope=0.2)
        out = self.conv2(out)

        if self.class_embed is not None:
            out = weight2 * out + bias2

        skip = self.skip(x) if self.skip is not None else x
        out = out + skip

        if self.downsample:
            out = F.avg_pool2d(out, 2)

        out = F.leaky_relu(out, negative_slope=0.2)
        return out

class IGEBM(nn.Module):
    def __init__(self, n_class=None, dataset_name='MNIST'):
        super().__init__()
        if dataset_name == 'MNIST':
            # Inchannels, outchannels, kernel_size
            self.conv1 = spectral_norm(nn.Conv2d(1, 128, 3, padding=1), std=1)
        elif dataset_name == 'cifar10':
            self.conv1 = spectral_norm(nn.Conv2d(3, 128, 3, padding=1), std=1)
        self.blocks = nn.ModuleList(
            [
                ResBlock(128, 128, n_class, downsample=True),
                ResBlock(128, 128, n_class),
                ResBlock(128, 256, n_class, downsample=True),
                ResBlock(256, 256, n_class),
                ResBlock(256, 256, n_class, downsample=True),
                ResBlock(256, 256, n_class),
            ]
        )
        # Feedforward network
        self.linear = nn.Linear(256, 1)

    def forward(self, input, class_id=None):
        out = self.conv1(input)
        out = F.leaky_relu(out, negative_slope=0.2)
        for block in self.blocks:
            out = block(out, class_id)
        out = F.relu(out)
        out = out.view(out.shape[0], out.shape[1], -1).sum(2)
        out = self.linear(out)
        return out
    
class SampleBuffer:
    def __init__(self, max_samples=10000):
        self.max_samples = max_samples
        self.buffer = []

    def __len__(self):
        return len(self.buffer)

    def push(self, samples, class_ids=None):
        samples = samples.detach().to("cpu")
        if class_ids is not None:
            class_ids = class_ids.detach().to("cpu")
        else:
            class_ids = [None] * len(samples)

        for sample, class_id in zip(samples, class_ids):
            self.buffer.append((sample.detach(), class_id))
            if len(self.buffer) > self.max_samples:
                self.buffer.pop(0)

    def get(self, n_samples, device="cuda"):
        items = random.choices(self.buffer, k=n_samples)
        samples, class_ids = zip(*items)
        samples = torch.stack(samples, 0).to(device)
        class_ids = torch.tensor(class_ids, device=device)
        return samples, class_ids


def sample_buffer(buffer, batch_size=128, image_size=(1, 28, 28), p=0.95, device="cuda"):
    if len(buffer) < 1:
        return (
            torch.rand(batch_size, *image_size, device=device),
            torch.randint(0, 10, (batch_size,), device=device),
        )

    n_replay = int((np.random.rand(batch_size) < p).sum())
    n_random = batch_size - n_replay

    if n_replay == 0:
        return (
            torch.rand(batch_size, *image_size, device=device),
            torch.randint(0, 10, (batch_size,), device=device),
        )

    replay_sample, replay_id = buffer.get(n_replay, device=device)
    if n_random == 0:
        return replay_sample, replay_id

    random_sample = torch.rand(n_random, *image_size, device=device)
    random_id = torch.randint(0, 10, (n_random,), device=device)

    return (
        torch.cat([replay_sample, random_sample], 0),
        torch.cat([replay_id, random_id], 0),
    )


def sample_data(loader):
    loader_iter = iter(loader)
    while True:
        try:
            yield next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            yield next(loader_iter)


def requires_grad(parameters, flag=True):
    for p in parameters:
        p.requires_grad = flag


def clip_grad(parameters, optimizer):
    with torch.no_grad():
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = optimizer.state[p]
                if "step" not in state or state["step"] < 1:
                    continue
                step = state["step"]
                exp_avg_sq = state["exp_avg_sq"]
                _, beta2 = group["betas"]

                bound = 3 * torch.sqrt(exp_avg_sq / (1 - beta2 ** step)) + 0.10
                p.grad.data.copy_(torch.max(torch.min(p.grad.data, bound), -bound))


def train(
    model,
    alpha=1,
    step_size=10,
    sample_step=60,
    dataset_name="MNIST",
    device="cuda",
    save_dir="outputs",
):
    if dataset_name == "MNIST":
        dataset = datasets.MNIST(".", download=True, transform=transforms.ToTensor())
    elif dataset_name.lower() == "cifar10":
        dataset = datasets.CIFAR10(".", download=True, transform=transforms.ToTensor())
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=4)
    loader = enumerate(sample_data(loader))
    image_size = dataset[0][0].size()

    buffer = SampleBuffer()
    parameters = list(model.parameters())
    optimizer = optim.Adam(parameters, lr=1e-4, betas=(0.0, 0.999))

    for i, (pos_img, pos_id) in loader:
        pos_img, pos_id = pos_img.to(device), pos_id.to(device)

        # Initial samples for SGLD: (B, C, H, W) and (B,)
        neg_img, neg_id = sample_buffer(
            buffer, pos_img.shape[0], image_size=image_size, device=device
        )
        neg_img.requires_grad = True

        requires_grad(parameters, False)
        model.eval()

        # SGLD: iteratively refine neg_img toward lower-energy states
        for k in range(sample_step):
            noise = torch.randn_like(neg_img)
            noise.normal_(0, 0.005)
            neg_img.data.add_(noise.data)

            neg_out = model(neg_img, neg_id)
            neg_out.sum().backward()
            neg_img.grad.data.clamp_(-0.01, 0.01)

            neg_img.data.add_(neg_img.grad.data, alpha=-step_size)
            neg_img.grad.detach_()
            neg_img.grad.zero_()
            neg_img.data.clamp_(0, 1)

        neg_img = neg_img.detach()
        requires_grad(parameters, True)
        model.train()

        model.zero_grad()

        pos_out = model(pos_img, pos_id)
        neg_out = model(neg_img, neg_id)

        loss = pos_out - neg_out + alpha * (pos_out ** 2 + neg_out ** 2)
        loss = loss.mean()
        loss.backward()
        clip_grad(parameters, optimizer)

        optimizer.step()
        buffer.push(neg_img, neg_id)

        if i % 10 == 0:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"{str(i).zfill(5)}.png")
            utils.save_image(
                neg_img.detach().to("cpu"),
                out_path,
                nrow=16,
                normalize=True,
                value_range=(0, 1),
            )
            print(f"iter: {i}")
            display_png(Image(out_path))
