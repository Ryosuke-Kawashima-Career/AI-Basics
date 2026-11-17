# MNIST GAN: implementation, architecture feedback and practice

The completed implementation is `GAN_MNIST.py`. It keeps 28x28 grayscale images by default, produces one real/fake logit per image, and uses one alternating training loop. A generator maps random latent vectors into images; it is a projection plus decoder, not an encoder-decoder that reconstructs an input image.

## Run it

Use a Python environment with a matched PyTorch/Torchvision installation and Matplotlib. For CPU, from the repository root:

```powershell
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe matplotlib
.venv\Scripts\python.exe DeepLearning\GAN_MNIST.py --smoke-test --device cpu --batch-size 4 --width 8 --output-dir results/mnist_gan_smoke
```

The smoke run uses random images, requires no MNIST download, and verifies execution only. Random images are not evidence of digit-generation quality. For GPU installation, use the matching command from the [PyTorch installer](https://pytorch.org/get-started/locally/). The dependencies are also listed in `requirements-gan.txt`; do not combine incompatible torch and torchvision releases.

Train on actual MNIST (downloads it on first use):

```powershell
.venv\Scripts\python.exe DeepLearning\GAN_MNIST.py --epochs 10 --device auto
```

For a short real-data execution check, add `--epochs 1 --max-batches 2 --eval-batches 2`. For 32x32 output, add `--image-size 32`; the real-data transform then resizes MNIST too. CPU mode works; training speed depends on hardware. `--cpu-threads` defaults to four and can be adjusted.

Run the offline tests:

```powershell
.venv\Scripts\python.exe -m unittest discover -s DeepLearning -p test_gan_mnist.py -v
```

Outputs appear under `results/mnist_gan/` unless overridden:

- `epoch_001.png`, etc.: real images above generated images; fixed latent vectors track G across epochs.
- `history.json`: sample-weighted mean training losses per epoch plus held-out discriminator diagnostics.
- `checkpoint.pt`: latest G/D weights, optimizer states, configuration, epoch, fixed noise and history. It is overwritten each epoch; automatic resume and exact RNG-state restoration are not implemented.

The local smoke run and tests use synthetic images. Full MNIST convergence and CUDA execution have not been validated here. The existing project environment initially lacked Torchvision; install it before using the real-data loader.

## What changed and why

| Original issue | Completed behavior |
| --- | --- |
| Flattened real images before Conv2d | Keep `[N, 1, H, W]` throughout the image pipeline |
| Inconsistent 28/32 image sizes | Choose one size for both networks and transforms |
| `super(Generator).__init__()` | Correct `super().__init__()` |
| Projected to `128 * 7`, then reshaped to `128 * 7 * 7` | Project to the full spatial feature volume |
| Stride-1 D convolutions but assumed 4x downsampling | Two stride-2 convolutions actually produce H/4 by W/4 |
| Wrong BatchNorm dimensionality and misspellings | BatchNorm2d after reshaping G features; no BatchNorm in this D baseline |
| Both real/fake discriminator targets were ones | D sees real=1 and fake=0; G's target remains 1 |
| Fake images connected to G during D backward | Detach fake images for D; preserve the original G graph for its update |
| Reused discriminator outputs across its optimizer step | Recompute D(fake) after updating D |
| Missing generator zero_grad and duplicate training methods | One clear training loop and two explicit update methods |
| Fixed labels/batches failed on short final batches | Derive noise and target shapes from the actual batch/logits |
| Undefined evaluation and plotting methods | Save image grids, diagnostics and reloadable checkpoints |

This baseline intentionally removes the 1024-unit dense hidden layers. With width 64 and size 28, projecting directly from 64 latent values to 6272 spatial features requires about 401k weights. A 1024-to-6272 projection alone would require about 6.4 million. Smaller capacity makes the first MNIST experiment easier to inspect and less expensive. This is an architectural choice, not a claim that larger dense layers can never help.

## Shape contract

| Stage | Shape at default width=64, z_dim=64, size=28 |
| --- | --- |
| Latent noise | `[N, 64]` |
| G linear projection | `[N, 128 * 7 * 7]` |
| G reshape + BatchNorm2d + ReLU | `[N, 128, 7, 7]` |
| G ConvTranspose2d + BatchNorm2d + ReLU | `[N, 64, 14, 14]` |
| G ConvTranspose2d + Tanh | `[N, 1, 28, 28]` |
| D Conv2d + LeakyReLU | `[N, 64, 14, 14]` |
| D Conv2d + LeakyReLU | `[N, 128, 7, 7]` |
| D flatten + Linear | `[N, 1]` logits |

For a convolution with kernel 4, stride 2 and padding 1, `out = floor((in + 2 - 4)/2) + 1`: 28 becomes 14, then 7. The matching transposed convolution gives `out = (in-1)*2 - 2 + 4 = 2*in`: 7 becomes 14, then 28. Both networks preserve N.

## Key terms

- **Latent dimension**: number of random values supplied to G, such as 64; it is not image resolution.
- **Feature width**: internal channel count controlled by `hidden_dim`; increasing it increases capacity and compute.
- **Logit**: an unbounded classifier score. Sigmoid turns it into a probability for display.
- **Detach**: cut a tensor's connection to its preceding autograd graph for a particular computation.
- **Freeze**: stop calculating parameter gradients while retaining gradients with respect to the module's input.
- **Mode collapse**: G generates too little variety, such as many similar sevens despite varied noise.
- **BatchNorm buffers**: running statistics updated in training mode even without an optimizer step.

## Practice: predict before reading the answer

### Q1. What do input_dim, hidden_dim and input_size mean?

For G, identify each when noise has 64 entries and images are 28x28. Why does D use input_dim=1?

*Explanation:* G's `input_dim` is 64, its latent-vector length. `hidden_dim=64` controls internal feature width, producing 128 initial channels and 64 after the first upsampling. `input_size=28` controls output resolution. D's input dimension is its image channel count, 1 for grayscale. D's output dimension is 1 for real/fake, not 10 digit classes. An unconditional GAN does not use MNIST digit labels.

---

### Q2. Why does your original projection break the reshape?

For batch size 64, compare projecting to `128 * 7` with the required `[64, 128, 7, 7]`.

*Explanation:* The original projection has 896 values per example; the desired feature map needs 6272. Reshaping cannot create the missing values. Using `-1` for the batch dimension can obscure this mismatch: some batch sizes may reshape into the wrong batch count instead of raising an error. Project to the full feature volume and use `Unflatten(1, ...)`, preserving dimension zero explicitly.

---

### Q3. Why normalize real images to [-1, 1]?

What happens if G uses Tanh but real images stay in [0, 1]?

*Explanation:* Tanh can produce negative pixels, while unnormalized real images cannot. D can exploit that range difference rather than learning digit structure. `Normalize((0.5,), (0.5,))` maps tensor pixels by `(pixel - 0.5)/0.5`. For plotting, apply the inverse `pixel*0.5 + 0.5`. Matching ranges does not guarantee realistic digits, but removes an avoidable shortcut.

---

### Q4. Why are fake labels zero for D and one for G?

Is that contradictory when both losses use the same generated image?

*Explanation:* The players have different objectives. D minimizes `BCE(D(real), 1) + BCE(D(fake), 0)` to separate sources. G minimizes `BCE(D(G(z)), 1)` to make its samples receive a real prediction. This non-saturating G loss supplies a useful training signal even when D initially identifies fake images confidently. The labels are relative to each player's objective.

---

### Q5. Why detach in one phase and freeze in the other?

Predict which parameters receive gradients for `D(fake.detach())`, then for `D(fake)` with D's weights frozen.

*Explanation:* Detaching prevents D's loss from sending gradients into G. Freezing D's weights during G's update still allows the chain rule to differentiate D with respect to fake pixels and propagate that signal into G. Using `torch.no_grad()` around D during G's update would instead remove the path G needs. The implementation restores D's original requires_grad flags after G's backward pass. D has no BatchNorm or dropout here, so freezing its parameters also avoids ambiguity about changing D buffers during G's phase.

---

### Q6. Why recompute D(fake) after stepping D?

Do we need `retain_graph=True` to share generated images across the updates?

*Explanation:* The first D computation reflects its old weights. Its backward pass uses detached fake images, so it never consumes G's original graph. After D's step, run a new D forward on the attached fake images and backpropagate G's loss. This uses the updated discriminator and needs no retained D graph. The tests verify that D's phase leaves G's parameters untouched and G's phase changes G without changing D.

---

### Q7. Why use BatchNorm2d in G but omit normalization from D initially?

What happens to a final training batch containing one image?

*Explanation:* After G's reshape, each channel has spatial values, so BatchNorm2d has more than one value per channel even for N=1. A dense BatchNorm1d on `[1, features]` would fail in training. Omitting BatchNorm from D keeps each prediction independent of other batch members and makes phase isolation easier to reason about. This is a deliberate small-MNIST baseline; BatchNorm in a DCGAN discriminator is also a legitimate design. Compare alternatives empirically. Remember that generating fake images while G is in training mode updates its running statistics even before G's optimizer steps; monitoring uses eval mode to avoid altering those statistics.

---

### Q8. D's mean prediction is 0.5. Has the GAN converged?

What if the generated grid still looks like gray noise, or every image resembles the same digit?

*Explanation:* A prediction near 0.5 can reflect a balanced game, an undertrained D, or other failure states. Initially both losses may be close to D=1.386 and G=0.693 without any useful generator. Check fixed-noise grids for progression and fresh-noise grids for diversity. Repeated similar digits suggest mode collapse. Held-out D loss is a diagnostic, not a quality metric; the script labels it accordingly. If quantitative evaluation becomes necessary, use an independent MNIST classifier or learned digit embeddings with clear limitations, and inspect class coverage and nearest training neighbors rather than relying on a single number.

## Next architecture experiments

Establish a reproducible baseline before changing multiple components:

1. Compare widths 32 and 64 while holding latent dimension, optimizer settings and training steps constant.
2. Compare latent dimensions 32, 64 and 128. A larger latent space alone cannot ensure diverse samples.
3. Compare transposed convolutions against nearest-neighbor upsampling followed by 3x3 convolution if checkerboard artifacts appear. Kernel 4/stride 2 gives even overlap, but does not guarantee artifact-free images.
4. Add class conditioning to G and D if you want to request a particular digit; unconditional MNIST labels are currently ignored.
5. If D becomes much stronger than G, inspect outputs and gradient behavior before changing learning rates or update ratios. These are experiments, not universal fixes.
6. Treat WGAN-GP as a different objective requiring a critic and Lipschitz regularization. Replacing BCE with an arbitrary scalar loss is not a correct conversion.

The [official PyTorch DCGAN example](https://github.com/pytorch/tutorials/blob/main/beginner_source/dcgan_faces_tutorial.py) supplies a useful conventional baseline for alternating updates, Adam settings and initialization. [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) combines sigmoid with BCE for stability; do not put another sigmoid at D's output. [MNIST's dataset API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) returns image/label pairs.

For self-study, write down every layer's shape and which parameters should receive gradients before each experiment. Run the offline tests, then change only one architectural choice and record both quality and diversity across several seeds.
