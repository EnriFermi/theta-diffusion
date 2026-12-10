# Model card: the denoisers of "Diffusion and optimization have more in common than meets the eye"

Two denoisers of a diffusion model over the latent vectors of SmallCNN networks in Theta-200M
(`weightspacelabs/theta-200M`). Download: https://huggingface.co/EnriFermi/theta-diffusion (`runs/node_26295/checkpoint.pt`, the 300M model; `runs/base_16x64/checkpoint.pt`, the 30M model). Code: https://github.com/EnriFermi/theta-diffusion. Post: https://enrifermi.github.io/2026/diffusion-and-optimization/. License: MIT.

## What they are

A transformer over the 126 latent chunks (128 numbers each) of one SmallCNN network (`diffusion.Denoiser`). The
diffusion variable is the normalized offset of the network's latents u from those of its initialization a:
x0 = (u - a - m) / d, with per-coordinate statistics m, d of the zoo; cosine variance-preserving schedule; the
denoiser predicts v. Inputs per chunk: the noisy x_t, the task gradient, a, the chunk place, plus the noise level and
the task loss. In the method of the post it is used at one noise level, t = 0.4, with the gradient input, the loss
and the gradient point set to zero: x̂0 = D(alpha y, t = 0.4), and the optimizer's gradient goes back through it
(`src/through_denoiser.py`).

| | `node_26295` (300M) | `base_16x64` (30M) |
|---|---|---|
| File | `runs/node_26295/checkpoint.pt` | `runs/base_16x64/checkpoint.pt` |
| Parameters | 330 million (width 1,024, 24 blocks, 16 heads) | 35 million (width 512, 10 blocks, 8 heads) |
| Training | `src/train_node.py` (earlier revision, see below), 4 GPUs, 256 networks per GPU, two batches per update | `src/train.py`, one GPU, 256 networks per batch, three consecutive runs (`docs/REPRODUCE.md`, 4.3) |
| Steps, hours | 26,295 steps, 5.0 hours | 13,100 steps, 6.74 hours |
| Objective | squared error of v, plus the task loss at the clean estimate (weight 1); the gradient is computed at the noisy point and switched off in 10 % of the examples | squared error of v, plus the task loss at the estimate (weight 1); gradient at the denoiser's estimate, a memory input, part of every batch made of its own optimization states, an Adam step inside, a 64-step unroll in the last two runs |
| Training zoo | 70,651 networks | 4,095 networks |
| Result in the post (CIFAR-10, median steps to 66 %, test images) | 905 | 1,190 |

Both zoos: SmallCNN networks trained by Theta's latent optimization on random 10-label tasks from CIFAR-100 classes
0-79 (`src/make_zoo.py`). Never seen in training: CIFAR-10 images, labels and networks; CIFAR-100 classes 80-99;
CIFAR-100 images that are near copies of CIFAR-10 images; SVHN. During training, `train.py` measured the 30M model's
accuracy on CIFAR-10 (seeds 1001-1010) and on tasks from classes 80-99 without passing any gradient of them to the
model; both runs were stopped by hand, and whether these checks influenced when the 30M run was stopped was not
recorded. `train_node.py` makes no such checks.

## File contents

`torch.load(path)` gives a dict with `ema` (state dict of `diffusion.Denoiser`, the exponential moving average of the
weights), `shift` (`m`, `d`: the statistics of the diffusion variable, [126, 128] each), `size` (30 or 300), `step`,
`hours` (training wall-clock time) and `args` (the settings of the training program). The 30M file is the training
checkpoint of `src/train.py` and also holds the training state.

The 300M file was made from the raw training checkpoint by `src/convert_node_checkpoint.py`: that training revision
had no input for the gradient point, so zero columns were appended to the input layer (the function does not change),
and only `ema`, `shift`, `size`, `step`, `hours`, `args` were kept. Its `args` contain options of that revision that the
current `src/train_node.py` does not have (`accumulate`, `grow_zoo`, `expand_at_shards`).

## Intended use and limits

- Only for the SmallCNN of Theta's notebook (14,666 weights, 3 x 32 x 32 inputs, 10 outputs) inside Theta-200M's
  latent space. Another architecture needs a new zoo and a new denoiser.
- Tested on seven image tasks: CIFAR-10, tasks from CIFAR-100 classes 80-99, SVHN, MNIST, Fashion-MNIST, KMNIST and
  EuroSAT (`docs/NUMBERS.md`).
- A step through the 300M denoiser costs 3.5 to 3.9 times a step of latent optimization on an H100 (50 or 1 networks at once); the gain is in task
  gradients, not in time.
