"""Transfer probe: the denoiser in the optimization of another architecture, without any retraining.

The denoiser was trained only on SmallCNN networks (126 Theta chunks). Its inputs are per chunk: the chunk's latent
vector, the anchor a and Theta's place features of the chunk, so technically it can be put into the optimization of any
network that Theta cuts into chunks. This program does that for two networks (--net): a small GPT-2-like network on
character-level text (measure: loss on the held-out end of the text) and a ViT of width 192 on CIFAR-10 (measure:
loss and accuracy on the test images).

--net gpt: GPT-2 of width 64 with the tensor names and shapes of the transformers library
(transformer.h.N.attn.c_attn.weight [64, 192] and so on): Theta needs a text embedding of every tensor's name and
shape, and its store already holds them for these names. A character table of 512 rows (transformer.wte, also the
output layer), of which only the characters of the text are used; 128 places. Three layers of width 64 fit into one
Theta window (2,048 chunks).

--net vit: ViT-Tiny with the tensor names and shapes of the timm library (blocks.N.attn.qkv.weight [576, 192] and so
on), 12 layers, 3 heads. Theta's store has no embeddings for a pos_embed of 65 places or an output layer of 10 labels,
so the image is the central 28x28 crop of a CIFAR-10 image (49 patches of 4x4 plus the class token: pos_embed
[1, 50, 192]), and the output layer has 1,000 rows, as in ViT-Tiny for ImageNet, of which the first 10 are used. The
network takes several Theta windows; Theta's autoencoder treats the windows separately, and so does the denoiser here.

Methods (--method), one mini-batch gradient per step for all:
    weights  Adam on the weights;
    latent   Theta's latent optimization: Adam on the latent vectors z, weights = base + decode(shell(z)), z put back
             on the sphere for the first 1,500 steps; quality measured at a running mean of the points (--average);
    through  optimization through the denoiser, as in src/through_denoiser.py: variable y, estimate
             x̂_0 = D(alpha(t) y, t), weights taken at z = a + d (x̂_0 - c), the gradient reaches y through the denoiser.

What the new architecture lacks: the mean m and the spread d of the offsets over a zoo (there is no zoo of such
networks). Here m = 0 and d is the median SmallCNN spread over the chunks, one value per each of the 128 coordinates of
a latent vector. --center start subtracts the estimate at the start (c = x̂_0 at y = 0), so a run starts exactly at the
initialization w0; --center none keeps the estimate as it is (c = 0), and the very first estimate moves the network to
where the denoiser "expects" a solution.

    python src/transfer_probe.py --text data/tinyshakespeare.txt --method through --run node_26295 --lr 0.05
    python src/transfer_probe.py --text data/tinyshakespeare.txt --method latent --lr 0.03
    python src/transfer_probe.py --net vit --method through --lr 0.1 --seeds 3001 3004
Output: a summary line and results/transfer_probe_<...>.pt with the curves.
"""
import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap

from diffusion import Denoiser, adam_direction, clean_estimate, no_moments, place_features, running_mean, schedule
from latent import decode, encode, load_theta, shell
from tasks import benchmark_cifar10

ROOT = Path(__file__).resolve().parents[1]
SIZES = {30: dict(width=512, depth=10, heads=8), 85: dict(width=768, depth=12, heads=12),
         300: dict(width=1024, depth=24, heads=16)}  # as in train.py
BATCH = 128
SHELL_STEPS = 1500  # as in benchmark.py
CONTEXT = 128  # length of a piece of text: all rows of the place table transformer.wpe
LETTERS = 512  # rows of the character table transformer.wte

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--net", default="gpt", choices=["gpt", "vit"])
parser.add_argument("--depth", type=int, default=None, help="layers: 3 for gpt and 12 for vit by default")
parser.add_argument("--heads", type=int, default=None, help="attention heads: 4 for gpt and 3 for vit by default")
parser.add_argument("--text", help="gpt: text file; its last tenth is held out")
parser.add_argument("--method", required=True, choices=["weights", "latent", "through"])
parser.add_argument("--lr", type=float, required=True, help="Adam step: on the weights, on z, or on y in the units of the latent vectors")
parser.add_argument("--average", type=float, default=None,
                    help="running mean of the points at which quality is measured (latent: 0.98, through: 0.99; 0: none)")
parser.add_argument("--run", default="node_26295", help="through: folder runs/<name> with checkpoint.pt")
parser.add_argument("--level", type=float, default=0.4, help="through: noise level t")
parser.add_argument("--center", default="start", choices=["start", "none"], help="through: whether to subtract the estimate at the start")
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--seeds", type=int, nargs=2, default=[3001, 3004], help="first and last seed")
parser.add_argument("--every", type=int, default=50, help="quality is measured every this many steps")
parser.add_argument("--marks", type=int, nargs="*", default=[100, 300, 1000, 2000])
args = parser.parse_args()
if args.average is None:
    args.average = {"weights": 0.0, "latent": 0.98, "through": 0.99}[args.method]
args.depth = args.depth or {"gpt": 3, "vit": 12}[args.net]
args.heads = args.heads or {"gpt": 4, "vit": 3}[args.net]
seeds = list(range(args.seeds[0], args.seeds[1] + 1))
nets = len(seeds)


# ---------------------------------------------------------------- networks

WIDTH = {"gpt": 64, "vit": 192}[args.net]
OUTPUTS = 1000  # rows of the ViT output layer (as in ViT-Tiny for ImageNet); the first 10 are the CIFAR-10 labels


class Conv1D(nn.Module):
    """The linear layer of GPT-2 in transformers: weight [inputs, outputs]."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, x):
        return x @ self.weight + self.bias


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.c_attn, self.attn.c_proj = Conv1D(WIDTH, 3 * WIDTH), Conv1D(WIDTH, WIDTH)
        self.mlp.c_fc, self.mlp.c_proj = Conv1D(WIDTH, 4 * WIDTH), Conv1D(4 * WIDTH, WIDTH)

    def forward(self, x):  # [pieces of text, places, width]
        count, places, _ = x.shape
        q, k, v = self.attn.c_attn(self.ln_1(x)).view(count, places, 3, args.heads, WIDTH // args.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH // args.heads)
        future = torch.ones(places, places, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, -torch.inf)
        x = x + self.attn.c_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(count, places, WIDTH))
        return x + self.mlp.c_proj(F.gelu(self.mlp.c_fc(self.ln_2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.wte, self.transformer.wpe = nn.Embedding(LETTERS, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.transformer.h = nn.ModuleList([Block() for _ in range(args.depth)])
        self.transformer.ln_f = nn.LayerNorm(WIDTH)

    def forward(self, text):  # [pieces of text, CONTEXT] -> prediction of the next character at every place
        x = self.transformer.wte.weight[text] + self.transformer.wpe.weight
        for block in self.transformer.h:
            x = block(x)
        return self.transformer.ln_f(x) @ self.transformer.wte.weight.T  # the output layer is the same character table


class ViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6), nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.qkv, self.attn.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(WIDTH, 4 * WIDTH), nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):  # [images, places, width]
        count, places, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).view(count, places, 3, args.heads, WIDTH // args.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(WIDTH // args.heads)
        x = x + self.attn.proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(count, places, WIDTH))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token, self.pos_embed = nn.Parameter(torch.zeros(1, 1, WIDTH)), nn.Parameter(torch.zeros(1, 50, WIDTH))
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, WIDTH, 4, 4)
        self.blocks = nn.ModuleList([ViTBlock() for _ in range(args.depth)])
        self.norm, self.head = nn.LayerNorm(WIDTH, eps=1e-6), nn.Linear(WIDTH, OUTPUTS)

    def forward(self, images):  # [images, 3, 28, 28] -> scores of the 10 labels
        x = self.patch_embed.proj(images).flatten(2).transpose(1, 2)  # 49 patches of 4x4
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))[:, :10]


def make_network():
    """The network with the usual GPT-2 and ViT initialization: matrices N(0, 0.02), biases zero; the convolution that
    cuts the image into patches as in PyTorch by default."""
    network = GPT() if args.net == "gpt" else ViT()
    for name, value in network.named_parameters():
        if "patch_embed" in name:
            continue
        if value.dim() >= 2:
            nn.init.normal_(value, std=0.02)
        elif name.endswith("bias"):
            nn.init.zeros_(value)
    return network.cuda()


# ---------------------------------------------------------------- the task

network = make_network()
generator = torch.Generator(device="cuda").manual_seed(seeds[0])

if args.net == "gpt":
    raw = Path(args.text).read_text()
    alphabet = sorted(set(raw))
    encoded = torch.tensor([alphabet.index(c) for c in raw], device="cuda")
    cut = len(encoded) - len(encoded) // 10
    train_text, test_text = encoded[:cut], encoded[cut:]
    starts = torch.linspace(0, len(test_text) - CONTEXT - 2, 2048, device="cuda").long()
    test_windows = test_text[starts[:, None] + torch.arange(CONTEXT + 1, device="cuda")]  # [2048, CONTEXT + 1]
    test_inputs, test_answers = test_windows[:, :-1], test_windows[:, 1:]
    task = f"{len(alphabet)} characters"

    def batch():
        """Every network has its own batch: [networks, 128, CONTEXT] characters and the characters that follow them."""
        index = torch.randint(len(train_text) - CONTEXT - 1, (nets, BATCH), generator=generator, device="cuda")
        window = train_text[index[..., None] + torch.arange(CONTEXT + 1, device="cuda")]
        return window[..., :-1], window[..., 1:]

else:
    x_train, y_train, x_test, y_test = benchmark_cifar10()  # the split of Theta's notebook, normalized images
    middle = lambda x: x[..., 2:30, 2:30]
    test_inputs, test_answers = middle(x_test), y_test
    task = "CIFAR-10, central 28x28"

    def batch():
        """Every network has its own batch: [networks, 128, 3, 28, 28] images and their labels."""
        index = torch.randint(len(y_train), (nets, BATCH), generator=generator, device="cuda")
        return middle(x_train[index]), y_train[index]


def forward_many(weights, inputs):
    return vmap(lambda w, x: functional_call(network, w, (x,)))(weights, inputs)


def losses(weights, inputs, answers):
    """Loss of every network on every answer of the batch and whether the answer is right: two tensors [networks, answers]."""
    with torch.autocast("cuda", torch.bfloat16):
        logits = forward_many(weights, inputs).float()
    loss = F.cross_entropy(logits.flatten(0, -2), answers.flatten(), reduction="none")
    return loss.view(nets, -1), (logits.argmax(-1) == answers).float().view(nets, -1)


def batch_loss(weights, inputs, answers):
    """Mean loss of every network on its batch, nats per answer."""
    return losses(weights, inputs, answers)[0].mean(1)


@torch.no_grad()
def quality(weights):
    """[2, networks]: loss (nats per answer) and share of right answers of every network on the held-out data."""
    total = torch.zeros(2, nets, device="cuda")
    for i in range(0, len(test_inputs), 512):
        inputs, answers = test_inputs[i:i + 512], test_answers[i:i + 512]
        loss, right = losses(weights, inputs.expand(nets, *inputs.shape), answers.expand(nets, *answers.shape))
        total += torch.stack([loss.mean(1), right.mean(1)]) * len(inputs)
    return total / len(test_inputs)


# ---------------------------------------------------------------- Theta for this architecture

w0 = []
for seed in seeds:
    torch.manual_seed(seed)
    w0.append({name: value.detach() for name, value in make_network().named_parameters()})
w0 = {name: torch.stack([w[name] for w in w0]) for name in w0[0]}

if args.method != "weights":
    theta = load_theta(network)
    a = shell(encode(theta, w0)).float()
    start = decode(theta, a)
    base = {name: w0[name] - start[name] for name in w0}  # at z = a the weights are w0

    def weights_at(z):
        decoded = decode(theta, shell(z))
        return {name: base[name] + decoded[name].float() for name in decoded}

# ---------------------------------------------------------------- optimization

checks, curve, began = [0], [quality(w0)], time.time()
if args.method == "weights":
    params = {name: value.clone().requires_grad_() for name, value in w0.items()}
    optimizer = torch.optim.Adam(params.values(), lr=args.lr)
    mean = {name: value.detach().clone() for name, value in params.items()}
    for step in range(1, args.steps + 1):
        loss = batch_loss(params, *batch())
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
        with torch.no_grad():
            for name in mean:
                mean[name].lerp_(params[name], 1 - args.average)
        if step % args.every == 0:
            checks.append(step)
            curve.append(quality(mean if args.average > 0 else params))

elif args.method == "latent":
    z = a.clone().requires_grad_()
    optimizer = torch.optim.Adam([z], lr=args.lr)
    mean = a.clone()
    for step in range(1, args.steps + 1):
        with torch.autocast("cuda", torch.bfloat16):
            weights = weights_at(z)
        loss = batch_loss(weights, *batch())
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
        with torch.no_grad():
            if step <= SHELL_STEPS:
                z.copy_(shell(z))
            mean.lerp_(shell(z), 1 - args.average)
            if step % args.every == 0:
                checks.append(step)
                with torch.autocast("cuda", torch.bfloat16):
                    curve.append(quality(weights_at(mean if args.average > 0 else z)))

else:
    state = torch.load(ROOT / "runs" / args.run / "checkpoint.pt", map_location="cuda")
    table = state.get("schedule")
    denoiser = Denoiser(**SIZES[state["size"]], memory=state["args"].get("memory", False)).cuda().eval().requires_grad_(False)
    denoiser.load_state_dict(state["ema"])
    scale = state["shift"]["scale"].reshape(-1, 128).median(0).values  # [128]: the SmallCNN spread, median over the chunks
    # The denoiser sees every Theta window separately: the rows of its batch are [networks * windows, chunks per window, 128].
    per_window = lambda value: value.reshape(nets * theta["windows"], -1, value.shape[-1])
    place = per_window(place_features(theta).expand(nets, -1, -1, -1))
    y = torch.zeros_like(a)
    ones, moments, total = torch.ones(nets * theta["windows"], device="cuda"), no_moments(y), torch.zeros_like(y)
    t = args.level * ones
    alpha = schedule(t, table)[0][:, None, None]

    def estimate_at(variable):
        x = alpha * per_window(variable)
        with torch.autocast("cuda", torch.bfloat16):
            out = denoiser(x, t, torch.zeros_like(x), ones, per_window(a), place, 0 * ones, torch.zeros_like(x)).float()
        return clean_estimate(out, x, t, table).view_as(variable)

    with torch.no_grad():
        center = estimate_at(y) if args.center == "start" else torch.zeros_like(y)
        first = estimate_at(y)
        print(f"estimate at the start: mean square {first.pow(2).mean().item():.3f} (of order 1 for SmallCNN); "
              f"loss of the network at the first estimate without subtraction: {quality(weights_at(a + scale * first))[0].mean().item():.3f}", flush=True)
    for step in range(1, args.steps + 1):
        variable = y.requires_grad_()
        estimate = estimate_at(variable)
        with torch.autocast("cuda", torch.bfloat16):
            weights = weights_at(a + scale * (estimate - center))
        loss = batch_loss(weights, *batch())
        through, = torch.autograd.grad(loss.sum(), variable)  # gradient to y through the network, Theta's decoder and the denoiser
        with torch.no_grad():
            y = y.detach() - args.lr / scale * adam_direction(through, moments)
            total, result = running_mean(total, estimate.detach(), moments["count"], args.average)
            if step % args.every == 0:
                checks.append(step)
                point = result if args.average > 0 else estimate.detach()
                with torch.autocast("cuda", torch.bfloat16):
                    curve.append(quality(weights_at(a + scale * (point - center))))

seconds = time.time() - began
curve = torch.stack(curve).cpu()  # [checks, 2, networks]: loss and share of right answers
weights_count = sum(value[0].numel() for value in w0.values())
chunks = f"{theta['tokens']} chunks in {theta['windows']} Theta windows" if args.method != "weights" else "no Theta"
marks = [mark for mark in args.marks if mark <= args.steps]
at = [curve[checks.index(mark)].mean(1) for mark in marks]
label = args.method + (f", {args.run}, level {args.level:g}, subtraction: {args.center}" if args.method == "through" else "")
print(f"{args.net} {WIDTH}x{args.depth}: {weights_count} weights, {chunks}; {task}; seeds {seeds[0]}-{seeds[-1]}; "
      f"{1000 * seconds / args.steps:.0f} ms per step for {nets} networks, checks included")
print(f"held-out data: loss at the start {curve[0, 0].mean().item():.3f}, right answers {100 * curve[0, 1].mean().item():.1f} %; "
      "then after " + " / ".join(str(mark) for mark in marks) + " steps")
print(f"{label} | step {args.lr:g} | average {args.average:g} | loss " + " / ".join(f"{value[0].item():.3f}" for value in at)
      + " | right answers, % " + " / ".join(f"{100 * value[1].item():.1f}" for value in at)
      + f" | best loss of the run {curve[:, 0].mean(1).min().item():.3f}", flush=True)
name = (f"transfer_probe_{args.net}{WIDTH}x{args.depth}_{args.method}{args.lr:g}_mean{args.average:g}"
        + (f"_{args.run}_level{args.level:g}_{args.center}" if args.method == "through" else ""))
torch.save({"args": vars(args), "seeds": seeds, "checks": checks, "curve": curve[:, 0], "accuracy": curve[:, 1]},
           ROOT / "results" / f"{name}.pt")
