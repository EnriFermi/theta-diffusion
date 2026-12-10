"""Copies of images between CIFAR-10 and CIFAR-100: which CIFAR-100 images to exclude from the training tasks.

For every CIFAR-10 image (50,000 training and 10,000 test) the nearest CIFAR-100 image is found (all 60,000, all 100
classes, with and without a horizontal flip). An image is brought to zero mean and unit norm over all its 3,072 numbers;
the distance is Euclidean between such vectors (0 to 2; 0 is the same picture up to brightness and contrast). Shifts and
crops are not caught.

The threshold was chosen from the shape of the distribution and from the pairs in the figure
figures/cifar10_cifar100_near_duplicates.png: below 0.2 lie isolated matches of the same photograph, above it the
continuous part of the distribution begins (similar background, different pictures).

Output: results/cifar100_near_duplicates_of_cifar10.pt, {"train": indices in the CIFAR-100 training split, "test":
indices in its test split, "threshold", "pairs": list of (CIFAR-10 split, index, CIFAR-100 split, index, distance)}.
make_zoo.py and the denoiser training use it through tasks.class_images_excluding.

    python src/near_duplicates.py
"""
import argparse
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tasks import MEAN, STD, load_images

THRESHOLD = 0.2
ROOT = Path(__file__).resolve().parents[1]
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # no options; --help prints the description


def unit(x):
    """An image as a vector of 3,072 numbers with zero mean and unit norm."""
    x = x.flatten(1)
    x = x - x.mean(1, keepdim=True)
    return x / x.norm(dim=1, keepdim=True)


cifar10 = torch.cat([load_images("cifar10", True)[0], load_images("cifar10", False)[0]])  # 50,000 + 10,000
cifar100 = torch.cat([load_images("cifar100", True)[0], load_images("cifar100", False)[0]])
target, mirrored = unit(cifar100), unit(cifar100.flip(-1))
nearest, which = [], []
for i in range(0, len(cifar10), 5000):
    x = unit(cifar10[i:i + 5000])
    cosine = torch.maximum(x @ target.T, x @ mirrored.T)
    best, index = cosine.max(1)
    nearest.append((2 - 2 * best).clamp(min=0).sqrt())
    which.append(index)
distance, which = torch.cat(nearest), torch.cat(which)

for t in (0.01, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
    print(f"CIFAR-10 images whose nearest CIFAR-100 image is closer than {t}: {(distance < t).sum().item()}")
close = (distance < THRESHOLD).nonzero().squeeze(1)
pairs = [("train" if i < 50000 else "test", i % 50000, "train" if which[i] < 50000 else "test", which[i].item() % 50000,
          round(distance[i].item(), 4)) for i in close.tolist()]
excluded = which[close].unique()
result = {"train": excluded[excluded < 50000].cpu(), "test": excluded[excluded >= 50000].cpu() - 50000,
          "threshold": THRESHOLD, "pairs": pairs}
torch.save(result, ROOT / "results" / "cifar100_near_duplicates_of_cifar10.pt")
print(f"threshold {THRESHOLD}: {len(close)} CIFAR-10 images; excluded CIFAR-100 images: "
      f"{len(result['train'])} training, {len(result['test'])} test")
for pair in pairs:
    print("  CIFAR-10 {} {} - CIFAR-100 {} {}: distance {}".format(*pair))

# Figure: the distribution of distances and pairs at different distances.
show = lambda image: (image.cpu() * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0)
order = distance.argsort()
picks = order[:len(close)].tolist()
for level in (0.2, 0.25, 0.28, 0.3, 0.32, 0.35, 0.4, 0.5):
    first = (distance[order] >= level).nonzero()[0].item()
    picks += order[first:first + 2].tolist()
fig = plt.figure(figsize=(16, 9))
ax = fig.add_axes([0.05, 0.1, 0.3, 0.8])
ax.hist(distance.cpu().numpy(), bins=200, range=(0, 1.4))
ax.axvline(THRESHOLD, color="black", linestyle=":")
ax.set_yscale("log")
ax.set_xlabel("distance to the nearest CIFAR-100 image")
ax.set_ylabel("CIFAR-10 images (of 60,000)")
for n, p in enumerate(picks[:24]):
    row, col = divmod(n, 6)
    for half, image in enumerate((cifar10[p], cifar100[which[p]])):
        a = fig.add_axes([0.40 + col * 0.1 + half * 0.045, 0.80 - row * 0.2, 0.042, 0.14])
        a.imshow(show(image).numpy())
        a.axis("off")
    fig.text(0.40 + col * 0.1, 0.78 - row * 0.2, f"{distance[p].item():.3f}", fontsize=9)
fig.suptitle("Nearest CIFAR-100 image (right in a pair) to a CIFAR-10 image (left); label: distance, "
             f"dotted line: threshold {THRESHOLD}")
fig.savefig(ROOT / "figures" / "cifar10_cifar100_near_duplicates.png", dpi=110)
