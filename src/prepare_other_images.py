"""Four more tasks outside CIFAR, stored like SVHN: data/<name>/<name>.pt with uint8 images [N, 3, 32, 32] and labels 0..9.

MNIST, Fashion-MNIST, KMNIST (grey 28x28): padded with 2 zero pixels on each side to 32x32, the channel repeated three
times; training and test parts as in the datasets themselves. EuroSAT (27,000 colour satellite images 64x64, 10 kinds
of land): halved by 2x2 averaging; the dataset has no split of its own, so the last 4,500 images of a fixed permutation
(seed 0) are the test part. Reads the folders into which torchvision downloaded the datasets; download them first:

    python -c "import torchvision as tv; [c('downloads/' + n, train=t, download=True) for n, c in (('mnist', tv.datasets.MNIST), ('fashion_mnist', tv.datasets.FashionMNIST), ('kmnist', tv.datasets.KMNIST)) for t in (True, False)]; tv.datasets.EuroSAT('downloads/eurosat', download=True)"
    python src/prepare_other_images.py downloads data

Then `--other mnist` (fashion_mnist, kmnist, eurosat) in src/through_denoiser.py and src/latent_adam.py.
"""
import argparse
from pathlib import Path

import torch
import torchvision

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("downloads", help="folder with the torchvision downloads (subfolders mnist, fashion_mnist, kmnist, eurosat)")
parser.add_argument("data", help="the data folder of the repository")
args = parser.parse_args()
downloads, data = Path(args.downloads), Path(args.data)
parts = {}
for name, cls in (("mnist", torchvision.datasets.MNIST), ("fashion_mnist", torchvision.datasets.FashionMNIST),
                  ("kmnist", torchvision.datasets.KMNIST)):
    parts[name] = {}
    for part, train in (("train", True), ("test", False)):
        source = cls(downloads / name, train=train)
        x = torch.nn.functional.pad(source.data, (2, 2, 2, 2))[:, None].repeat(1, 3, 1, 1)
        parts[name][part] = (x, source.targets.long())

source = torchvision.datasets.EuroSAT(downloads / "eurosat")
x = torch.stack([torchvision.transforms.functional.pil_to_tensor(image.convert("RGB")) for image, _ in source])
x = torch.nn.functional.avg_pool2d(x.float(), 2).round().to(torch.uint8)
y = torch.tensor(source.targets)
order = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
x, y = x[order], y[order]
parts["eurosat"] = {"train": (x[:-4500], y[:-4500]), "test": (x[-4500:], y[-4500:])}

for name, both in parts.items():
    (data / name).mkdir(parents=True, exist_ok=True)
    torch.save(both, data / name / f"{name}.pt")
    for part, (x, y) in both.items():
        print(f"{name}, {part}: {tuple(x.shape)}, {x.dtype}; images per label: {torch.bincount(y).tolist()}")
