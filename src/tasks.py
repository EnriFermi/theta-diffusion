"""Tasks: the small CNN of Theta's notebook, and CIFAR images held whole on the device."""
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch.func import functional_call, vmap

DATA = Path(__file__).resolve().parents[1] / "data" / "cifar"  # downloaded here on first use
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class SmallCNN(nn.Module):
    """The network of Theta's notebook (the C10-16 task of NiNo): 14,666 weights, 126 Theta chunks."""

    def __init__(self, classes=10):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, classes))

    def forward(self, x):
        return self.fc(x)


def load_images(name, train, device="cuda"):
    """The images of one split of CIFAR-10 or CIFAR-100 on the device, normalized as in Theta's notebook."""
    dataset = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[name]
    data = dataset(DATA, train=train, download=True)
    x = torch.as_tensor(data.data).float().div(255).permute(0, 3, 1, 2)
    x = (x - torch.tensor(MEAN).view(1, -1, 1, 1)) / torch.tensor(STD).view(1, -1, 1, 1)
    return x.to(device), torch.as_tensor(data.targets).to(device)


def benchmark_cifar10(device="cuda"):
    """The split of Theta's notebook: the last 1/12 of the training images is held out, accuracy on the 10,000 test images."""
    x_train, y_train = load_images("cifar10", True, device)
    keep = len(y_train) - len(y_train) // 12
    x_test, y_test = load_images("cifar10", False, device)
    return x_train[:keep], y_train[:keep], x_test, y_test


def forward_many(network, weights, x):
    """Outputs of a batch of networks: weights with a leading axis of networks, x [networks, images, ...] ->
    [networks, images, classes]."""
    return vmap(lambda w, images: functional_call(network, w, (images,)))(weights, x)


@torch.no_grad()
def test_accuracy(network, weights, x_test, y_test, chunk=2000):
    """Accuracy on the given images in percent, one number per network of the batch."""
    sizes = next(iter(weights.values())).shape[0]
    correct = torch.zeros(sizes, device=x_test.device)
    for i in range(0, len(y_test), chunk):
        logits = forward_many(network, weights, x_test[i:i + chunk].expand(sizes, -1, -1, -1, -1))
        correct += (logits.argmax(-1) == y_test[i:i + chunk]).sum(1)
    return 100 * correct / len(y_test)


# Tasks for training the diffusion model: ten labels, each label the union of k random CIFAR-100 classes.
# Classes 0..79 go into the training networks; classes 80..99 are held out for tasks the diffusion model never saw.
TRAIN_POOL = list(range(80))
HELDOUT_POOL = list(range(80, 100))


def class_images(labels, classes=100):
    """Indices of the images of every class: [classes, images per class] (CIFAR-100 classes have equal sizes)."""
    return torch.stack([(labels == c).nonzero().squeeze(1) for c in range(classes)])


def draw_group_tasks(count, pool, generator, device="cuda", sizes=(1, 2, 4, 8)):
    """Random tasks with 10 labels from the classes in `pool`: a label is k random classes, k from `sizes`,
    at most len(pool) // 10.

    Returns groups [tasks, 10, len(pool) // 10] with class numbers (empty places -1) and k [tasks].
    Labels never share a class; the order of labels is random, so a label can only be learned from the gradient.
    """
    most = len(pool) // 10
    sizes = torch.tensor([s for s in sizes if s <= most], device=device)
    k = sizes[torch.randint(len(sizes), (count,), generator=generator, device=device)]
    order = torch.rand(count, len(pool), generator=generator, device=device).argsort(1)[:, :10 * most]
    groups = torch.tensor(pool, device=device)[order].view(count, 10, most)
    groups[torch.arange(most, device=device).expand(count, 10, most) >= k[:, None, None]] = -1
    return groups, k


# the coarse category (one of 20) of every CIFAR-100 class: the field coarse_labels of the dataset itself
COARSE = [4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11, 6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12,
          14, 16, 9, 11, 5, 5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17, 10, 3, 2, 12, 12, 16, 12, 1,
          9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13, 16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13]


def draw_coarse_tasks(count, pool, generator, device="cuda", k=3):
    """Random tasks with 10 labels from the coarse categories of CIFAR-100: a label is k random classes of `pool` from
    one category, and different labels have different categories (only categories with at least k classes in `pool`
    are used). Such a label is a natural concept made of a few similar classes, like the labels of CIFAR-10, rather than
    a random union of classes. The result has the format of draw_group_tasks."""
    members = [[c for c in pool if COARSE[c] == category] for category in range(20)]
    members = [torch.tensor(group, device=device) for group in members if len(group) >= k]
    groups = torch.full((count, 10, len(pool) // 10), -1, device=device)
    for task in range(count):
        chosen = torch.randperm(len(members), generator=generator, device=device)[:10].tolist()
        for label, category in enumerate(chosen):
            order = torch.randperm(len(members[category]), generator=generator, device=device)[:k]
            groups[task, label, :k] = members[category][order]
    return groups, torch.full((count,), k, device=device)


def group_task_batch(groups, k, by_class, batch, generator):
    """A mini-batch for every task: the label is uniform, and within a label the class and the image are uniform.

    by_class is the class_images table of the split. Returns image indices [tasks, batch] and labels [tasks, batch].
    """
    tasks, device = groups.shape[0], groups.device
    labels = torch.randint(10, (tasks, batch), generator=generator, device=device)
    member = (torch.rand(tasks, batch, generator=generator, device=device) * k[:, None]).long()
    classes = groups[torch.arange(tasks, device=device)[:, None], labels, member]
    images = by_class[classes, torch.randint(by_class.shape[1], (tasks, batch), generator=generator, device=device)]
    return images, labels


def class_images_excluding(labels, excluded, classes=100):
    """Like class_images, but without the images with indices `excluded` (for example copies of CIFAR-10 images).

    After the exclusion classes differ in size; to keep the table rectangular and the image within a class uniform,
    every class is cut to the size of the smallest (the extra images are dropped from the end of the class).
    """
    keep = torch.ones_like(labels, dtype=torch.bool)
    keep[excluded] = False
    rows = [((labels == c) & keep).nonzero().squeeze(1) for c in range(classes)]
    size = min(len(row) for row in rows)
    return torch.stack([row[:size] for row in rows])


def benchmark_cifar10_val(device="cuda"):
    """The held-out part of CIFAR-10: the last 1/12 of the training images (4,166), which Theta's notebook does not use.

    Settings are chosen on these; benchmark_cifar10 returns the other 45,834 training images, with no overlap.
    """
    x, y = load_images("cifar10", True, device)
    keep = len(y) - len(y) // 12
    return x[keep:], y[keep:]

