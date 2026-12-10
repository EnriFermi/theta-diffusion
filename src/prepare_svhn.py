"""SVHN from the .mat files of http://ufldl.stanford.edu/housenumbers/ (train_32x32.mat, test_32x32.mat) -> one file
svhn.pt: images uint8 [N, 3, 32, 32] and labels 0..9 (the original files store the digit 0 as label 10).
benchmark.load_svhn reads data/svhn/svhn.pt.

    python src/prepare_svhn.py data/svhn data/svhn/svhn.pt
"""
import argparse
from pathlib import Path

import scipy.io
import torch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folder", help="folder with train_32x32.mat and test_32x32.mat")
parser.add_argument("out", help="output file, data/svhn/svhn.pt")
args = parser.parse_args()
folder, out = Path(args.folder), args.out
parts = {}
for part in ("train", "test"):
    mat = scipy.io.loadmat(folder / f"{part}_32x32.mat")
    x = torch.from_numpy(mat["X"]).permute(3, 2, 0, 1).contiguous()  # [32, 32, 3, N] -> [N, 3, 32, 32]
    y = torch.from_numpy(mat["y"].astype("int64")).flatten() % 10
    parts[part] = (x, y)
    print(part, tuple(x.shape), x.dtype, "images per label:", torch.bincount(y).tolist())
torch.save(parts, out)
