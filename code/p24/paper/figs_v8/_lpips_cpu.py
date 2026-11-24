"""LPIPS(alex) on CPU for image pairs given as JSON [[pathA, pathB], ...] on stdin -> JSON list on stdout.

Run with the project environment that already contains `lpips` (p24_diff).  Offline only: exits with code 3 if the AlexNet
backbone weights are not already in TORCH_HOME (no download is ever attempted).  Same convention as code/p24/equiv.py
(inputs in [0,1] mapped to [-1,1], lpips.LPIPS(net='alex')).
"""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
home = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch")))
os.environ["TORCH_HOME"] = str(home)
if not (home / "hub/checkpoints/alexnet-owt-7be5be79.pth").exists():
    sys.stderr.write("alexnet weights not present offline; skipping LPIPS\n")
    sys.exit(3)
import warnings
warnings.filterwarnings("ignore")
import lpips
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)
net = lpips.LPIPS(net="alex", verbose=False).eval()


def load(p):
    a = np.array(Image.open(p).convert("RGB"))
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255.0 * 2 - 1


out = []
with torch.no_grad():
    for a, b in json.load(sys.stdin):
        out.append(float(net(load(a), load(b)).item()))
json.dump(out, sys.stdout)
