"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)

Optimisation ladder
-------------------
Each step adds exactly ONE change on top of the previous ones, so every bench tag
differs from the one before by a single factor. Pick the step with S1_STEP (name or
index) and use the same name as the bench tag:

    S1_STEP=baseline python run.py s1 bench --tag baseline     # the original code, unchanged
    S1_STEP=amp      python run.py s1 bench --tag amp          # baseline + steps 1..4

    0 baseline  original slow code
    1 nosync    no loss.item() per step (one GPU->CPU sync per step removed)
    2 gpuprep   ship uint8 32x32 tensors, resize + normalise on the GPU (no PIL per image)
    3 infer256  inference batch 16 -> 256
    4 amp       fp16: autocast + GradScaler for train, model.half() for inference
    5 chlast    channels_last memory format (tensor cores prefer NHWC with fp16)
    6 train64   training batch 16 -> 64
    7 workers   DataLoader workers + pin_memory + non_blocking copies
    8 compile   torch.compile for inference (watch the cold start)

Without S1_STEP the default is `workers` (everything except compile).
"""
from __future__ import annotations

import contextlib
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

LADDER = ["baseline", "nosync", "gpuprep", "infer256", "amp", "chlast", "train64", "workers", "compile"]
_step = os.environ.get("S1_STEP", "workers").strip()
STEP = LADDER.index(_step) if _step in LADDER else int(_step)


def _on(name: str) -> bool:
    return STEP >= LADDER.index(name)


IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64 if _on("train64") else 16
INFER_BATCH = 256 if _on("infer256") else 16
NUM_WORKERS = min(2, os.cpu_count() or 1) if _on("workers") else 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x, self.y = d[f"x_{split}"], d[f"y_{split}"]
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        if _on("gpuprep"):
            # Whole split as one uint8 NCHW tensor (~30 MB): indexing it costs almost nothing.
            self.xt = torch.from_numpy(self.x).permute(0, 3, 1, 2).contiguous()
            self.yt = torch.from_numpy(self.y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if _on("gpuprep"):
            return self.xt[i], self.yt[i]          # raw 32x32 uint8; _prep finishes it on the GPU
        img = Image.fromarray(self.x[i]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return self.tf(img), int(self.y[i])


_NORM: dict = {}


def _prep(x: torch.Tensor, device) -> torch.Tensor:
    """Move a batch to the device. A uint8 32x32 batch is resized and normalised there with the
    same maths as PIL bilinear resize -> uint8 -> ToTensor -> Normalize (keeps predictions equal)."""
    x = x.to(device, non_blocking=_on("workers"))
    if x.dtype != torch.uint8:
        return x
    # PIL resizes width first, then height, storing uint8 (rounded half up) after each pass.
    # Doing the same here gives bit-identical pixels to the PIL path (checked on random images).
    h = x.shape[-2]
    x = F.interpolate(x.float(), size=(h, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = x.add_(0.5).floor_().clamp_(0, 255)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    x = x.add_(0.5).floor_().clamp_(0, 255).div_(255)
    key = str(x.device)
    if key not in _NORM:
        _NORM[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                      torch.tensor(STD, device=x.device).view(1, 3, 1, 1))
    mean, std = _NORM[key]
    return (x - mean) / std


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def _loader(split: str, batch: int, shuffle: bool):
    kw: dict = {"num_workers": NUM_WORKERS}
    if NUM_WORKERS > 0:
        kw |= {"pin_memory": torch.cuda.is_available(), "persistent_workers": True}
    return torch.utils.data.DataLoader(ParcelImages(split), batch_size=batch, shuffle=shuffle, **kw)


def train_loader():
    return _loader("train", BATCH_SIZE, shuffle=True)


def infer_loader():
    return _loader("test", INFER_BATCH, shuffle=False)


def _autocast(device):
    if _on("amp") and device.type in ("cuda", "mps"):
        return torch.autocast(device.type, dtype=torch.float16)
    return contextlib.nullcontext()


def _train_baseline(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {np.mean(losses[-100:]):.3f}")
    return losses


def train_one_epoch(model, opt, loader, device) -> list[float]:
    if not _on("nosync"):
        return _train_baseline(model, opt, loader, device)
    model.train()
    if _on("chlast"):
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=_on("amp") and device.type == "cuda")
    losses = []
    for step, (x, y) in enumerate(loader):
        x, y = _prep(x, device), y.to(device, non_blocking=_on("workers"))
        if _on("chlast"):
            x = x.contiguous(memory_format=torch.channels_last)
        with _autocast(device):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())             # stays on the GPU: no sync here
        if step % 100 == 0:                      # one sync every 100 steps, for the progress line
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()   # single sync at the end


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    if _on("amp") and device.type in ("cuda", "mps"):
        model = model.half()
    if _on("chlast"):
        model = model.to(memory_format=torch.channels_last)
    if _on("compile"):
        model = torch.compile(model)
    return model


@torch.no_grad()
def infer_step(model, x):
    if STEP == 0:
        return model(x)
    x = _prep(x, x.device)
    w = next(model.parameters())
    if x.dtype != w.dtype:
        x = x.to(w.dtype)
    if _on("chlast"):
        x = x.contiguous(memory_format=torch.channels_last)
    return model(x)
