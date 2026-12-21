"""
AIE 332 / 64-Prediction Pruning — Self-Contained Study Runner (`study.py`).

Commands (Implementation Plan §06):
  python study.py digits
  python study.py fashion --smoke
  python study.py mnist --smoke
  python study.py cifar10 --smoke
  python study.py fashion --final
  python study.py mnist --final
  python study.py cifar10 --final
  python study.py all --final
  python study.py tune
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gzip
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
TRANSFORM = transforms.ToTensor()


# ---------------------------------------------------------------------------
# 1. Determinism, Hashing & Environment Utilities
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def indices_hash(ids) -> str:
    return sha256_bytes(json.dumps(list(ids), separators=(",", ":")).encode("utf-8"))


def atomic_json(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def environment_metadata(device: torch.device) -> dict:
    try:
        import psutil
        host_memory_bytes = psutil.virtual_memory().total
    except ImportError:
        host_memory_bytes = None
    cpu_name = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else None,
        "cpu_model": cpu_name,
        "logical_cpu_count": os.cpu_count(),
        "host_memory_bytes": host_memory_bytes,
    }


# ---------------------------------------------------------------------------
# 2. Datasets, Disjoint Splits & Corruptions
# ---------------------------------------------------------------------------

DATASET_SPECS = {
    "digits": {
        "cls": None,
        "in_channels": 1,
        "image_size": 28,
        "expected_train_len": 1_797,
        "expected_test_len": 405,
        "source": "UCI Optical Recognition of Handwritten Digits (offline 1,797-example pilot)",
        "license_note": "CC BY 4.0 (UCI Machine Learning Repository, Alpaydin & Kaynak 1998)",
        "classes": [str(i) for i in range(10)],
    },
    "fashion": {
        "cls": datasets.FashionMNIST,
        "in_channels": 1,
        "image_size": 28,
        "expected_train_len": 60_000,
        "expected_test_len": 10_000,
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "license_note": "MIT License (Zalando Research)",
        "classes": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
    },
    "mnist": {
        "cls": datasets.MNIST,
        "in_channels": 1,
        "image_size": 28,
        "expected_train_len": 60_000,
        "expected_test_len": 10_000,
        "source": "http://yann.lecun.com/exdb/mnist/",
        "license_note": "Creative Commons Attribution-ShareAlike 3.0",
        "classes": [str(i) for i in range(10)],
    },
    "cifar10": {
        "cls": datasets.CIFAR10,
        "in_channels": 3,
        "image_size": 32,
        "expected_train_len": 50_000,
        "expected_test_len": 10_000,
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "license_note": "Academic citation terms (Krizhevsky, 2009); CIFAR-10-C protocol (Hendrycks & Dietterich, 2019)",
        "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
    },
}


def load_offline_digits(data_dir: Path | str) -> tuple[TensorDataset, torch.Tensor]:
    cache_pt = Path(data_dir) / "digits_1797.pt"
    if cache_pt.exists():
        saved = torch.load(cache_pt, weights_only=True)
        imgs, targets = saved["images"], saved["targets"]
    else:
        try:
            from sklearn.datasets import load_digits
            d = load_digits()
            raw_x = torch.tensor(d.images, dtype=torch.float32) / 16.0
            targets = torch.tensor(d.target, dtype=torch.long)
        except ImportError:
            url = "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/digits.csv.gz"
            gz_path = Path(data_dir) / "digits.csv.gz"
            gz_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, gz_path)
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                arr = np.loadtxt(f, delimiter=",")
            raw_x = torch.tensor(arr[:, :-1].reshape(-1, 8, 8), dtype=torch.float32) / 16.0
            targets = torch.tensor(arr[:, -1], dtype=torch.long)

        assert len(targets) == 1_797
        imgs = F.interpolate(raw_x.unsqueeze(1), size=(28, 28), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"images": imgs, "targets": targets}, cache_pt)

    ds = TensorDataset(imgs, targets)
    ds.targets = targets
    return ds, targets


def stratified_split_indices(targets, sizes: tuple[int, int, int], seed: int) -> list[list[int]]:
    targets = torch.as_tensor(targets, dtype=torch.long)
    labels = torch.unique(targets, sorted=True)
    if sum(sizes) > len(targets):
        raise ValueError("Requested split exceeds source training data")
    rng = np.random.default_rng(seed)
    class_ids = [torch.where(targets == label)[0].cpu().numpy() for label in labels]
    class_lens = np.asarray([len(ids) for ids in class_ids])
    raw = np.outer(class_lens, np.asarray(sizes)) / len(targets)
    counts = np.floor(raw).astype(int)
    deficits = np.asarray(sizes) - counts.sum(axis=0)
    n_cols = 2 if sum(sizes) == len(targets) else 3
    for column in range(n_cols):
        deficit = int(deficits[column])
        if deficit > 0:
            order = np.argsort(-(raw[:, column] - counts[:, column]))
            counts[order[:deficit], column] += 1
    if sum(sizes) == len(targets):
        counts[:, 2] = class_lens - counts[:, 0] - counts[:, 1]
    allocations = []
    for row, ids in zip(counts, class_ids):
        rng.shuffle(ids)
        a, b, c = row.tolist()
        allocations.append((ids[:a], ids[a : a + b], ids[a + b : a + b + c]))
    groups = [[], [], []]
    for group in allocations:
        for j in range(3):
            groups[j].extend(group[j].tolist())
    if [len(x) for x in groups] != list(sizes):
        raise RuntimeError(f"Bad partition sizes: {[len(x) for x in groups]}")
    return groups


def dataset_source_metadata(name: str, ds, data_dir: Path | str | None = None) -> dict:
    spec = DATASET_SPECS[name]
    resources = getattr(ds, "resources", [])
    checksums = {}
    if name == "digits" and data_dir is not None:
        pt = Path(data_dir) / "digits_1797.pt"
        if pt.exists():
            checksums[pt.name] = file_sha256(pt)
    else:
        raw_dir = Path(getattr(ds, "raw_folder", Path(ds.root) / ds.__class__.__name__ / "raw"))
        if raw_dir.exists():
            for path in sorted(raw_dir.glob("*")):
                if path.is_file():
                    checksums[path.name] = file_sha256(path)
        elif hasattr(ds, "root") and (Path(ds.root) / "cifar-10-batches-py").exists():
            for path in sorted((Path(ds.root) / "cifar-10-batches-py").glob("data_batch_*")):
                if path.is_file():
                    checksums[path.name] = file_sha256(path)
    return {
        "source": spec["source"],
        "resources": resources,
        "license_note": spec["license_note"],
        "raw_file_sha256": checksums,
    }


def load_training_partition(name: str, data_dir: Path | str, sizes: tuple[int, int, int], split_seed: int):
    if name == "digits":
        full, targets = load_offline_digits(data_dir)
        train_ids, cal_ids, eval_ids = stratified_split_indices(targets, sizes, split_seed)
        assert set(train_ids).isdisjoint(cal_ids) and set(train_ids).isdisjoint(eval_ids) and set(cal_ids).isdisjoint(eval_ids)
        return None, full, train_ids, cal_ids, eval_ids

    spec = DATASET_SPECS[name]
    cls = spec["cls"]
    full = cls(str(data_dir), train=True, download=True, transform=TRANSFORM)
    assert len(full) == spec["expected_train_len"]
    train_ids, cal_ids, dev_ids = stratified_split_indices(full.targets, sizes, split_seed)
    assert set(train_ids).isdisjoint(cal_ids) and set(train_ids).isdisjoint(dev_ids) and set(cal_ids).isdisjoint(dev_ids)
    return cls, full, train_ids, cal_ids, dev_ids


def load_test_partition(name: str, data_dir: Path | str):
    spec = DATASET_SPECS[name]
    test_set = spec["cls"](str(data_dir), train=False, download=True, transform=TRANSFORM)
    assert len(test_set) == spec["expected_test_len"]
    return test_set


def cifar10c_file(data_dir: Path | str, name: str) -> Path:
    path = Path(data_dir) / "CIFAR-10-C" / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing CIFAR-10-C file: {path}. Download the official CIFAR-10-C archive and place its .npy files in data/CIFAR-10-C/."
        )
    return path


def load_cifar10c_corruption(data_dir: Path | str, kind: str, device: torch.device | str = "cpu", severity: int = 3) -> torch.Tensor:
    """Load official CIFAR-10-C severity-3 images in official test-ID order."""
    path = cifar10c_file(data_dir, f"{kind}.npy")
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 4 or arr.shape[0] != 50_000 or arr.shape[1:] != (32, 32, 3):
        raise ValueError(f"Unexpected CIFAR-10-C shape in {path}: {arr.shape}")
    if severity not in range(1, 6):
        raise ValueError(f"CIFAR-10-C severity must be in [1, 5], got {severity}")
    start = (severity - 1) * 10_000
    severity_images = np.array(arr[start : start + 10_000], copy=True)
    return torch.from_numpy(severity_images).permute(0, 3, 1, 2).to(torch.float32).div_(255.0).to(device)


def _cifar10c_fog_veil(n: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(10_310)
    c1 = F.interpolate(torch.rand((n, 1, 4, 4), generator=gen), size=(h, w), mode="bilinear", align_corners=False)
    c2 = F.interpolate(torch.rand((n, 1, 8, 8), generator=gen), size=(h, w), mode="bilinear", align_corners=False)
    c3 = F.interpolate(torch.rand((n, 1, 16, 16), generator=gen), size=(h, w), mode="bilinear", align_corners=False)
    return (0.55 * c1 + 0.30 * c2 + 0.15 * c3).clamp(0.0, 1.0).to(device=device, dtype=dtype)


def corrupt(images: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "clean":
        return images
    if kind == "shift_right_2":
        return F.pad(images[:, :, :, :-2], (2, 0, 0, 0), value=0.0)
    if kind == "mean_blur_3x3":
        c = images.shape[1]
        kernel = torch.ones(c, 1, 3, 3, device=images.device, dtype=images.dtype) / 9.0
        return F.conv2d(images, kernel, padding=1, groups=c)
    if kind == "black_square_7x7":
        out = images.clone()
        h, w = images.shape[2], images.shape[3]
        r0, c0 = (h - 7) // 2, (w - 7) // 2
        out[:, :, r0 : r0 + 7, c0 : c0 + 7] = 0.0
        return out
    if kind == "reduced_contrast":
        return (0.5 * images + 0.25).clamp(0.0, 1.0)
    if kind == "motion_blur":
        c = images.shape[1]
        diag = torch.eye(7, device=images.device, dtype=images.dtype) / 7.0
        kernel = diag.unsqueeze(0).unsqueeze(0).repeat(c, 1, 1, 1)
        return F.conv2d(F.pad(images, (3, 3, 3, 3), mode="reflect"), kernel, padding=0, groups=c).clamp(0.0, 1.0)
    if kind == "fog":
        n, _, h, w = images.shape
        veil = _cifar10c_fog_veil(n, h, w, images.device, images.dtype)
        max_val = images.amax(dim=(1, 2, 3), keepdim=True).clamp(min=0.5)
        return ((images + 1.5 * veil) / (max_val + 1.5)).clamp(0.0, 1.0)
    if kind == "brightness":
        return (images + 0.30 * (1.0 - 0.35 * images)).clamp(0.0, 1.0)
    if kind == "pixelate":
        h, w = images.shape[2], images.shape[3]
        small = F.interpolate(images, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(h, w), mode="nearest").clamp(0.0, 1.0)
    raise ValueError(f"Unknown corruption kind: {kind}")


def validation_synthetic_corruptions(images: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cpu_img = images.detach().cpu()
    awgn = (cpu_img + 0.15 * torch.randn(cpu_img.shape, generator=gen)).clamp(0.0, 1.0)
    shift_up = F.pad(cpu_img[:, :, 2:, :], (0, 0, 0, 2), mode="replicate")
    gamma_dark = cpu_img.clamp(1e-4, 1.0).pow(1.6).clamp(0.0, 1.0)
    return {"val_awgn": awgn.to(images.device), "val_shift_up": shift_up.to(images.device), "val_gamma_dark": gamma_dark.to(images.device)}


# ---------------------------------------------------------------------------
# 3. Models, Physically Compact Sub-Networks & Training
# ---------------------------------------------------------------------------

def feature_indices(channels, device: torch.device) -> torch.Tensor:
    ids = torch.as_tensor(channels, dtype=torch.long, device=device)
    return (ids[:, None] * 16 + torch.arange(16, device=device)).reshape(-1)


class ReferenceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=3)
        self.conv2 = nn.Conv2d(12, 32, kernel_size=3)
        self.pool = nn.MaxPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Linear(32 * 4 * 4, 10)

    @property
    def prunable_conv(self) -> nn.Conv2d:
        return self.conv2

    @property
    def full_width(self) -> int:
        return 32

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        return torch.flatten(self.adaptive_pool(torch.relu(self.conv2(x))), start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def make_compact(self, channels) -> nn.Module:
        device = self.conv2.weight.device
        ids = torch.as_tensor(channels, dtype=torch.long, device=device)
        conv1 = copy.deepcopy(self.conv1).to(device)
        conv2 = nn.Conv2d(12, len(ids), kernel_size=3, device=device)
        fids = feature_indices(channels, device)
        head = nn.Linear(len(fids), 10, device=device)
        with torch.no_grad():
            conv2.weight.copy_(self.conv2.weight.index_select(0, ids))
            conv2.bias.copy_(self.conv2.bias.index_select(0, ids))
            head.weight.copy_(self.classifier.weight.index_select(1, fids))
            head.bias.copy_(self.classifier.bias)
        return CompactCNN(conv1, conv2, head).to(device)


class CompactCNN(nn.Module):
    def __init__(self, conv1: nn.Conv2d, conv2: nn.Conv2d, classifier: nn.Linear):
        super().__init__()
        self.conv1, self.conv2, self.classifier = conv1, conv2, classifier
        self.pool = nn.MaxPool2d(2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.conv1(x)))
        return self.classifier(torch.flatten(self.adaptive_pool(torch.relu(self.conv2(x))), 1))


class CIFARReferenceCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Conv2d(48, 64, kernel_size=3, padding=1)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Linear(64 * 4 * 4, 10)

    @property
    def prunable_conv(self) -> nn.Conv2d:
        return self.conv3

    @property
    def full_width(self) -> int:
        return 64

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.adaptive_pool(torch.relu(self.conv3(self.stem(x)))), start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def make_compact(self, channels) -> nn.Module:
        device = self.conv3.weight.device
        ids = torch.as_tensor(channels, dtype=torch.long, device=device)
        stem = copy.deepcopy(self.stem).to(device)
        conv3 = nn.Conv2d(48, len(ids), kernel_size=3, padding=1, device=device)
        fids = feature_indices(channels, device)
        head = nn.Linear(len(fids), 10, device=device)
        with torch.no_grad():
            conv3.weight.copy_(self.conv3.weight.index_select(0, ids))
            conv3.bias.copy_(self.conv3.bias.index_select(0, ids))
            head.weight.copy_(self.classifier.weight.index_select(1, fids))
            head.bias.copy_(self.classifier.bias)
        return CompactCIFARCNN(stem, conv3, head).to(device)


class CompactCIFARCNN(nn.Module):
    def __init__(self, stem: nn.Module, conv3: nn.Conv2d, classifier: nn.Linear):
        super().__init__()
        self.stem, self.conv3, self.classifier = stem, conv3, classifier
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.adaptive_pool(torch.relu(self.conv3(self.stem(x)))), 1))


def build_reference_model(dataset_name: str) -> nn.Module:
    if dataset_name in ("fashion", "mnist", "digits"):
        model = ReferenceCNN()
        assert sum(p.numel() for p in model.parameters()) == 8_738
        return model
    if dataset_name == "cifar10":
        model = CIFARReferenceCNN()
        assert sum(p.numel() for p in model.parameters()) == 49_122
        return model
    raise ValueError(f"Unsupported dataset: {dataset_name}")


@torch.no_grad()
def count_parameters_and_macs(model: nn.Module, input_shape: tuple[int, int, int]) -> dict[str, int]:
    params = sum(p.numel() for p in model.parameters())
    macs = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, inp, out):
        nonlocal macs
        _, c_out, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        macs += int(c_out * h_out * w_out * (module.in_channels // module.groups) * k_h * k_w)

    def linear_hook(module: nn.Linear, inp, out):
        nonlocal macs
        macs += int(module.in_features * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    model(torch.zeros((1, *input_shape), device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return {"parameters": int(params), "macs": int(macs)}


def make_loader(ds, batch_size: int, shuffle: bool, seed: int, device: torch.device) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=torch.Generator().manual_seed(seed), pin_memory=(device.type == "cuda"))


@torch.no_grad()
def accuracy(model: nn.Module, ds, batch_size: int, device: torch.device) -> float:
    model.eval()
    good = total = 0
    for x, y in make_loader(ds, batch_size=batch_size, shuffle=False, seed=0, device=device):
        x, y = x.to(device), y.to(device)
        good += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    return good / total


def train_reference(dataset_name: str, train_set, dev_set, seed: int, epochs: int, batch_size: int, lr: float, weight_decay: float, device: torch.device):
    seed_everything(seed)
    model = build_reference_model(dataset_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        loss_sum = seen = 0
        for x, y in make_loader(train_set, batch_size=batch_size, shuffle=True, seed=seed + epoch, device=device):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
        history.append({"epoch": epoch + 1, "train_loss": float(loss_sum / seen), "development_accuracy": float(accuracy(model, dev_set, batch_size=256, device=device))})
    return model, history, float(time.perf_counter() - start)


# ---------------------------------------------------------------------------
# 4. Candidate Bank, 10 Equal-Budget Selection Rules & Evaluation
# ---------------------------------------------------------------------------

def make_candidate_bank(reference, widths, candidates_per_width: int, seed: int, product_jitter_scale: float = 0.05) -> dict[int, list[dict]]:
    c_total = reference.full_width
    incoming = reference.prunable_conv.weight.detach().abs().sum((1, 2, 3))
    outgoing = reference.classifier.weight.detach().abs().reshape(10, c_total, 4, 4).sum((0, 2, 3))
    importance = {
        "incoming_l1": incoming.cpu().numpy(),
        "outgoing_l1": outgoing.cpu().numpy(),
        "product_l1": (incoming * outgoing).cpu().numpy(),
    }
    rng = np.random.default_rng(seed)
    bank: dict[int, list[dict]] = {}
    for width in widths:
        items: list[dict] = []
        seen: set[tuple[int, ...]] = set()

        def add(name: str, score: np.ndarray, source: str | None = None, perturbation_sd: float | None = None) -> None:
            order = np.lexsort((np.arange(c_total), -score))
            channels = tuple(sorted(order[:width].tolist()))
            if channels not in seen and len(items) < candidates_per_width:
                seen.add(channels)
                items.append({"id": f"w{width}_{name}", "width": int(width), "channels": channels, "importance_source": source or name, "perturbation_sd": perturbation_sd})

        for name in ("incoming_l1", "outgoing_l1", "product_l1"):
            add(name, importance[name])

        base = importance["product_l1"]
        base_scale = max(float(base.std()), float(np.max(np.abs(base))) * 1e-6, 1e-12)
        attempt = 0
        while len(items) < candidates_per_width and attempt < 10_000:
            jitter_sd = base_scale * product_jitter_scale * min(2.0 ** (attempt // 25), 1e6)
            add(f"product_jitter_{attempt:03d}", base + rng.normal(0.0, jitter_sd, size=c_total), source="product_l1", perturbation_sd=float(jitter_sd))
            attempt += 1
        if len(items) != candidates_per_width:
            raise RuntimeError(f"Unable to build unique bank for width {width}")
        bank[width] = items
    return bank


@torch.no_grad()
def build_and_check_bank(reference, bank: dict[int, list[dict]], check_set, input_shape: tuple[int, int, int], device: torch.device) -> float:
    batch = torch.stack([check_set[i][0] for i in range(min(64, len(check_set)))]).to(device)
    reference.eval()
    feats = reference.features(batch)
    max_error = 0.0
    expected_28 = {16: 4_434, 24: 6_586}
    for width, items in bank.items():
        expected_cost = None
        for item in items:
            compact = reference.make_compact(item["channels"]).to(device).eval()
            cost = count_parameters_and_macs(compact, input_shape)
            if reference.full_width == 32 and width in expected_28:
                assert cost["parameters"] == expected_28[width]
            if expected_cost is None:
                expected_cost = cost
            else:
                assert cost == expected_cost
            item["model"], item["parameters"], item["macs"] = compact, cost["parameters"], cost["macs"]
            fids = feature_indices(item["channels"], feats.device)
            fast_logits = F.linear(feats.index_select(1, fids), reference.classifier.weight.index_select(1, fids), reference.classifier.bias)
            max_error = max(max_error, float((fast_logits - compact(batch)).abs().max().item()))
    if max_error > 1e-5:
        raise AssertionError(f"Cached/compact logit mismatch: {max_error}")
    return max_error


def calibration_draw(full_dataset, calibration_ids: list[int], max_budget: int, seed: int, noise_sigma: float, device: torch.device):
    rng = np.random.default_rng(seed)
    ids = rng.choice(calibration_ids, size=max_budget, replace=False).tolist()
    clean = torch.stack([full_dataset[int(i)][0] for i in ids])
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    noisy = (clean + noise_sigma * torch.randn(clean.shape, generator=gen)).clamp(0.0, 1.0)
    return ids, clean.to(device), noisy.to(device)


@torch.no_grad()
def cached_candidate_scores(reference, items: list[dict], clean: torch.Tensor, noisy: torch.Tensor) -> dict[str, dict[str, np.ndarray]]:
    reference.eval()
    clean_features = reference.features(clean)
    noisy_features = reference.features(noisy)
    teacher_clean = reference.classifier(clean_features).softmax(1)
    teacher_noisy = reference.classifier(noisy_features).softmax(1)
    k_half = len(clean) // 2
    scores = {}
    for item in items:
        fids = feature_indices(item["channels"], clean_features.device)
        head = item["model"].classifier
        clean_logits = F.linear(clean_features.index_select(1, fids), head.weight, head.bias)
        noisy_logits = F.linear(noisy_features.index_select(1, fids), head.weight, head.bias)
        ck = F.kl_div(clean_logits.log_softmax(1), teacher_clean, reduction="none").sum(1)
        nk = F.kl_div(noisy_logits.log_softmax(1), teacher_noisy, reduction="none").sum(1)
        student = F.kl_div(noisy_logits[:k_half].log_softmax(1), clean_logits[:k_half].softmax(1), reduction="none").sum(1)
        scores[item["id"]] = {"clean": ck.cpu().numpy(), "noisy": nk.cpu().numpy(), "student": student.cpu().numpy()}
    return scores


def policy_scores_and_diagnostics(raw: dict[str, dict[str, np.ndarray]], budget: int) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    n = budget // 2
    names = ("distinct_clean", "matched_max", "shuffled_max", "paired_mean", "mixed_distinct", "noisy_only", "upper_half_mean", "student_only")
    result: dict[str, dict[str, float]] = {name: {} for name in names}
    corrs = []
    for cid, values in raw.items():
        clean, noisy = values["clean"][:budget], values["noisy"][:budget]
        result["distinct_clean"][cid] = float(clean.mean())
        result["matched_max"][cid] = float(np.maximum(clean[:n], noisy[:n]).mean())
        cross_max = np.maximum(clean[:n, None], noisy[None, :n])
        result["shuffled_max"][cid] = float(cross_max[~np.eye(n, dtype=bool)].mean())
        result["paired_mean"][cid] = float(np.r_[clean[:n], noisy[:n]].mean())
        result["mixed_distinct"][cid] = float(np.r_[clean[:n], noisy[n:budget]].mean())
        result["noisy_only"][cid] = float(noisy.mean())
        paired = np.r_[clean[:n], noisy[:n]]
        result["upper_half_mean"][cid] = float(np.partition(paired, -n)[-n:].mean())
        result["student_only"][cid] = float(values["student"][:n].mean())
        if np.std(clean[:n]) > 1e-12 and np.std(noisy[:n]) > 1e-12:
            corrs.append(float(np.corrcoef(clean[:n], noisy[:n])[0, 1]))
    mean_rho = float(np.mean(corrs)) if corrs else 0.0
    return result, {"mean_paired_kl_corr_rho": mean_rho, "effective_sample_size_ratio": float(1.0 / (1.0 + max(mean_rho, 0.0)))}


def calibration_manifest(policy: str, budget: int, m_candidates: int, ids: list[int], draw_seed: int, clean: torch.Tensor, noisy: torch.Tensor, noise_sigma: float):
    n = budget // 2
    if policy in ("magnitude", "random"):
        return [], "none", None, {"reference": 0, "candidates": 0, "total": 0}
    if policy == "distinct_clean":
        used_ids, kind, views, ref_out = ids[:budget], "clean", (clean[:budget],), budget
    elif policy == "noisy_only":
        used_ids, kind, views, ref_out = ids[:budget], "noisy", (noisy[:budget],), budget
    elif policy == "mixed_distinct":
        used_ids, kind, views, ref_out = ids[:budget], "mixed_clean_noisy", (clean[:n], noisy[n:budget]), budget
    elif policy == "student_only":
        used_ids, kind, views, ref_out = ids[:n], "matched_clean_noisy_pairs_student_only", (clean[:n], noisy[:n]), 0
    else:
        used_ids, kind, views, ref_out = ids[:n], "matched_clean_noisy_pairs", (clean[:n], noisy[:n]), budget
    cand_out = m_candidates * budget
    info = {"reference": int(ref_out), "candidates": int(cand_out), "total": int(ref_out + cand_out)}
    header = json.dumps({"ids": used_ids, "noise_seed": draw_seed + 1, "sigma": noise_sigma, "budget": budget, "view_kind": kind}, separators=(",", ":")).encode("utf-8")
    pixels = b"".join(v.detach().cpu().numpy().tobytes() for v in views)
    return used_ids, kind, sha256_bytes(header + pixels), info


@torch.no_grad()
def prepare_test_views(
    test_set,
    distortions,
    device: torch.device,
    data_dir: Path | str,
    cifar10c_severity: int = 3,
    use_official_cifar10c: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=0)
    images, labels = [], []
    for x, y in loader:
        images.append(x)
        labels.append(y)
    clean = torch.cat(images).cpu()
    labels = torch.cat(labels)
    if use_official_cifar10c and clean.shape[1:] == (3, 32, 32) and len(labels) == 10_000:
        cifar_labels_path = cifar10c_file(data_dir, "labels.npy")
        cifar_labels = np.load(cifar_labels_path)
        start = (cifar10c_severity - 1) * 10_000
        if cifar_labels.shape == (50_000,):
            cifar_labels = cifar_labels[start : start + 10_000]
        if cifar_labels.shape != (10_000,) or not np.array_equal(cifar_labels.astype(np.int64), labels.numpy()):
            raise ValueError("CIFAR-10-C labels do not match the official CIFAR-10 test ID order")
        views = {"clean": clean}
        for kind in distortions:
            views[kind] = load_cifar10c_corruption(data_dir, kind, severity=cifar10c_severity)
        return views, labels
    clean_device = clean.to(device)
    return {kind: corrupt(clean_device, kind).cpu() for kind in ("clean", *distortions)}, labels


@torch.no_grad()
def evaluate_reference_and_bank(reference, bank: dict[int, list[dict]], test_views: dict[str, torch.Tensor], labels: torch.Tensor, distortions, device: torch.device, batch_size: int = 256):
    reference.eval()
    candidates = [c for items in bank.values() for c in items]
    widths = {c["id"]: w for w, items in bank.items() for c in items}
    fids_map = {c["id"]: feature_indices(c["channels"], device) for c in candidates}
    model_ids = ["reference"] + [c["id"] for c in candidates]
    metrics = {cid: {} for cid in model_ids}
    predictions_by_kind: dict[str, dict[str, np.ndarray]] = {}
    n_total = len(labels)

    for kind, images_cpu in test_views.items():
        correct = {cid: 0 for cid in model_ids}
        preds_store = {cid: [] for cid in model_ids}
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            images, targets = images_cpu[start:end].to(device), labels[start:end].to(device)
            features = reference.features(images)
            ref_pred = F.linear(features, reference.classifier.weight, reference.classifier.bias).argmax(1)
            correct["reference"] += int((ref_pred == targets).sum().item())
            preds_store["reference"].append(ref_pred.cpu().numpy())
            for candidate in candidates:
                cid = candidate["id"]
                head = candidate["model"].classifier
                c_pred = F.linear(features.index_select(1, fids_map[cid]), head.weight, head.bias).argmax(1)
                correct[cid] += int((c_pred == targets).sum().item())
                preds_store[cid].append(c_pred.cpu().numpy())
        predictions_by_kind[kind] = {cid: np.concatenate(preds_store[cid]) for cid in model_ids}
        for cid in model_ids:
            metrics[cid][kind] = float(correct[cid] / n_total)

    for cid in model_ids:
        metrics[cid]["mean_corruption_accuracy"] = float(np.mean([metrics[cid][k] for k in distortions]))
    return metrics, widths, predictions_by_kind


def audit_bidirectional_failures(dataset_name: str, seed: int, width: int, results_subset: list[dict], predictions_by_kind: dict[str, dict[str, np.ndarray]], labels: torch.Tensor, distortions) -> list[dict]:
    truth = labels.detach().cpu().numpy()
    by_draw: dict[int, dict[str, str]] = {}
    for r in results_subset:
        if r["budget"] == 64:
            by_draw.setdefault(r["draw"], {})[r["policy"]] = r["winner"]
    chosen_draw = next((d for d in sorted(by_draw) if by_draw[d].get("distinct_clean") != by_draw[d].get("matched_max")), 0)
    winners = by_draw.get(chosen_draw, {})
    if not {"distinct_clean", "matched_max", "shuffled_max", "magnitude"}.issubset(winners):
        return []

    audit_records = []
    for kind in ("clean", *distortions):
        preds = predictions_by_kind[kind]
        ref_p, dc_p, mm_p, shuf_p, mag_p = preds["reference"], preds[winners["distinct_clean"]], preds[winners["matched_max"]], preds[winners["shuffled_max"]], preds[winners["magnitude"]]

        def pack(idxs):
            return [
                {
                    "test_id": int(i),
                    "true_label": int(truth[i]),
                    "reference_pred": int(ref_p[i]),
                    "distinct_clean_mask": winners["distinct_clean"],
                    "distinct_clean_pred": int(dc_p[i]),
                    "matched_max_mask": winners["matched_max"],
                    "matched_max_pred": int(mm_p[i]),
                    "shuffled_max_mask": winners["shuffled_max"],
                    "shuffled_max_pred": int(shuf_p[i]),
                    "magnitude_mask": winners["magnitude"],
                    "magnitude_pred": int(mag_p[i]),
                }
                for i in idxs
            ]

        audit_records.append(
            {
                "dataset": dataset_name,
                "seed": int(seed),
                "width": int(width),
                "budget": 64,
                "audited_draw": int(chosen_draw),
                "view_kind": kind,
                "winners": winners,
                "counts": {
                    "distinct_clean_right_matched_max_wrong": int(((dc_p == truth) & (mm_p != truth)).sum()),
                    "matched_max_right_distinct_clean_wrong": int(((mm_p == truth) & (dc_p != truth)).sum()),
                    "reference_wrong_distinct_clean_right": int(((ref_p != truth) & (dc_p == truth)).sum()),
                    "reference_right_distinct_clean_wrong": int(((ref_p == truth) & (dc_p != truth)).sum()),
                },
                "examples_favoring_distinct_clean": pack(np.flatnonzero((dc_p == truth) & (mm_p != truth))[:8]),
                "examples_favoring_matched_max": pack(np.flatnonzero((mm_p == truth) & (dc_p != truth))[:8]),
                "examples_reference_wrong_pruned_right": pack(np.flatnonzero((ref_p != truth) & (dc_p == truth))[:8]),
                "examples_reference_right_pruned_wrong": pack(np.flatnonzero((ref_p == truth) & (dc_p != truth))[:8]),
            }
        )
    return audit_records


def compute_policy_contrast(rows: list[dict], seeds: list[int], width: int, budget: int, policy_a: str, policy_b: str, metric: str = "mean_corruption_accuracy", practical_threshold: float = 0.005) -> dict:
    subset = [r for r in rows if r["width"] == width and r["budget"] == budget and r["policy"] in (policy_a, policy_b)]
    per_pol: dict[str, dict[int, float]] = {policy_a: {}, policy_b: {}}
    for pol in (policy_a, policy_b):
        for seed in seeds:
            vals = [r["regret"] if metric == "regret" else r["selected_metrics"][metric] for r in subset if r["policy"] == pol and r["seed"] == seed]
            per_pol[pol][seed] = float(np.mean(vals))
    diffs = [per_pol[policy_a][s] - per_pol[policy_b][s] for s in seeds]
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    tcrit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_p = float(2.0 * (1.0 - student_t.cdf(abs(mean / se), df=n - 1))) if n > 1 and se > 1e-15 else 1.0
    null_means = [abs(float(np.mean(d * np.asarray(signs)))) for signs in product((-1, 1), repeat=n)]
    sign_p = float(np.mean(np.asarray(null_means) >= abs(mean) - 1e-15))
    return {
        "contrast": f"{policy_a} - {policy_b}",
        "metric": metric,
        "width": int(width),
        "budget": int(budget),
        "mean_a": float(np.mean([per_pol[policy_a][s] for s in seeds])),
        "mean_b": float(np.mean([per_pol[policy_b][s] for s in seeds])),
        "by_seed_difference": diffs,
        "n_training_seeds": int(n),
        "mean_difference": mean,
        "sample_sd": sd,
        "approx_95pct_paired_t_interval": [float(mean - tcrit * se), float(mean + tcrit * se)],
        "paired_t_p": t_p,
        "exact_two_sided_sign_flip_p": sign_p,
        "sign_flip_assumption": "sign exchangeability across independent training seeds conditional on fixed split",
        "practical_threshold": float(practical_threshold),
        "exceeds_practical_threshold": bool(abs(mean) >= practical_threshold),
    }


# ---------------------------------------------------------------------------
# 5. Blind Two-Phase Execution & Development-Only Tuning
# ---------------------------------------------------------------------------

def _seed_selection_worker(task_args) -> dict:
    dataset_name, dataset_index, seed, bench_cfg, global_cfg, data_dir_str, run_dir_str, split_hash, config_hash, reuse_checkpoints, threads_per_worker = task_args
    torch.set_num_threads(threads_per_worker)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir, run_dir = Path(data_dir_str), Path(run_dir_str)
    spec = DATASET_SPECS[dataset_name]
    input_shape = (spec["in_channels"], spec["image_size"], spec["image_size"])
    third_size = bench_cfg.get("development_size", bench_cfg.get("evaluation_size"))
    _, full, train_ids, cal_ids, dev_ids = load_training_partition(dataset_name, data_dir, (bench_cfg["train_size"], bench_cfg["calibration_size"], third_size), global_cfg["split_seed"])
    train_set = Subset(full, train_ids)
    check_set = train_set if dataset_name == "digits" else Subset(full, dev_ids)

    checkpoint = run_dir / f"{dataset_name}_reference_seed_{seed}.pt"
    if reuse_checkpoints and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        reference = build_reference_model(dataset_name).to(device)
        reference.load_state_dict(saved["state_dict"])
        history, training_seconds = saved["history"], float(saved.get("training_seconds", 0.0))
    else:
        reference, history, training_seconds = train_reference(
            dataset_name, train_set, check_set, seed, bench_cfg["epochs"], bench_cfg["batch_size"], bench_cfg["learning_rate"], bench_cfg.get("weight_decay", 0.0), device
        )
        tmp_ckpt = checkpoint.with_suffix(f".{seed}.pt.tmp")
        torch.save({"state_dict": reference.cpu().state_dict(), "seed": seed, "history": history, "training_seconds": training_seconds}, tmp_ckpt)
        tmp_ckpt.replace(checkpoint)
        reference.to(device)

    ref_cost = count_parameters_and_macs(reference, input_shape)
    bank = make_candidate_bank(reference, bench_cfg["widths"], global_cfg["candidates_per_width"], seed, global_cfg["product_jitter_scale"])
    equivalence_error = build_and_check_bank(reference, bank, check_set, input_shape, device)

    records = []
    for width, candidates in bank.items():
        records.append({
            "record_type": "candidate_bank",
            "dataset": dataset_name,
            "seed": int(seed),
            "width": int(width),
            "reference_parameters": ref_cost["parameters"],
            "reference_macs": ref_cost["macs"],
            "equivalence_max_error": equivalence_error,
            "candidates": [{"id": c["id"], "channels": list(c["channels"]), "parameters": c["parameters"], "macs": c["macs"], "importance_source": c["importance_source"], "perturbation_sd": c["perturbation_sd"]} for c in candidates],
        })

    budgets = bench_cfg.get("budgets", global_cfg["budgets"])
    max_budget = max(budgets)
    draws = bench_cfg.get("draws_per_seed", global_cfg["draws_per_seed"])
    selection_seconds = 0.0

    for draw in range(draws):
        draw_seed = 1_000_000 * (dataset_index + 1) + seed * 10_000 + draw
        ids, clean, noisy = calibration_draw(full, cal_ids, max_budget, draw_seed, global_cfg["noise_sigma"], device)
        t_sel = time.perf_counter()
        for width, candidates in bank.items():
            raw_scores = cached_candidate_scores(reference, candidates, clean, noisy)
            for budget in budgets:
                rules, diagnostics = policy_scores_and_diagnostics(raw_scores, budget)
                for policy, per_candidate in rules.items():
                    selected = min(per_candidate, key=lambda cid: (per_candidate[cid], cid))
                    used_ids, view_kind, input_hash, info_out = calibration_manifest(policy, budget, len(candidates), ids, draw_seed, clean, noisy, global_cfg["noise_sigma"])
                    records.append({
                        "dataset": dataset_name, "seed": int(seed), "draw": int(draw), "draw_seed": int(draw_seed),
                        "width": int(width), "budget": int(budget), "policy": policy, "winner": selected,
                        "score": float(per_candidate[selected]), "source_image_ids": used_ids,
                        "calibration_view_kind": view_kind, "calibration_input_sha256": input_hash,
                        "split_sha256": split_hash, "config_sha256": config_hash,
                        "information_outputs": info_out, "diagnostics": diagnostics,
                    })
                random_idx = int(np.random.default_rng(seed * 100 + width).integers(len(candidates)))
                for policy, winner_id in (("magnitude", f"w{width}_incoming_l1"), ("random", candidates[random_idx]["id"])):
                    used_ids, view_kind, input_hash, info_out = calibration_manifest(policy, budget, len(candidates), ids, draw_seed, clean, noisy, global_cfg["noise_sigma"])
                    records.append({
                        "dataset": dataset_name, "seed": int(seed), "draw": int(draw), "draw_seed": int(draw_seed),
                        "width": int(width), "budget": int(budget), "policy": policy, "winner": winner_id,
                        "score": None, "source_image_ids": used_ids,
                        "calibration_view_kind": view_kind, "calibration_input_sha256": input_hash,
                        "split_sha256": split_hash, "config_sha256": config_hash,
                        "information_outputs": info_out, "diagnostics": diagnostics,
                    })
        selection_seconds += time.perf_counter() - t_sel

    records.append({"record_type": "run_timing", "dataset": dataset_name, "seed": int(seed), "training_seconds": training_seconds, "selection_seconds_total": float(selection_seconds), "final_dev_accuracy": history[-1]["development_accuracy"], "checkpoint": str(checkpoint)})
    return {"seed": int(seed), "training_seconds": training_seconds, "selection_seconds": float(selection_seconds), "equivalence_error": equivalence_error, "records": records}


def _rebuild_directory_summaries(run_dir: Path, global_cfg: dict) -> None:
    eval_files = sorted(run_dir.glob("*_evaluation_results.json"))
    if not eval_files:
        return
    summary_rows, seed_rows, contrasts = [], [], {}
    thresh = global_cfg["primary_contrast"]["practical_effect_threshold"]

    for ef in eval_files:
        ds_name = ef.name.replace("_evaluation_results.json", "")
        rows = json.loads(ef.read_text(encoding="utf-8"))
        if not rows:
            continue
        seeds_all = sorted({r["seed"] for r in rows})
        distortions = [m for m in rows[0]["selected_metrics"].keys() if m not in ("clean", "mean_corruption_accuracy")]
        ordered_metrics = ("clean", *distortions, "mean_corruption_accuracy")
        distinct_winners = {(r["seed"], r["width"], r["budget"], r["draw"]): r["winner"] for r in rows if r["policy"] == "distinct_clean"}

        grouped_s: dict[tuple, list[dict]] = {}
        grouped: dict[tuple, list[dict]] = {}
        for r in rows:
            grouped_s.setdefault((r["dataset"], r["seed"], r["width"], r["budget"], r["policy"]), []).append(r)
            grouped.setdefault((r["dataset"], r["width"], r["budget"], r["policy"]), []).append(r)

        for (ds, s, w, b, pol), items in sorted(grouped_s.items()):
            seed_rows.append({
                "dataset": ds, "seed": int(s), "width": int(w), "budget": int(b), "policy": pol,
                "mean_corruption_accuracy": float(np.mean([x["selected_metrics"]["mean_corruption_accuracy"] for x in items])),
                "clean_accuracy": float(np.mean([x["selected_metrics"]["clean"] for x in items])),
                "regret": float(np.mean([x["regret"] for x in items])),
                "disagreement_with_distinct_clean": float(np.mean([x["winner"] != distinct_winners[(x["seed"], x["width"], x["budget"], x["draw"])] for x in items])),
            })

        for (ds, width, budget, policy), items in sorted(grouped.items()):
            by_seed_m = {m: [float(np.mean([r["selected_metrics"][m] for r in items if r["seed"] == s])) for s in seeds_all] for m in ordered_metrics}
            by_seed_reg = [float(np.mean([r["regret"] for r in items if r["seed"] == s])) for s in seeds_all]
            row_out = {
                "dataset": ds, "width": int(width), "budget": int(budget), "policy": policy, "n_seeds": len(seeds_all),
                "parameter_count": int(items[0]["selected_parameter_count"]), "macs": int(items[0]["selected_macs"]),
                "conceptual_outputs_total": int(items[0]["information_outputs"]["total"]),
                "mean_regret": float(np.mean(by_seed_reg)),
                "seed_sd_regret": float(np.std(by_seed_reg, ddof=1)) if len(by_seed_reg) > 1 else 0.0,
                "mean_candidate_bank_accuracy_sd": float(np.mean([r["candidate_bank_accuracy_sd"] for r in items])),
                "selection_disagreement_rate": float(np.mean([r["winner"] != distinct_winners[(r["seed"], r["width"], r["budget"], r["draw"])] for r in items])),
                "mean_paired_kl_corr_rho": float(np.mean([r["diagnostics"]["mean_paired_kl_corr_rho"] for r in items])),
                "mean_clean": float(np.mean(by_seed_m["clean"])),
                "seed_sd_clean": float(np.std(by_seed_m["clean"], ddof=1)) if len(seeds_all) > 1 else 0.0,
                "mean_mean_corruption_accuracy": float(np.mean(by_seed_m["mean_corruption_accuracy"])),
                "seed_sd_mean_corruption_accuracy": float(np.std(by_seed_m["mean_corruption_accuracy"], ddof=1)) if len(seeds_all) > 1 else 0.0,
            }
            for idx_d, d_name in enumerate(distortions, start=1):
                row_out[f"distortion_{idx_d}_name"] = d_name
                row_out[f"mean_distortion_{idx_d}"] = float(np.mean(by_seed_m[d_name]))
                row_out[f"seed_sd_distortion_{idx_d}"] = float(np.std(by_seed_m[d_name], ddof=1)) if len(seeds_all) > 1 else 0.0
            summary_rows.append(row_out)

        for width in sorted({r["width"] for r in rows}):
            sub_ref = [r for r in rows if r["width"] == width and r["budget"] == 64 and r["policy"] == "distinct_clean"] or [r for r in rows if r["width"] == width and r["policy"] == "distinct_clean"]
            for special in ("reference", "oracle"):
                key_m = "reference_metrics" if special == "reference" else "oracle_metrics"
                by_seed_m = {m: [float(np.mean([r[key_m][m] for r in sub_ref if r["seed"] == s])) for s in seeds_all] for m in ordered_metrics}
                row_out = {
                    "dataset": ds_name, "width": int(width), "budget": 64, "policy": special, "n_seeds": len(seeds_all),
                    "parameter_count": int(sub_ref[0]["reference_parameter_count"] if special == "reference" else sub_ref[0]["selected_parameter_count"]),
                    "macs": int(sub_ref[0]["reference_macs"] if special == "reference" else sub_ref[0]["selected_macs"]),
                    "conceptual_outputs_total": 0, "mean_regret": 0.0 if special == "oracle" else np.nan,
                    "seed_sd_regret": 0.0 if special == "oracle" else np.nan,
                    "mean_candidate_bank_accuracy_sd": float(np.mean([r["candidate_bank_accuracy_sd"] for r in sub_ref])),
                    "selection_disagreement_rate": np.nan, "mean_paired_kl_corr_rho": np.nan,
                    "mean_clean": float(np.mean(by_seed_m["clean"])),
                    "seed_sd_clean": float(np.std(by_seed_m["clean"], ddof=1)) if len(seeds_all) > 1 else 0.0,
                    "mean_mean_corruption_accuracy": float(np.mean(by_seed_m["mean_corruption_accuracy"])),
                    "seed_sd_mean_corruption_accuracy": float(np.std(by_seed_m["mean_corruption_accuracy"], ddof=1)) if len(seeds_all) > 1 else 0.0,
                }
                for idx_d, d_name in enumerate(distortions, start=1):
                    row_out[f"distortion_{idx_d}_name"] = d_name
                    row_out[f"mean_distortion_{idx_d}"] = float(np.mean(by_seed_m[d_name]))
                    row_out[f"seed_sd_distortion_{idx_d}"] = float(np.std(by_seed_m[d_name], ddof=1)) if len(seeds_all) > 1 else 0.0
                summary_rows.append(row_out)

        w_primary = min({r["width"] for r in rows})
        b_primary = 64 if 64 in {r["budget"] for r in rows} else min({r["budget"] for r in rows})
        if len(seeds_all) > 1:
            contrasts[ds_name] = {
                "primary_matched_max_minus_distinct_clean": compute_policy_contrast(rows, seeds_all, w_primary, b_primary, "matched_max", "distinct_clean", practical_threshold=thresh),
                "matched_max_minus_shuffled_max": compute_policy_contrast(rows, seeds_all, w_primary, b_primary, "matched_max", "shuffled_max", practical_threshold=thresh),
                "matched_max_minus_paired_mean": compute_policy_contrast(rows, seeds_all, w_primary, b_primary, "matched_max", "paired_mean", practical_threshold=thresh),
                "mixed_distinct_minus_paired_mean": compute_policy_contrast(rows, seeds_all, w_primary, b_primary, "mixed_distinct", "paired_mean", practical_threshold=thresh),
                "distinct_clean_minus_magnitude": compute_policy_contrast(rows, seeds_all, w_primary, b_primary, "distinct_clean", "magnitude", practical_threshold=thresh),
            }

    pd.DataFrame(summary_rows).to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(run_dir / "seed_level_summary.csv", index=False)
    atomic_json(run_dir / "primary_contrasts.json", contrasts)


def run_benchmark_suite(
    dataset_names: list[str],
    global_cfg: dict,
    bench_cfgs: dict[str, dict],
    data_dir: Path,
    run_dir: Path,
    phase: str,
    workers: int,
    reuse_checkpoints: bool,
    eval_on_dev: bool = False,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir.mkdir(parents=True, exist_ok=True)
    run_meta_path = run_dir / "run_metadata.json"
    config_hash = sha256_bytes(json.dumps(global_cfg, sort_keys=True).encode("utf-8"))
    run_metadata = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {
        "run_id": run_dir.name, "config": global_cfg, "config_sha256": config_hash,
        "environment": environment_metadata(device), "datasets": {}, "manifests": {}, "timing": {},
    }
    run_metadata["code_sha256"] = file_sha256(Path(__file__).resolve())
    index_order = ["fashion", "mnist", "cifar10", "digits"]

    if phase in ("select", "all"):
        p1_start = time.perf_counter()
        for ds_name in dataset_names:
            bcfg = bench_cfgs[ds_name]
            third_size = bcfg.get("development_size", bcfg.get("evaluation_size"))
            _, full, train_ids, cal_ids, third_ids = load_training_partition(ds_name, data_dir, (bcfg["train_size"], bcfg["calibration_size"], third_size), global_cfg["split_seed"])
            used = set(train_ids) | set(cal_ids) | set(third_ids)
            unused_ids = [i for i in range(len(full)) if i not in used]
            third_key = "evaluation" if ds_name == "digits" else "development"
            split_record = {"train": train_ids, "calibration": cal_ids, third_key: third_ids, "unused": unused_ids, "split_seed": global_cfg["split_seed"]}
            split_path = run_dir / f"{ds_name}_splits.json"
            atomic_json(split_path, split_record)
            split_hash = sha256_bytes(json.dumps(split_record, separators=(",", ":"), sort_keys=True).encode("utf-8"))

            run_metadata["datasets"][ds_name] = {
                **dataset_source_metadata(ds_name, full, data_dir),
                "split_file": split_path.name,
                "split_sha256": split_hash,
                "split_sizes": {"train": len(train_ids), "calibration": len(cal_ids), third_key: len(third_ids), "unused": len(unused_ids)},
            }
            atomic_json(run_meta_path, run_metadata)

            ds_idx = index_order.index(ds_name)
            tasks = [(ds_name, ds_idx, seed, bcfg, global_cfg, str(data_dir), str(run_dir), split_hash, config_hash, reuse_checkpoints, 2 if workers > 1 else 4) for seed in bcfg["seeds"]]
            print(f"[Blind Selection] {ds_name}: {len(tasks)} seeds (workers={workers})...")
            t_ds = time.perf_counter()
            outs = list(ProcessPoolExecutor(max_workers=min(workers, len(tasks))).map(_seed_selection_worker, tasks)) if (workers > 1 and len(tasks) > 1) else [_seed_selection_worker(t) for t in tasks]
            outs.sort(key=lambda x: x["seed"])
            records = []
            for o in outs:
                records.extend(o["records"])
                print(f"  {ds_name} seed {o['seed']}: train={o['training_seconds']:.1f}s | sel={o['selection_seconds']:.2f}s | max_logit_err={o['equivalence_error']:.1e}")

            manifest_path = run_dir / f"{ds_name}_selection_manifest.json"
            atomic_json(manifest_path, records)
            m_hash = file_sha256(manifest_path)
            run_metadata["manifests"][ds_name] = {"path": manifest_path.name, "sha256": m_hash}
            run_metadata["timing"][f"{ds_name}_selection_wall_seconds"] = round(time.perf_counter() - t_ds, 2)
            atomic_json(run_meta_path, run_metadata)
            print(f"  Frozen manifest {manifest_path.name} -> SHA-256: {m_hash[:16]}...")

        run_metadata["timing"]["selection_total_wall_seconds"] = round(time.perf_counter() - p1_start, 2)
        atomic_json(run_meta_path, run_metadata)

    if phase in ("evaluate", "all"):
        p2_start = time.perf_counter()
        for ds_name in dataset_names:
            bcfg = bench_cfgs[ds_name]
            distortions = bcfg["distortions"]
            minfo = run_metadata["manifests"][ds_name]
            mpath = run_dir / Path(minfo["path"]).name
            if file_sha256(mpath) != minfo["sha256"]:
                raise RuntimeError(f"Selection manifest SHA-256 changed for {ds_name}; refusing evaluation!")

            spec = DATASET_SPECS[ds_name]
            input_shape = (spec["in_channels"], spec["image_size"], spec["image_size"])
            third_size = bcfg.get("development_size", bcfg.get("evaluation_size"))
            _, full, train_ids, _, third_ids = load_training_partition(ds_name, data_dir, (bcfg["train_size"], bcfg["calibration_size"], third_size), global_cfg["split_seed"])
            test_set = Subset(full, third_ids) if (ds_name == "digits" or eval_on_dev) else load_test_partition(ds_name, data_dir)
            check_set = Subset(full, train_ids) if ds_name == "digits" else Subset(full, third_ids)

            test_files = dataset_source_metadata(ds_name, test_set, data_dir)["raw_file_sha256"]
            if ds_name == "cifar10" and not eval_on_dev:
                test_files.update({name: file_sha256(cifar10c_file(data_dir, f"{name}.npy")) for name in (*distortions, "labels")})
            run_metadata["datasets"][ds_name]["test_partition"] = {
                "size": len(test_set),
                "ordered_source_ids": "0 through n-1; transforms preserve this order",
                "ids_sha256": indices_hash(list(range(len(test_set)))),
                "distortions": distortions,
                "raw_file_sha256": test_files,
            }

            t_ev = time.perf_counter()
            test_views, test_labels = prepare_test_views(
                test_set,
                distortions,
                device,
                data_dir,
                bcfg.get("cifar10_c_severity", 3),
                use_official_cifar10c=(not eval_on_dev),
            )
            candidate_metrics, predictions_per_seed, banks_per_seed, ref_costs = {}, {}, {}, {}

            for seed in bcfg["seeds"]:
                ckpt = torch.load(run_dir / f"{ds_name}_reference_seed_{seed}.pt", map_location=device, weights_only=False)
                reference = build_reference_model(ds_name).to(device)
                reference.load_state_dict(ckpt["state_dict"])
                ref_costs[seed] = count_parameters_and_macs(reference, input_shape)
                bank = make_candidate_bank(reference, bcfg["widths"], global_cfg["candidates_per_width"], seed, global_cfg["product_jitter_scale"])
                build_and_check_bank(reference, bank, check_set, input_shape, device)
                banks_per_seed[seed] = bank
                metrics_by_id, widths_by_id, preds_by_kind = evaluate_reference_and_bank(reference, bank, test_views, test_labels, distortions, device)
                predictions_per_seed[seed] = preds_by_kind
                for w in bank:
                    candidate_metrics[(seed, w, "reference")] = metrics_by_id["reference"]
                for cid, w in widths_by_id.items():
                    candidate_metrics[(seed, w, cid)] = metrics_by_id[cid]

            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            results = []
            for entry in manifest:
                if entry.get("record_type") is not None:
                    continue
                seed, width, cid = entry["seed"], entry["width"], entry["winner"]
                bank_w = banks_per_seed[seed][width]
                oracle_id = max((c["id"] for c in bank_w), key=lambda x: candidate_metrics[(seed, width, x)]["mean_corruption_accuracy"])
                chosen, oracle = candidate_metrics[(seed, width, cid)], candidate_metrics[(seed, width, oracle_id)]
                chosen_obj = next(c for c in bank_w if c["id"] == cid)
                bank_accs = [candidate_metrics[(seed, width, c["id"])]["mean_corruption_accuracy"] for c in bank_w]
                results.append({
                    **entry,
                    "selected_metrics": chosen,
                    "selected_parameter_count": chosen_obj["parameters"],
                    "selected_macs": chosen_obj["macs"],
                    "reference_metrics": candidate_metrics[(seed, width, "reference")],
                    "reference_parameter_count": ref_costs[seed]["parameters"],
                    "reference_macs": ref_costs[seed]["macs"],
                    "candidate_bank_accuracy_min": float(np.min(bank_accs)),
                    "candidate_bank_accuracy_max": float(np.max(bank_accs)),
                    "candidate_bank_accuracy_sd": float(np.std(bank_accs, ddof=1)),
                    "oracle_candidate": oracle_id,
                    "oracle_metrics": oracle,
                    "regret": float(oracle["mean_corruption_accuracy"] - chosen["mean_corruption_accuracy"]),
                })

            audits = []
            for seed in bcfg["seeds"]:
                for width in bcfg["widths"]:
                    audits.extend(audit_bidirectional_failures(ds_name, seed, width, [r for r in results if r["seed"] == seed and r["width"] == width], predictions_per_seed[seed], test_labels, distortions))
            atomic_json(run_dir / f"{ds_name}_failure_audit.json", audits)
            atomic_json(run_dir / f"{ds_name}_evaluation_results.json", results)
            ev_sec = round(time.perf_counter() - t_ev, 3)
            print(f"[Held-Out Evaluation] {ds_name}: {len(results)} rows evaluated in {ev_sec:.2f}s")

        run_metadata["timing"]["evaluation_total_wall_seconds"] = round(time.perf_counter() - p2_start, 2)
        atomic_json(run_meta_path, run_metadata)
        _rebuild_directory_summaries(run_dir, global_cfg)


def _tune_dataset_worker(args_tuple) -> dict:
    torch.set_num_threads(2)
    dataset_name, global_cfg, data_dir_str = args_tuple
    tcfg = global_cfg["tuning"]
    bcfg = global_cfg["benchmarks"][dataset_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASET_SPECS[dataset_name]
    input_shape = (spec["in_channels"], spec["image_size"], spec["image_size"])

    _, full, train_ids, cal_ids, dev_ids = load_training_partition(dataset_name, Path(data_dir_str), (bcfg["train_size"], bcfg["calibration_size"], bcfg["development_size"]), global_cfg["split_seed"])
    sub_train_set, dev_set = Subset(full, train_ids[::3]), Subset(full, dev_ids)

    t0 = time.perf_counter()
    opt_trials, best_opt, best_models = [], None, None
    for lr in tcfg["lr_search_space"]:
        for wd in tcfg["weight_decay_search_space"]:
            seed_runs, trial_models = [], []
            for tuning_seed in tcfg["tuning_seeds"]:
                model, history, secs = train_reference(dataset_name, sub_train_set, dev_set, tuning_seed, 5, tcfg["batch_size"], lr, wd, device)
                seed_runs.append({"seed": int(tuning_seed), "dev_clean_accuracy": float(history[-1]["development_accuracy"]), "seconds": float(secs)})
                trial_models.append(model)
            row = {
                "learning_rate": lr,
                "weight_decay": wd,
                "dev_clean_accuracy_mean": round(float(np.mean([r["dev_clean_accuracy"] for r in seed_runs])), 5),
                "dev_clean_accuracy_sd": round(float(np.std([r["dev_clean_accuracy"] for r in seed_runs], ddof=1)), 5),
                "seed_runs": seed_runs,
            }
            opt_trials.append(row)
            if best_opt is None or row["dev_clean_accuracy_mean"] > best_opt["dev_clean_accuracy_mean"]:
                best_opt = row
                best_models = trial_models

    val_indices = list(range(0, len(dev_set), 2))
    val_imgs = torch.stack([dev_set[i][0] for i in val_indices]).to(device)
    val_labels = torch.tensor([int(dev_set[i][1]) for i in val_indices], device=device)
    val_shifts = validation_synthetic_corruptions(val_imgs, seed=777)

    width_50 = 32 if dataset_name == "cifar10" else 16
    seeded_candidates = []
    for tuning_seed, model in zip(tcfg["tuning_seeds"], best_models):
        bank = make_candidate_bank(model, [width_50], 12, seed=tuning_seed)
        build_and_check_bank(model, bank, dev_set, input_shape, device)
        candidates = bank[width_50]
        cand_val_acc: dict[str, list[float]] = {}
        with torch.no_grad():
            for v_img in val_shifts.values():
                feats = model.features(v_img)
                for c in candidates:
                    fids = feature_indices(c["channels"], device)
                    head = c["model"].classifier
                    preds = F.linear(feats.index_select(1, fids), head.weight, head.bias).argmax(1)
                    cand_val_acc.setdefault(c["id"], []).append(float((preds == val_labels).to(torch.float32).mean().item()))
        seeded_candidates.append((tuning_seed, model, candidates, {cid: float(np.mean(vals)) for cid, vals in cand_val_acc.items()}))

    sigma_trials = []
    for sigma in tcfg["gaussian_sigma_search_space"]:
        accs = []
        for tuning_seed, model, candidates, cand_mean_val in seeded_candidates:
            for d in range(8):
                _, clean, noisy = calibration_draw(full, cal_ids, 64, seed=5000 + d, noise_sigma=sigma, device=device)
                pols, _ = policy_scores_and_diagnostics(cached_candidate_scores(model, candidates, clean, noisy), budget=64)
                winner = min(pols["matched_max"], key=lambda cid: (pols["matched_max"][cid], cid))
                accs.append(cand_mean_val[winner])
        sigma_trials.append({"noise_sigma": sigma, "val_synthetic_shift_acc_mean": round(float(np.mean(accs)), 5), "n_seed_draws": len(accs)})

    return {
        "dataset": dataset_name,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_optimizer": best_opt,
        "optimizer_trials": opt_trials,
        "best_noise_sigma": max(sigma_trials, key=lambda r: r["val_synthetic_shift_acc_mean"]),
        "sigma_trials": sigma_trials,
    }


def run_tuning(global_cfg: dict, data_dir: Path, out_path: Path, workers: int) -> None:
    tcfg = global_cfg["tuning"]
    for ds_name in tcfg["datasets"]:
        b = global_cfg["benchmarks"][ds_name]
        load_training_partition(ds_name, data_dir, (b["train_size"], b["calibration_size"], b["development_size"]), global_cfg["split_seed"])
    t_start = time.perf_counter()
    tasks = [(ds_name, global_cfg, str(data_dir)) for ds_name in tcfg["datasets"]]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        per_ds = list(pool.map(_tune_dataset_worker, tasks))
    report = {
        "protocol": tcfg["note"],
        "total_tuning_seconds": round(time.perf_counter() - t_start, 2),
        "search_spaces": {
            "learning_rate": tcfg["lr_search_space"],
            "weight_decay": tcfg["weight_decay_search_space"],
            "noise_sigma": tcfg["gaussian_sigma_search_space"],
        },
        "results_by_dataset": {r["dataset"]: r for r in per_ds},
    }
    atomic_json(out_path, report)
    print(f"Saved validation tuning report to {out_path} ({report['total_tuning_seconds']}s)")


def export_exhibit(name: str, results_dir: Path, output_dir: Path) -> None:
    """Export a paper exhibit from saved results without retraining models."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(results_dir / "summary.csv")
    settings = [("fashion", 16, "Fashion-MNIST"), ("mnist", 16, "MNIST"), ("cifar10", 32, "CIFAR-10-C")]
    policies = ["distinct_clean", "matched_max"]
    primary = summary[(summary.budget == 64) & summary.policy.isin(policies)]
    if name == "table":
        rows = pd.concat([summary[(summary.dataset == d) & (summary.width == w) & (summary.budget == 64)] for d, w, _ in settings])
        rows.to_csv(output_dir / "primary_rows.csv", index=False)
        (output_dir / "primary_contrasts.json").write_bytes((results_dir / "primary_contrasts.json").read_bytes())
        return
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    if name == "architecture":
        fig, ax = plt.subplots(figsize=(8, 2.5))
        ax.axis("off")
        for y, label, layers in [(0.7, "Fashion-MNIST / MNIST", "1 channel → Conv 12 → Pool → Conv 32 → Adaptive pool 4×4 → Linear 10"),
                                 (0.25, "CIFAR-10", "3 channels → Conv 24 → Pool → Conv 48 → Pool → Conv 64 → Adaptive pool 4×4 → Linear 10")]:
            ax.text(0.02, y, label, weight="bold", transform=ax.transAxes)
            ax.text(0.02, y - 0.14, layers, transform=ax.transAxes, fontsize=8)
    elif name == "primary":
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        x = np.arange(3)
        for j, policy in enumerate(policies):
            rows = [primary[(primary.dataset == d) & (primary.width == w) & (primary.policy == policy)].iloc[0] for d, w, _ in settings]
            ax.bar(x + (j - .5) * .36, [100 * r.mean_mean_corruption_accuracy for r in rows], .36,
                   yerr=[100 * r.seed_sd_mean_corruption_accuracy for r in rows], capsize=3,
                   label=policy.replace("_", " "))
        ax.set_xticks(x, [s[2] for s in settings])
        ax.set_ylabel("Mean corruption accuracy (%)")
        ax.legend()
    elif name == "coverage":
        fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
        rho = [primary[(primary.dataset == d) & (primary.width == w) & (primary.policy == "distinct_clean")].iloc[0].mean_paired_kl_corr_rho for d, w, _ in settings]
        ax.barh([s[2] for s in settings], 100 / (1 + np.maximum(rho, 0)))
        ax.axvline(100, linestyle="--", color="gray")
        ax.set_xlabel("Estimated effective coverage (% of budget)")
    elif name == "budget":
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
        for ax, (d, w, title) in zip(axes, [settings[0], settings[2]]):
            for policy in [*policies, "shuffled_max", "mixed_distinct", "magnitude"]:
                rows = summary[(summary.dataset == d) & (summary.width == w) & (summary.policy == policy)].sort_values("budget")
                ax.errorbar(rows.budget, 100 * rows.mean_regret, yerr=100 * rows.seed_sd_regret, label=policy.replace("_", " "))
            ax.set(title=title, xlabel="Views per candidate", ylabel="Regret (percentage points)")
        axes[-1].legend(fontsize=7)
    elif name == "profiles":
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
        for ax, (d, w, title) in zip(axes, settings):
            for j, policy in enumerate(policies):
                row = primary[(primary.dataset == d) & (primary.width == w) & (primary.policy == policy)].iloc[0]
                ax.bar(np.arange(4) + (j - .5) * .36, [100 * row[f"mean_distortion_{i}"] for i in range(1, 5)], .36, label=policy.replace("_", " "))
            ax.set_xticks(range(4), [row[f"distortion_{i}_name"].replace("_", "\n") for i in range(1, 5)], fontsize=7)
            ax.set(title=title, ylabel="Accuracy (%)")
        axes[-1].legend(fontsize=7)
    else:
        raise ValueError(f"Unknown exhibit: {name}")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="AIE 332 64-Prediction Pruning study runner.")
    parser.add_argument("target", choices=["digits", "fashion", "mnist", "cifar10", "all", "tune", "exhibit"])
    parser.add_argument("--exhibit", choices=["table", "architecture", "primary", "coverage", "budget", "profiles"])
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "main_run")
    parser.add_argument("--smoke", action="store_true", help="1 seed, 1 epoch, 2 draws pipeline check.")
    parser.add_argument("--final", action="store_true", help="Run frozen final benchmark evaluation.")
    parser.add_argument("--phase", choices=["select", "evaluate", "all"], default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()

    if args.target == "exhibit":
        if args.exhibit is None:
            parser.error("exhibit requires --exhibit")
        export_exhibit(args.exhibit, args.results_dir, args.output_dir or ROOT / "results" / "exhibits")
        return

    global_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.data_dir.mkdir(parents=True, exist_ok=True)

    if args.target == "tune":
        run_tuning(global_cfg, args.data_dir, ROOT / "results" / "tuning_results.json", min(args.workers, 3))
        return

    eval_on_dev = False
    if args.target == "digits":
        out_dir = args.output_dir or (ROOT / "results" / "digits_pilot")
        b_cfgs = {"digits": dict(global_cfg["digits_pilot"])}
        targets = ["digits"]
    else:
        targets = ["fashion", "mnist", "cifar10"] if args.target == "all" else [args.target]
        b_cfgs = {k: dict(global_cfg["benchmarks"][k]) for k in targets}
        if args.smoke:
            out_dir = args.output_dir or (ROOT / "results" / "smoke")
            for k in targets:
                b_cfgs[k]["seeds"] = [b_cfgs[k]["seeds"][0]]
                b_cfgs[k]["epochs"] = 1
                b_cfgs[k]["draws_per_seed"] = 2
        elif args.final:
            out_dir = args.output_dir or (ROOT / "results" / "main_run")
        else:
            out_dir = args.output_dir or (ROOT / "results" / "dev_run")
            eval_on_dev = True

    for ds_name in targets:
        bcfg = b_cfgs[ds_name]
        third_size = bcfg.get("development_size", bcfg.get("evaluation_size"))
        load_training_partition(ds_name, args.data_dir, (bcfg["train_size"], bcfg["calibration_size"], third_size), global_cfg["split_seed"])

    run_benchmark_suite(
        dataset_names=targets,
        global_cfg=global_cfg,
        bench_cfgs=b_cfgs,
        data_dir=args.data_dir,
        run_dir=out_dir,
        phase=args.phase,
        workers=1 if args.smoke else args.workers,
        reuse_checkpoints=(not args.no_reuse) and (not args.smoke),
        eval_on_dev=eval_on_dev,
    )


if __name__ == "__main__":
    main()
