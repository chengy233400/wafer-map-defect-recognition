import os
import sys
import time
import json
import math
import copy
import random
import pickle
import shutil
import hashlib
import argparse
import warnings
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
from collections import Counter

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchvision.models as models
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

warnings.filterwarnings("ignore")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


DEFECT_8_CLASSES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]

DEFECT_9_CLASSES = DEFECT_8_CLASSES + ["none"]

MIXEDWM38_CLASS_NAMES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
]


MODE_CONFIGS = {
    "A": {"name": "A. ResNet/ResNeXt baseline", "use_cgm": False, "use_ca": False},
    "B": {"name": "B. + CA-CGM Tokenizer", "use_cgm": True, "use_ca": True},

    "B0": {"name": "B0. decomposition: neither (== mode A)",
           "use_cgm": False, "use_tok_ca": False, "use_bb_ca": False},
    "B1": {"name": "B1. decomposition: tokenizer only (no backbone CA)",
           "use_cgm": True, "use_tok_ca": True, "use_bb_ca": False},
    "B2": {"name": "B2. decomposition: backbone CA only (ca_l3+ca_l4, no tokenizer)",
           "use_cgm": False, "use_tok_ca": False, "use_bb_ca": True},
    "B3": {"name": "B3. decomposition: both (== mode B)",
           "use_cgm": True, "use_tok_ca": True, "use_bb_ca": True},

    "B4": {"name": "B4. tokenizer split: CGM only (morph branch, no tokenizer CA)",
           "use_cgm": True, "use_tok_ca": False, "use_bb_ca": True, "use_tok_morph": True},
    "B5": {"name": "B5. tokenizer split: tokenizer CA only (no CGM morph branch)",
           "use_cgm": True, "use_tok_ca": True, "use_bb_ca": True, "use_tok_morph": False},
}


@dataclass
class Config:
    data_path: str
    output_dir: str = "outputs_cl_ca_cgpdnet_clean_wm811k"
    dataset: str = "wm811k"

    task: str = "8class"
    img_size: int = 224
    seed: int = 42
    test_size: float = 0.2
    max_per_class: int = 10000
    none_cap: int = 0
    clean_benchmark: bool = True

    run_cleaning: bool = True
    cl_folds: int = 5
    cl_epochs: int = 8
    cl_lr: float = 2e-4
    cl_weight_decay: float = 1e-4
    cl_model: str = "resnet18"
    cl_batch_size: int = 16
    cl_num_workers: int = 0
    cl_min_pred_prob: float = 0.45
    cl_min_margin: float = 0.10
    cl_max_remove_ratio: float = 0.08
    cl_save_preview: bool = True
    shared_clean: bool = True
    clean_cache_dir: str = ""
    cleaning_scope: str = "train_only"

    mode: str = "F"
    backbone: str = "resnext50"
    epochs: int = 40
    batch_size: int = 16
    val_batch_multiplier: int = 2
    num_workers: int = 0
    use_pretrained: bool = True
    backbone_lr: float = 2e-5
    head_lr: float = 2e-4
    weight_decay: float = 5e-4
    dropout: float = 0.50
    warmup_epochs: int = 3
    label_smoothing: float = 0.05

    use_weighted_sampler: bool = True
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    amp: bool = False
    early_stopping_patience: int = 0

    d4_aug: bool = True
    random_rotate_degree: float = 10.0
    noise_aug: bool = True
    noise_prob: float = 0.08
    noise_std: float = 0.015
    morph_aug: bool = True
    morph_prob: float = 0.06

    use_tta8: bool = True

    make_figures: bool = True
    gradcam_max_per_class: int = 2
    gradcam_num_errors: int = 8
    gradcam_max_images: int = 24
    tsne_max_samples: int = 3000

    resume: bool = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ids_sha1(ids) -> str:
    arr = np.sort(np.asarray(ids, dtype=np.int64))
    return hashlib.sha1(arr.tobytes()).hexdigest()


class Logger:
    def __init__(self, output_dir: str, filename: str = "training_log.txt", mode: str = "w"):
        ensure_dir(output_dir)
        self.path = os.path.join(output_dir, filename)
        self.f = open(self.path, mode, encoding="utf-8")

    def log(self, msg: str) -> None:
        print(msg)
        self.f.write(str(msg) + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def normalize_label(x) -> str:
    if isinstance(x, np.ndarray):
        try:
            return str(x.flat[0])
        except Exception:
            return str(x)
    return str(x)


def canonical_label(s: str) -> str:
    s = str(s).strip()
    mapping = {
        "Local": "Loc",
        "Near_full": "Near-full",
        "Near full": "Near-full",
        "Edge Loc": "Edge-Loc",
        "Edge Ring": "Edge-Ring",
        "edge-loc": "Edge-Loc",
        "edge-ring": "Edge-Ring",
        "center": "Center",
        "donut": "Donut",
        "loc": "Loc",
        "random": "Random",
        "scratch": "Scratch",
        "none": "none",
        "normal": "none",
        "Normal": "none",
    }
    return mapping.get(s, s)


def load_wm811k_dataframe(cfg: Config, logger: Optional[Logger] = None) -> pd.DataFrame:
    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(f"Cannot find data_path: {cfg.data_path}")

    with open(cfg.data_path, "rb") as f:
        df = pickle.load(f)

    if not isinstance(df, pd.DataFrame):
        raise TypeError("WM811K.pkl should be a pandas DataFrame.")
    if "waferMap" not in df.columns or "failureType" not in df.columns:
        raise KeyError("DataFrame must contain waferMap and failureType columns.")

    df = df.copy()
    df["label_str"] = df["failureType"].apply(normalize_label).apply(canonical_label)
    df = df[(df["label_str"] != "nan") & (df["label_str"] != "0")]

    if cfg.task == "8class":
        target_classes = DEFECT_8_CLASSES
    elif cfg.task == "9class":
        target_classes = DEFECT_9_CLASSES
    else:
        raise ValueError("task must be '8class' or '9class'")

    df = df[df["label_str"].isin(target_classes)].reset_index(drop=True)

    if cfg.task == "9class" and cfg.none_cap >= 0 and "none" in target_classes:
        df_none = df[df["label_str"] == "none"]
        df_def = df[df["label_str"] != "none"]
        if cfg.none_cap == 0:
            df_none = df_none.iloc[0:0]
        elif len(df_none) > cfg.none_cap:
            df_none = df_none.sample(n=cfg.none_cap, random_state=cfg.seed)
        df = pd.concat([df_def, df_none], ignore_index=True)

    sampled_parts = []
    for cls in target_classes:
        sub = df[df["label_str"] == cls]
        if len(sub) == 0:
            continue
        if cfg.max_per_class > 0 and len(sub) > cfg.max_per_class:
            sub = sub.sample(n=cfg.max_per_class, random_state=cfg.seed)
        sampled_parts.append(sub)
    df = pd.concat(sampled_parts, ignore_index=True).reset_index(drop=True)

    class_to_idx = {c: i for i, c in enumerate(target_classes)}
    df["label"] = df["label_str"].map(class_to_idx).astype(int)
    df["sample_id"] = np.arange(len(df))

    if logger is not None:
        logger.log(f"Loaded dataset: {len(df)} samples | task={cfg.task} | source=WM811K")
        logger.log("Class distribution after filtering/capping:")
        for cls in target_classes:
            logger.log(f"  {cls:10s}: {int((df['label_str'] == cls).sum())}")
    return df


def load_mixedwm38_dataframe(cfg: Config, logger: Optional[Logger] = None) -> pd.DataFrame:
    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(f"Cannot find data_path: {cfg.data_path}")

    data = np.load(cfg.data_path, allow_pickle=True)

    wafer_maps = np.array(data["arr_0"])
    labels_onehot = np.array(data["arr_1"])

    if logger is not None:
        logger.log(f"Raw MixedWM38: {len(wafer_maps)} total samples (all 38 types)")
        logger.log(f"  Wafer maps shape: {wafer_maps.shape}, Labels shape: {labels_onehot.shape}")

    label_sums = labels_onehot.sum(axis=1)
    single_mask = label_sums == 1
    wafer_maps = wafer_maps[single_mask]
    labels_onehot = labels_onehot[single_mask]

    if logger is not None:
        logger.log(f"Single-defect samples (one-hot sum==1): {len(wafer_maps)}")

    class_indices = np.argmax(labels_onehot, axis=1)

    target_classes = DEFECT_8_CLASSES

    rows = []
    for i in range(len(wafer_maps)):
        cls_idx = int(class_indices[i])
        cls_name = MIXEDWM38_CLASS_NAMES[cls_idx]
        if cls_name in target_classes:
            rows.append({
                "waferMap": wafer_maps[i].copy(),
                "failureType": cls_name,
            })

    df = pd.DataFrame(rows)
    df["label_str"] = df["failureType"].apply(canonical_label)

    if logger is not None:
        logger.log(f"Samples matching 8-class target: {len(df)}")

    sampled_parts = []
    for cls in target_classes:
        sub = df[df["label_str"] == cls]
        if len(sub) == 0:
            continue
        if cfg.max_per_class > 0 and len(sub) > cfg.max_per_class:
            sub = sub.sample(n=cfg.max_per_class, random_state=cfg.seed)
        sampled_parts.append(sub)
    df = pd.concat(sampled_parts, ignore_index=True).reset_index(drop=True)

    class_to_idx = {c: i for i, c in enumerate(target_classes)}
    df["label"] = df["label_str"].map(class_to_idx).astype(int)
    df["sample_id"] = np.arange(len(df))

    if logger is not None:
        logger.log(f"Loaded dataset: {len(df)} samples | task={cfg.task} | source=MixedWM38")
        logger.log("Class distribution:")
        for cls in target_classes:
            logger.log(f"  {cls:10s}: {int((df['label_str'] == cls).sum())}")

    return df


def resize_wafer_map(wafer, img_size: int) -> np.ndarray:
    img = np.asarray(wafer)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    img = img.astype(np.uint8)
    return img


def compute_ring_density(fail: np.ndarray, ring_bins: int = 16) -> np.ndarray:
    h, w = fail.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_norm = rr / (np.sqrt(cx ** 2 + cy ** 2) + 1e-6)
    bins = np.clip((r_norm * ring_bins).astype(np.int32), 0, ring_bins - 1)
    density = np.zeros(ring_bins, dtype=np.float32)
    for b in range(ring_bins):
        m = bins == b
        if m.any():
            density[b] = fail[m].mean()
    return density[bins].astype(np.float32)


def build_cgm_channels(wafer: np.ndarray, img_size: int) -> np.ndarray:
    img = resize_wafer_map(wafer, img_size)
    null = (img == 0).astype(np.float32)
    pas = (img == 1).astype(np.float32)
    fail = (img == 2).astype(np.float32)

    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    y = (yy - cy) / (cy + 1e-6)
    x = (xx - cx) / (cx + 1e-6)
    r = np.sqrt(x ** 2 + y ** 2) / np.sqrt(2.0)
    theta = np.arctan2(y, x)
    cos_t = np.cos(theta).astype(np.float32)
    sin_t = np.sin(theta).astype(np.float32)
    ring_density = compute_ring_density(fail).astype(np.float32)

    arr = np.stack([null, pas, fail, r.astype(np.float32), cos_t, sin_t, ring_density], axis=0)
    return arr.astype(np.float32)


def apply_train_aug(x: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.d4_aug:
        k = random.randint(0, 3)
        if k > 0:
            x = torch.rot90(x, k, dims=[1, 2])
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
        if random.random() < 0.5:
            x = torch.flip(x, dims=[1])

    if cfg.random_rotate_degree and cfg.random_rotate_degree > 0:
        angle = random.uniform(-cfg.random_rotate_degree, cfg.random_rotate_degree)
        x = TF.rotate(x, angle=angle, interpolation=InterpolationMode.NEAREST, fill=0.0)

    if cfg.noise_aug and random.random() < cfg.noise_prob:
        n_ch = min(3, x.shape[0])
        noise = torch.randn_like(x[:n_ch]) * cfg.noise_std
        x[:n_ch] = torch.clamp(x[:n_ch] + noise, 0.0, 1.0)

    if cfg.morph_aug and x.shape[0] >= 3 and random.random() < cfg.morph_prob:
        fail = x[2:3].unsqueeze(0)
        if random.random() < 0.5:
            fail2 = F.max_pool2d(fail, kernel_size=3, stride=1, padding=1)
        else:
            fail2 = -F.max_pool2d(-fail, kernel_size=3, stride=1, padding=1)
        x[2:3] = torch.clamp(fail2.squeeze(0), 0.0, 1.0)
    return x


class WaferDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: Config, class_names: List[str], is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.class_names = class_names
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        x_np = build_cgm_channels(row["waferMap"], self.cfg.img_size)
        x = torch.from_numpy(x_np).float()
        if self.is_train:
            x = apply_train_aug(x, self.cfg)
        y = int(row["label"])
        sid = int(row["sample_id"])
        return x, y, sid


class MorphGradient(nn.Module):
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dil = F.max_pool2d(x, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        ero = -F.max_pool2d(-x, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        return torch.clamp(dil - ero, 0.0, 1.0)


class CoordAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 32):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = F.adaptive_avg_pool2d(x, (h, 1))
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return x * a_h * a_w


class CACGMTokenizer(nn.Module):
    def __init__(self, in_channels: int = 7, out_channels: int = 3, use_ca: bool = True,
                 use_morph: bool = True):
        super().__init__()
        self.use_morph = bool(use_morph)
        self.morph = MorphGradient(3) if self.use_morph else nn.Identity()
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels + (1 if self.use_morph else 0), 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.ca = CoordAttention(32, reduction=8) if use_ca else nn.Identity()
        self.out = nn.Sequential(
            nn.Conv2d(32, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Conv2d(3, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_morph:
            mg = self.morph(x[:, 2:3])
            z = torch.cat([x, mg], dim=1)
        else:
            z = x
        z = self.fusion(z)
        z = self.ca(z)
        z = self.out(z)
        return z + self.skip(x[:, :3])


class SimpleInputAdapter(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :3]


class StandardHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.net(feat)
        return {"logits": logits, "cls_logits": logits, "proto_logits": None, "attr_logits": None, "embedding": None}


class WaferNet(nn.Module):
    def __init__(self, num_classes: int, mode_cfg: Dict, backbone: str = "resnext50",
                 pretrained: bool = True, dropout: float = 0.5):
        super().__init__()
        self.mode_cfg = mode_cfg
        self.use_cgm = bool(mode_cfg.get("use_cgm", False))
        _legacy_ca = bool(mode_cfg.get("use_ca", False))
        self.use_tok_ca = bool(mode_cfg.get("use_tok_ca", _legacy_ca))
        self.use_bb_ca = bool(mode_cfg.get("use_bb_ca", _legacy_ca))
        self.use_ca = _legacy_ca
        self.use_tok_morph = bool(mode_cfg.get("use_tok_morph", True))
        self.backbone_name = backbone

        self.input_adapter = (CACGMTokenizer(7, 3, use_ca=self.use_tok_ca,
                                             use_morph=self.use_tok_morph)
                              if self.use_cgm else SimpleInputAdapter())

        if backbone.lower() == "resnet18":
            try:
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                base = models.resnet18(weights=weights)
            except Exception:
                base = models.resnet18(pretrained=pretrained)
            feat_dim = 512
        elif backbone.lower() == "resnet50":
            try:
                weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
                base = models.resnet50(weights=weights)
            except Exception:
                base = models.resnet50(pretrained=pretrained)
            feat_dim = 2048
        elif backbone.lower() == "resnext50":
            try:
                weights = models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1 if pretrained else None
                base = models.resnext50_32x4d(weights=weights)
            except Exception:
                base = models.resnext50_32x4d(pretrained=pretrained)
            feat_dim = 2048
        else:
            raise ValueError("backbone must be 'resnet18', 'resnet50' or 'resnext50'")

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        l3_channels = 256 if backbone.lower() == "resnet18" else 1024
        l4_channels = feat_dim
        self.ca_l3 = CoordAttention(l3_channels, reduction=32) if self.use_bb_ca else nn.Identity()
        self.ca_l4 = CoordAttention(l4_channels, reduction=32) if self.use_bb_ca else nn.Identity()
        self.ca_scale = nn.Parameter(torch.tensor(0.10)) if self.use_bb_ca else None
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = StandardHead(feat_dim, num_classes, dropout=dropout)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_adapter(x)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        if self.use_bb_ca:
            x = x + self.ca_scale * self.ca_l3(x)
        x = self.layer4(x)
        if self.use_bb_ca:
            x = x + self.ca_scale * self.ca_l4(x)
        feat = self.pool(x).flatten(1)
        return feat

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.forward_features(x)
        return self.head(feat)

    def backbone_parameters(self):
        modules = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        params = []
        for m in modules:
            params.extend(list(m.parameters()))
        return [p for p in params if p.requires_grad]

    def head_parameters(self):
        backbone_ids = set()
        for m in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
            for p in m.parameters():
                backbone_ids.add(id(p))
        params = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [p for p in params if p.requires_grad]


def compute_loss(outputs: Dict[str, torch.Tensor], y: torch.Tensor, cfg: Config,
                 ce_loss: nn.Module) -> Tuple[torch.Tensor, Dict[str, float]]:
    loss = ce_loss(outputs["logits"], y)
    return loss, {"main": float(loss.detach().cpu())}


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if k in msd and v.dtype.is_floating_point:
                v.copy_(v * d + msd[k].detach() * (1.0 - d))
            elif k in msd:
                v.copy_(msd[k])


def make_weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    counts = df["label"].value_counts().to_dict()
    weights = df["label"].map(lambda x: 1.0 / counts[int(x)]).values.astype(np.float64)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def make_param_groups(model: WaferNet, cfg: Config):
    return [
        {"params": model.backbone_parameters(), "lr": cfg.backbone_lr},
        {"params": model.head_parameters(), "lr": cfg.head_lr},
    ]


def make_scheduler(optimizer, cfg: Config):
    def lr_lambda(epoch):
        if cfg.warmup_epochs > 0 and epoch < cfg.warmup_epochs:
            return float(epoch + 1) / float(cfg.warmup_epochs)
        progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(path: str, model: nn.Module, optimizer, scheduler, scaler, ema,
                    epoch: int, history: list, best_score: float, best_epoch: int,
                    no_improve: int) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "ema_state_dict": ema.ema.state_dict() if ema is not None else None,
        "history": history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "no_improve": no_improve,
        "rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["torch_cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, path)


def load_checkpoint(path: str, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


@torch.no_grad()
def tta8_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    logits_list = []
    variants = []
    variants.append(x)
    variants.append(torch.rot90(x, 1, dims=[2, 3]))
    variants.append(torch.rot90(x, 2, dims=[2, 3]))
    variants.append(torch.rot90(x, 3, dims=[2, 3]))
    xf = torch.flip(x, dims=[3])
    variants.append(xf)
    variants.append(torch.rot90(xf, 1, dims=[2, 3]))
    variants.append(torch.rot90(xf, 2, dims=[2, 3]))
    variants.append(torch.rot90(xf, 3, dims=[2, 3]))
    for v in variants:
        logits_list.append(model(v)["logits"])
    return torch.stack(logits_list, dim=0).mean(dim=0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_tta: bool = False) -> Dict:
    model.eval()
    ys, preds, probs_all = [], [], []
    total_loss = 0.0
    n_batches = 0
    for x, y, sid in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if use_tta:
            logits = tta8_logits(model, x)
        else:
            logits = model(x)["logits"]
        loss = F.cross_entropy(logits, y)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
        ys.extend(y.cpu().numpy().tolist())
        preds.extend(pred.cpu().numpy().tolist())
        probs_all.append(probs.cpu().numpy())
        total_loss += float(loss.detach().cpu())
        n_batches += 1
    y_true = np.array(ys)
    y_pred = np.array(preds)
    return {
        "loss": total_loss / max(1, n_batches),
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": np.concatenate(probs_all, axis=0) if probs_all else None,
    }


def train_one_fold_for_cl(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: Config, class_names: List[str], fold: int, logger: Logger) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_cfg = copy.deepcopy(cfg)
    fold_cfg.batch_size = cfg.cl_batch_size
    fold_cfg.epochs = cfg.cl_epochs
    fold_cfg.backbone = cfg.cl_model
    fold_cfg.backbone_lr = cfg.cl_lr
    fold_cfg.head_lr = cfg.cl_lr
    fold_cfg.weight_decay = cfg.cl_weight_decay
    mode_cfg = {"use_cgm": False, "use_ca": False}

    train_ds = WaferDataset(train_df, fold_cfg, class_names, is_train=True)
    val_ds = WaferDataset(val_df, fold_cfg, class_names, is_train=False)
    sampler = make_weighted_sampler(train_df)
    train_loader = DataLoader(train_ds, batch_size=cfg.cl_batch_size, sampler=sampler,
                              num_workers=cfg.cl_num_workers, pin_memory=torch.cuda.is_available(), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.cl_batch_size * 2, shuffle=False,
                            num_workers=cfg.cl_num_workers, pin_memory=torch.cuda.is_available())

    model = WaferNet(num_classes=len(class_names), mode_cfg=mode_cfg,
                     backbone=cfg.cl_model, pretrained=cfg.use_pretrained, dropout=cfg.dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.cl_lr, weight_decay=cfg.cl_weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.cl_epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))

    logger.log(f"[CL Fold {fold}] train={len(train_df)} val={len(val_df)} epochs={cfg.cl_epochs} model={cfg.cl_model}")
    best_state = None
    best_acc = -1.0
    for ep in range(cfg.cl_epochs):
        model.train()
        losses = []
        for x, y, sid in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and device.type == "cuda")):
                logits = model(x)["logits"]
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        ev = evaluate(model, val_loader, device, use_tta=False)
        if ev["acc"] > best_acc:
            best_acc = ev["acc"]
            best_state = copy.deepcopy(model.state_dict())
        logger.log(f"[CL Fold {fold}] Ep {ep+1:02d}/{cfg.cl_epochs} loss={np.mean(losses):.4f} val_acc={ev['acc']:.4f} best={best_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    ev = evaluate(model, val_loader, device, use_tta=False)
    logger.log(f"[CL Fold {fold}] final OOF acc={ev['acc']:.4f}")
    return ev["probs"]


def confident_learning_clean(df: pd.DataFrame, cfg: Config, class_names: List[str], logger: Logger) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not cfg.run_cleaning:
        logger.log("Confident learning skipped: using raw selected dataset.")
        df2 = df.copy()
        df2["is_suspect"] = False
        return df2, pd.DataFrame()

    logger.log("=" * 90)
    logger.log(f"Step 1: Confident-learning based cleaning of the {len(df)} samples handed to it")
    logger.log(f"Selected dataset size before cleaning: {len(df)}")
    logger.log(f"CL folds={cfg.cl_folds}, CL epochs={cfg.cl_epochs}, CL model={cfg.cl_model}")

    y = df["label"].values.astype(int)
    oof_probs = np.zeros((len(df), len(class_names)), dtype=np.float32)
    skf = StratifiedKFold(n_splits=cfg.cl_folds, shuffle=True, random_state=cfg.seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(df)), y), start=1):
        train_df = df.iloc[tr_idx].reset_index(drop=True)
        val_df = df.iloc[va_idx].reset_index(drop=True)
        probs = train_one_fold_for_cl(train_df, val_df, cfg, class_names, fold, logger)
        oof_probs[va_idx] = probs

    pred = oof_probs.argmax(axis=1)
    pred_prob = oof_probs[np.arange(len(df)), pred]
    given_prob = oof_probs[np.arange(len(df)), y]
    margin = pred_prob - given_prob

    thresholds = np.zeros(len(class_names), dtype=np.float32)
    for j in range(len(class_names)):
        m = pred == j
        thresholds[j] = float(pred_prob[m].mean()) if m.any() else 1.0

    suspicious = (pred != y) & (pred_prob > thresholds[pred]) & (pred_prob >= cfg.cl_min_pred_prob) & (margin >= cfg.cl_min_margin)
    suspect_idx = np.where(suspicious)[0]

    max_remove = int(len(df) * cfg.cl_max_remove_ratio)
    if max_remove > 0 and len(suspect_idx) > max_remove:
        order = np.argsort(-margin[suspect_idx])
        suspect_idx = suspect_idx[order[:max_remove]]
        suspicious = np.zeros(len(df), dtype=bool)
        suspicious[suspect_idx] = True
        logger.log(f"Safety cap applied: keep top {max_remove} suspicious samples by margin.")

    report_rows = []
    for i in range(len(df)):
        report_rows.append({
            "sample_id": int(df.iloc[i]["sample_id"]),
            "given_label": class_names[int(y[i])],
            "pred_label": class_names[int(pred[i])],
            "given_idx": int(y[i]),
            "pred_idx": int(pred[i]),
            "pred_prob": float(pred_prob[i]),
            "given_prob": float(given_prob[i]),
            "margin": float(margin[i]),
            "threshold_pred_class": float(thresholds[pred[i]]),
            "is_suspect": bool(suspicious[i]),
        })
    suspect_df = pd.DataFrame(report_rows)
    suspect_path = os.path.join(cfg.output_dir, "confident_learning_all_samples.csv")
    suspect_df.to_csv(suspect_path, index=False, encoding="utf-8-sig")

    thresholds_df = pd.DataFrame({"class": class_names, "threshold_tj": thresholds})
    thresholds_df.to_csv(os.path.join(cfg.output_dir, "confident_learning_class_thresholds.csv"), index=False, encoding="utf-8-sig")

    flagged_df = suspect_df[suspect_df["is_suspect"]].sort_values("margin", ascending=False)
    flagged_path = os.path.join(cfg.output_dir, "suspected_label_errors_removed.csv")
    flagged_df.to_csv(flagged_path, index=False, encoding="utf-8-sig")

    clean_df = df.iloc[~suspicious].copy().reset_index(drop=True)
    removed_df = df.iloc[suspicious].copy().reset_index(drop=True)

    logger.log(f"CL OOF raw accuracy on selected dataset: {accuracy_score(y, pred):.4f}")
    logger.log(f"Suspicious samples removed: {len(removed_df)} / {len(df)} ({len(removed_df)/max(1,len(df))*100:.2f}%)")
    logger.log("Removed class distribution by given label:")
    for cls in class_names:
        cnt = int((removed_df["label_str"] == cls).sum()) if len(removed_df) else 0
        logger.log(f"  {cls:10s}: {cnt}")

    meta = {
        "cleaned_dataset_setting": True,
        "seed": int(cfg.seed),
        "cleaning_scope": cfg.cleaning_scope,
        "cleaned_part": ("training split only" if cfg.cleaning_scope == "train_only"
                         else "whole dataset (legacy)"),
        "test_cleaned": bool(cfg.cleaning_scope == "full"),
        "cleaned_at": now_str(),
        "raw_selected_samples": int(len(df)),
        "removed_suspicious_samples": int(len(removed_df)),
        "clean_samples": int(len(clean_df)),
        "clean_sample_ids_sha1": ids_sha1(clean_df["sample_id"].values),
        "removed_sample_ids_sha1": ids_sha1(removed_df["sample_id"].values) if len(removed_df) else None,
        "cl_folds": cfg.cl_folds,
        "cl_epochs": cfg.cl_epochs,
        "cl_model": cfg.cl_model,
        "threshold_rule": "pred != given and pred_prob > class_threshold[pred] and pred_prob >= cl_min_pred_prob and margin >= cl_min_margin",
        "cl_min_pred_prob": cfg.cl_min_pred_prob,
        "cl_min_margin": cfg.cl_min_margin,
        "cl_max_remove_ratio": cfg.cl_max_remove_ratio,
    }
    with open(os.path.join(cfg.output_dir, "clean_benchmark_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if cfg.cl_save_preview and len(flagged_df) > 0:
        save_suspect_preview(df, flagged_df.head(32), cfg, class_names, os.path.join(cfg.output_dir, "suspected_label_errors_preview.png"))
    return clean_df, removed_df


def save_suspect_preview(df: pd.DataFrame, flagged_df: pd.DataFrame, cfg: Config, class_names: List[str], save_path: str) -> None:
    n = len(flagged_df)
    if n == 0:
        return
    cols = 8
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    if rows == 1:
        axes = np.array([axes])
    for ax in axes.flatten():
        ax.axis("off")
    for k, (_, row) in enumerate(flagged_df.iterrows()):
        sid = int(row["sample_id"])
        rec = df[df["sample_id"] == sid].iloc[0]
        img = resize_wafer_map(rec["waferMap"], cfg.img_size)
        ax = axes.flatten()[k]
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(f"{row['given_label']}→{row['pred_label']}\np={row['pred_prob']:.2f},m={row['margin']:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def split_clean_dataset(clean_df: pd.DataFrame, cfg: Config, logger: Logger,
                        stage_label: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        clean_df,
        test_size=cfg.test_size,
        stratify=clean_df["label"],
        random_state=cfg.seed,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    logger.log("=" * 90)
    logger.log(stage_label or "Step 2: Split clean benchmark into train/test")
    logger.log(f"Train/Test split = {1-cfg.test_size:.1%}/{cfg.test_size:.1%}")
    logger.log(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")
    return train_df, test_df


def train_final_model(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config,
                      class_names: List[str], logger: Logger, resume: bool = False) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.log("=" * 90)
    logger.log("Step 3: Train final detection model")
    logger.log(f"Device: {device}")
    if torch.cuda.is_available():
        logger.log(f"GPU: {torch.cuda.get_device_name(0)}")
    mode_cfg = MODE_CONFIGS[cfg.mode]

    logger.log(f"Mode: {cfg.mode} | {mode_cfg['name']}")
    logger.log(f"Backbone: {cfg.backbone} | img_size={cfg.img_size} | epochs={cfg.epochs} | batch_size={cfg.batch_size}")
    logger.log(f"Modules: CA-CGM tokenizer={mode_cfg.get('use_cgm')} | "
               f"tokenizer-CA={mode_cfg.get('use_tok_ca', mode_cfg.get('use_ca'))} | "
               f"backbone-CoordAttention={mode_cfg.get('use_bb_ca', mode_cfg.get('use_ca'))} | "
               f"tokenizer-CGM={mode_cfg.get('use_tok_morph', True)}")

    train_ds = WaferDataset(train_df, cfg, class_names, is_train=True)
    test_ds = WaferDataset(test_df, cfg, class_names, is_train=False)
    sampler = make_weighted_sampler(train_df) if cfg.use_weighted_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size * cfg.val_batch_multiplier,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = WaferNet(
        num_classes=len(class_names),
        mode_cfg=mode_cfg,
        backbone=cfg.backbone,
        pretrained=cfg.use_pretrained,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = optim.AdamW(make_param_groups(model, cfg), weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(optimizer, cfg)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0 else None

    history = []
    best_score = -1.0
    best_epoch = 0
    best_path = os.path.join(cfg.output_dir, "best_model.pth")
    no_improve = 0
    start_epoch = 1
    checkpoint_path = os.path.join(cfg.output_dir, "checkpoint.pth")

    if resume and os.path.exists(checkpoint_path):
        logger.log("--- Resuming from checkpoint ---")
        ckpt = load_checkpoint(checkpoint_path, device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.ema.load_state_dict(ckpt["ema_state_dict"])
        history = ckpt.get("history", [])
        best_score = ckpt.get("best_score", -1.0)
        best_epoch = ckpt.get("best_epoch", 0)
        no_improve = ckpt.get("no_improve", 0)
        start_epoch = ckpt["epoch"] + 1
        if "rng_state" in ckpt:
            random.setstate(ckpt["rng_state"])
        if "np_rng_state" in ckpt:
            np.random.set_state(ckpt["np_rng_state"])
        if "torch_rng_state" in ckpt:
            try:
                torch.set_rng_state(ckpt["torch_rng_state"])
            except (TypeError, RuntimeError):
                pass
        if "torch_cuda_rng_state" in ckpt and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(ckpt["torch_cuda_rng_state"])
            except (TypeError, RuntimeError):
                pass
        logger.log(f"Resumed from epoch {ckpt['epoch']} | best_score={best_score:.4f} at best_epoch={best_epoch}")
    elif resume:
        logger.log("--- Resume requested but no checkpoint found, starting from scratch ---")

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        loss_meter, main_meter = [], []
        correct = 0
        total = 0
        for x, y, sid in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.amp and device.type == "cuda")):
                outputs = model(x)
                loss, parts = compute_loss(outputs, y, cfg, ce_loss)
            scaler.scale(loss).backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            loss_meter.append(float(loss.detach().cpu()))
            main_meter.append(parts.get("main", 0.0))
            pred = outputs["logits"].argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += int(y.size(0))
        scheduler.step()

        eval_model = ema.ema if ema is not None else model
        ev = evaluate(eval_model, test_loader, device, use_tta=False)
        score = 0.5 * ev["acc"] + 0.5 * ev["macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            torch.save(eval_model.state_dict(), best_path)
            saved = "*"
        else:
            no_improve += 1
            saved = ""

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(loss_meter)),
            "train_main_loss": float(np.mean(main_meter)),
            "train_proto_loss": 0.0,
            "train_attr_loss": 0.0,
            "train_margin_loss": 0.0,
            "train_acc": correct / max(1, total),
            "test_loss": ev["loss"],
            "test_acc": ev["acc"],
            "test_macro_f1": ev["macro_f1"],
            "test_weighted_f1": ev["weighted_f1"],
            "test_macro_recall": ev["macro_recall"],
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else optimizer.param_groups[0]["lr"],
            "saved_best": bool(saved),
        }
        history.append(row)
        logger.log(
            f"Ep {epoch:02d}/{cfg.epochs} | "
            f"train_loss={row['train_loss']:.4f} acc={row['train_acc']:.4f} | "
            f"test_acc={ev['acc']:.4f} macroF1={ev['macro_f1']:.4f} wF1={ev['weighted_f1']:.4f} | "
            f"score={score:.4f} best_ep={best_epoch} {saved}"
        )

        save_checkpoint(checkpoint_path, model, optimizer, scheduler, scaler, ema,
                        epoch, history, best_score, best_epoch, no_improve)

        if cfg.early_stopping_patience > 0 and no_improve >= cfg.early_stopping_patience:
            logger.log(f"Early stopping at epoch {epoch}: no improvement for {no_improve} epochs.")
            break

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    pd.DataFrame(history).to_csv(os.path.join(cfg.output_dir, "history.csv"), index=False, encoding="utf-8-sig")

    if cfg.make_figures:
        try:
            plot_training_curves(history, cfg, mode_cfg, best_epoch, logger)
        except Exception as e:
            import traceback
            logger.log(f"[viz] training curves FAILED (experiment continues): {e}")
            logger.log(traceback.format_exc())

    final_model = WaferNet(
        num_classes=len(class_names),
        mode_cfg=mode_cfg,
        backbone=cfg.backbone,
        pretrained=False,
        dropout=cfg.dropout,
    ).to(device)
    final_model.load_state_dict(torch.load(best_path, map_location=device))

    ev_raw = evaluate(final_model, test_loader, device, use_tta=False)
    ev_tta = evaluate(final_model, test_loader, device, use_tta=cfg.use_tta8)

    save_final_outputs(ev_raw, ev_tta, cfg, class_names, mode_cfg, best_epoch, logger)

    run_posthoc_visualizations(final_model, test_ds, test_loader, ev_raw, cfg, class_names,
                               mode_cfg, device, logger)


def save_final_outputs(ev_raw: Dict, ev_tta: Dict, cfg: Config, class_names: List[str], mode_cfg: Dict,
                       best_epoch: int, logger: Logger) -> None:
    y_true = ev_tta["y_true"]
    y_pred = ev_tta["y_pred"]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    pd.DataFrame(report_dict).transpose().to_csv(os.path.join(cfg.output_dir, "classification_report_tta8.csv"), encoding="utf-8-sig")
    with open(os.path.join(cfg.output_dir, "classification_report_tta8.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(os.path.join(cfg.output_dir, "confusion_matrix_tta8.csv"), encoding="utf-8-sig")

    raw_report_dict = classification_report(ev_raw["y_true"], ev_raw["y_pred"], target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(raw_report_dict).transpose().to_csv(os.path.join(cfg.output_dir, "classification_report_raw.csv"), encoding="utf-8-sig")
    pd.DataFrame(confusion_matrix(ev_raw["y_true"], ev_raw["y_pred"], labels=list(range(len(class_names)))), index=class_names, columns=class_names).to_csv(
        os.path.join(cfg.output_dir, "confusion_matrix_raw.csv"), encoding="utf-8-sig"
    )

    mode_tag = figure_mode_tag(cfg)
    plot_confusion_matrix(cm, class_names,
                          figure_title("Confusion matrix", cfg, mode_cfg, tta=True),
                          os.path.join(figure_dir(cfg), f"confusion_matrix{mode_tag}_TTA8.png"), normalize=False)
    plot_confusion_matrix(cm, class_names,
                          figure_title("Confusion matrix (row-normalised)", cfg, mode_cfg, tta=True),
                          os.path.join(figure_dir(cfg), f"confusion_matrix{mode_tag}_TTA8_normalized.png"), normalize=True)
    plot_confusion_matrix(confusion_matrix(ev_raw["y_true"], ev_raw["y_pred"], labels=list(range(len(class_names)))),
                          class_names,
                          figure_title("Confusion matrix", cfg, mode_cfg, tta=False),
                          os.path.join(figure_dir(cfg), f"confusion_matrix{mode_tag}_raw.png"), normalize=False)

    per_class = []
    for i, cls in enumerate(class_names):
        total = int(cm[i].sum())
        correct = int(cm[i, i])
        per_class.append({
            "class": cls,
            "correct": correct,
            "total": total,
            "class_acc_recall": correct / total if total > 0 else 0.0,
            "precision": report_dict[cls]["precision"],
            "recall": report_dict[cls]["recall"],
            "f1": report_dict[cls]["f1-score"],
        })
    pd.DataFrame(per_class).to_csv(os.path.join(cfg.output_dir, "per_class_tta8.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "task": cfg.task,
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "cleaned_dataset_setting": cfg.clean_benchmark,
        "mode": cfg.mode,
        "mode_name": mode_cfg["name"],
        "backbone": cfg.backbone,
        "img_size": cfg.img_size,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "best_epoch": best_epoch,
        "raw_acc": ev_raw["acc"],
        "raw_macro_f1": ev_raw["macro_f1"],
        "raw_weighted_f1": ev_raw["weighted_f1"],
        "raw_macro_recall": ev_raw["macro_recall"],
        "tta8_acc": ev_tta["acc"],
        "tta8_macro_f1": ev_tta["macro_f1"],
        "tta8_weighted_f1": ev_tta["weighted_f1"],
        "tta8_macro_recall": ev_tta["macro_recall"],
        "tta8_macro_precision": ev_tta["macro_precision"],
        "tta8_mcc": ev_tta["mcc"],
        "use_cgm": mode_cfg.get("use_cgm"),
        "use_ca": mode_cfg.get("use_ca"),
        "use_tok_ca": mode_cfg.get("use_tok_ca", mode_cfg.get("use_ca")),
        "use_bb_ca": mode_cfg.get("use_bb_ca", mode_cfg.get("use_ca")),
        "use_tok_morph": mode_cfg.get("use_tok_morph", True),
        "ema_decay": cfg.ema_decay,
        "use_tta8": cfg.use_tta8,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(cfg.output_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(cfg.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.log("=" * 90)
    logger.log(f"Final Results | seed={cfg.seed} | mode={cfg.mode} | backbone={cfg.backbone} | "
               f"epochs={cfg.epochs} | test_size={cfg.test_size} | own_cleaning=True")
    logger.log(f"Raw  Acc={ev_raw['acc']*100:.2f}% | Macro-F1={ev_raw['macro_f1']*100:.2f}% | Weighted-F1={ev_raw['weighted_f1']*100:.2f}%")
    logger.log(f"TTA8 Acc={ev_tta['acc']*100:.2f}% | Macro-F1={ev_tta['macro_f1']*100:.2f}% | Weighted-F1={ev_tta['weighted_f1']*100:.2f}% | MCC={ev_tta['mcc']*100:.2f}%")
    logger.log("Saved outputs: summary.csv, classification reports, confusion matrices, per_class_tta8.csv")


def figure_mode_tag(cfg: Config) -> str:
    return f"_{cfg.mode}"


def figure_title(kind: str, cfg: Config, mode_cfg: Dict, tta: bool) -> str:
    return f"{kind} | {mode_cfg['name']} | {'TTA-8' if tta else 'no TTA'}"


def figure_dir(cfg: Config) -> str:
    d = os.path.join(cfg.output_dir, "New_Picture")
    ensure_dir(d)
    return d


def plot_training_curves(history: List[dict], cfg: Config, mode_cfg: Dict, best_epoch: int,
                         logger: Logger) -> None:
    if not history:
        logger.log("[viz] history is empty — training curves skipped.")
        return

    df = pd.DataFrame(history)
    ep = df["epoch"].values
    parts = [("train_main_loss", "main"), ("train_proto_loss", "proto"),
             ("train_attr_loss", "attr"), ("train_margin_loss", "margin")]
    parts = [(c, n) for c, n in parts if c in df.columns]
    has_aux = any(float(np.abs(df[c]).max()) > 0 for c, n in parts if n != "main")
    mode_tag = figure_mode_tag(cfg)
    title = figure_title("Training curves", cfg, mode_cfg, tta=False)

    def mark_best(ax):
        if best_epoch and best_epoch > 0:
            ax.axvline(best_epoch, color="green", ls=":", lw=1.3, alpha=0.85,
                       label=f"best epoch ({best_epoch})")

    def draw(curves, ylabel, fname):
        fig, ax = plt.subplots(figsize=(9.0, 5.5))
        for y, lab, style in curves:
            ax.plot(ep, y, style, ms=3.5, lw=1.4, label=lab)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(figure_title(f"{ylabel} curve", cfg, mode_cfg, tta=False), fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        mark_best(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(figure_dir(cfg), fname), dpi=220)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4))

    ax = axes[0]
    ax.plot(ep, df["train_loss"], "o-", ms=3.5, lw=1.4, label="train loss (total)")
    ax.plot(ep, df["test_loss"], "s-", ms=3.5, lw=1.4, label="test loss (CE)")
    if has_aux:
        for c, n in parts:
            if n != "main":
                ax.plot(ep, df[c], "--", lw=1.0, alpha=0.85, label=f"train {n}")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("Loss curve")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); mark_best(ax)

    ax = axes[1]
    ax.plot(ep, df["train_acc"], "o-", ms=3.5, lw=1.4, label="train acc")
    ax.plot(ep, df["test_acc"], "s-", ms=3.5, lw=1.4, label="test acc")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy"); ax.set_title("Accuracy curve")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); mark_best(ax)

    ax = axes[2]
    ax.plot(ep, df["test_macro_f1"], "s-", ms=3.5, lw=1.4, label="test macro-F1")
    ax.plot(ep, df["test_weighted_f1"], "^-", ms=3.5, lw=1.4, label="test weighted-F1")
    if "test_macro_recall" in df.columns:
        ax.plot(ep, df["test_macro_recall"], "d--", ms=3.0, lw=1.2, label="test macro-recall")
    ax.set_xlabel("epoch"); ax.set_ylabel("score"); ax.set_title("F1 / recall curve")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); mark_best(ax)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(figure_dir(cfg), f"training_curves{mode_tag}.png"), dpi=220)
    plt.close(fig)

    loss_curves = [(df["train_loss"].values, "train loss (total)", "o-"),
                   (df["test_loss"].values, "test loss (CE)", "s-")]
    if has_aux:
        loss_curves += [(df[c].values, f"train {n}", "--") for c, n in parts if n != "main"]
    draw(loss_curves, "loss", f"loss_curve{mode_tag}.png")

    acc_curves = [(df["train_acc"].values, "train acc", "o-"),
                  (df["test_acc"].values, "test acc", "s-"),
                  (df["test_macro_f1"].values, "test macro-F1", "^-"),
                  (df["test_weighted_f1"].values, "test weighted-F1", "d--")]
    draw(acc_curves, "accuracy / F1", f"accuracy_curve{mode_tag}.png")

    logger.log(f"[viz] Saved training_curves{mode_tag}.png, loss_curve{mode_tag}.png, "
               f"accuracy_curve{mode_tag}.png")


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, save_path: str,
                          normalize: bool = False) -> None:
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        cm_plot = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        vmax, fmt = 1.0, ".2f"
    else:
        cm_plot = cm
        vmax, fmt = float(cm.max()) if cm.size else 1.0, ".0f"

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    thresh = vmax / 2.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            ax.text(j, i, format(cm_plot[i, j], fmt), ha="center", va="center",
                    color="white" if cm_plot[i, j] > thresh else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def render_wafer_rgb(x: torch.Tensor) -> np.ndarray:
    pas = x[1].detach().cpu().numpy()
    fail = x[2].detach().cpu().numpy()
    nullc = x[0].detach().cpu().numpy()
    rgb = np.stack([fail, pas, nullc * 0.30], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def compute_gradcam(model: nn.Module, x: torch.Tensor, device: torch.device,
                    class_idx: Optional[int] = None) -> Tuple[Optional[np.ndarray], int, str]:
    model.eval()
    x = x.to(device)
    store: Dict[str, torch.Tensor] = {}

    def fwd_hook(module, inputs, output):
        store["act"] = output.detach()

    def bwd_hook(module, grad_input, grad_output):
        store["grad"] = grad_output[0].detach()

    h_fwd = model.layer4.register_forward_hook(fwd_hook)
    h_bwd = model.layer4.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)["logits"]
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[0, class_idx].backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)

    if "act" not in store or "grad" not in store:
        return None, int(class_idx), "relu"

    act = store["act"][0]
    grad = store["grad"][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    weighted = (weights * act).sum(dim=0, keepdim=True).unsqueeze(0)
    cam = F.relu(weighted)
    variant = "relu"
    if float(cam.abs().max()) < 1e-8:
        cam = weighted.abs()
        variant = "abs"
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy().astype(np.float32)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam, int(class_idx), variant


def gradcam_visualize(model: nn.Module, test_ds: WaferDataset, ev_raw: Dict, cfg: Config,
                      class_names: List[str], mode_cfg: Dict, device: torch.device, logger: Logger) -> None:
    if cfg.gradcam_max_per_class <= 0 and cfg.gradcam_num_errors <= 0:
        logger.log("[Grad-CAM] skipped (max_per_class=0 and num_errors=0)")
        return

    probs = np.asarray(ev_raw["probs"])
    y_true = np.asarray(ev_raw["y_true"])
    y_pred = np.asarray(ev_raw["y_pred"])

    picks: List[Tuple[int, str]] = []
    if cfg.gradcam_max_per_class > 0:
        for ci, cname in enumerate(class_names):
            ok = np.where((y_true == ci) & (y_pred == ci))[0]
            if len(ok) == 0:
                continue
            best = ok[np.argsort(-probs[ok, ci])][: cfg.gradcam_max_per_class]
            for i in best:
                picks.append((int(i), f"{cname} | correct  p={probs[i, ci]:.2f}"))

    if cfg.gradcam_num_errors > 0:
        err = np.where(y_true != y_pred)[0]
        if len(err):
            conf = probs[err, y_pred[err]]
            worst = err[np.argsort(-conf)][: cfg.gradcam_num_errors]
            for i in worst:
                picks.append((int(i), f"{class_names[y_true[i]]}→{class_names[y_pred[i]]} | WRONG  "
                                       f"p={probs[i, y_pred[i]]:.2f}"))

    if not picks:
        logger.log("[Grad-CAM] no samples selected — skipped")
        return
    picks = picks[: cfg.gradcam_max_images]

    n = len(picks)
    fig, axes = plt.subplots(n, 3, figsize=(10.2, 3.4 * n))
    axes = np.atleast_2d(axes)
    cmap = plt.get_cmap("jet")
    overlays = []
    for r, (idx, label) in enumerate(picks):
        x, y, sid = test_ds[idx]
        x1 = x.unsqueeze(0).float()
        cam, cam_cls, variant = compute_gradcam(model, x1, device)
        rgb = render_wafer_rgb(x)
        if cam is None:
            cam, variant = np.zeros(rgb.shape[:2], dtype=np.float32), "n/a"
        heat = cmap(cam)[..., :3]
        overlay = np.clip(0.55 * rgb + 0.45 * heat, 0.0, 1.0)
        cam_ttl = f"Grad-CAM (target={class_names[cam_cls]})"
        if variant == "abs":
            cam_ttl += "\n[relu map all-zero → |grad| shown]"
        for ax, img, ttl in zip(
            axes[r],
            [rgb, heat, overlay],
            [f"input (fail=red, pass=green)\n{label}", cam_ttl, f"overlay | sid={sid}"],
        ):
            ax.imshow(img, interpolation="nearest")
            ax.set_title(ttl, fontsize=8)
            ax.axis("off")
        overlays.append((int(sid), class_names[int(y)], class_names[int(cam_cls)], variant, label))

    mode_tag = figure_mode_tag(cfg)
    fig.suptitle(figure_title("Grad-CAM", cfg, mode_cfg, tta=False), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(figure_dir(cfg), f"gradcam_samples{mode_tag}.png"), dpi=200)
    plt.close(fig)

    pd.DataFrame(overlays, columns=["sample_id", "true_label", "cam_target", "cam_variant", "caption"]).to_csv(
        os.path.join(figure_dir(cfg), f"gradcam_samples{mode_tag}_index.csv"), index=False, encoding="utf-8-sig")
    logger.log(f"[Grad-CAM] Saved gradcam_samples{mode_tag}.png ({n} samples) + "
               f"gradcam_samples{mode_tag}_index.csv")


def tsne_visualize(model: nn.Module, loader: DataLoader, ev_raw: Dict, cfg: Config,
                   class_names: List[str], mode_cfg: Dict, device: torch.device, logger: Logger) -> None:
    if cfg.tsne_max_samples <= 0:
        logger.log("[t-SNE] skipped (tsne_max_samples=0)")
        return

    from sklearn.manifold import TSNE

    model.eval()
    feats, sids = [], []
    with torch.no_grad():
        for x, y, sid in loader:
            f = model.forward_features(x.to(device, non_blocking=True))
            feats.append(f.detach().cpu().numpy().astype(np.float32))
            sids.extend([int(s) for s in sid])
    feats_all = np.concatenate(feats, axis=0)
    y_true = np.asarray(ev_raw["y_true"])
    y_pred = np.asarray(ev_raw["y_pred"])
    n_all = len(feats_all)

    idx = np.arange(n_all)
    if n_all > cfg.tsne_max_samples:
        rng = np.random.RandomState(cfg.seed)
        per_class = max(1, int(math.ceil(cfg.tsne_max_samples / len(class_names))))
        keep = []
        for ci in range(len(class_names)):
            ci_idx = idx[y_true == ci]
            if len(ci_idx) > per_class:
                ci_idx = rng.choice(ci_idx, size=per_class, replace=False)
            keep.append(ci_idx)
        idx = np.concatenate(keep)
        if len(idx) > cfg.tsne_max_samples:
            idx = rng.choice(idx, size=cfg.tsne_max_samples, replace=False)
        idx = np.sort(idx)

    logger.log(f"[t-SNE] embedding {len(idx)}/{n_all} test samples ({feats_all.shape[1]}-d features) ...")
    perplexity = float(min(30.0, max(5.0, (len(idx) - 1) / 3.0)))
    Z = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
             random_state=cfg.seed).fit_transform(feats_all[idx])

    emb_df = pd.DataFrame({
        "sample_id": [sids[i] for i in idx],
        "true_idx": y_true[idx],
        "pred_idx": y_pred[idx],
        "true_label": [class_names[int(v)] for v in y_true[idx]],
        "pred_label": [class_names[int(v)] for v in y_pred[idx]],
        "correct": (y_true[idx] == y_pred[idx]).astype(int),
        "tsne_x": Z[:, 0],
        "tsne_y": Z[:, 1],
    })
    mode_tag = figure_mode_tag(cfg)
    emb_df.to_csv(os.path.join(figure_dir(cfg), f"tsne_features{mode_tag}.csv"), index=False, encoding="utf-8-sig")

    colors = plt.get_cmap("tab10")(np.arange(len(class_names)) % 10)
    fig, axes = plt.subplots(1, 2, figsize=(19, 8.5))
    for ax, vals, ttl in ((axes[0], y_true[idx], "coloured by TRUE label"),
                          (axes[1], y_pred[idx], "coloured by PREDICTED label")):
        for ci, cname in enumerate(class_names):
            m = vals == ci
            if m.any():
                ax.scatter(Z[m, 0], Z[m, 1], s=8, color=colors[ci], alpha=0.65,
                           linewidths=0, label=cname)
        wrong = y_true[idx] != y_pred[idx]
        if wrong.any():
            ax.scatter(Z[wrong, 0], Z[wrong, 1], s=52, facecolors="none", edgecolors="black",
                       linewidths=0.8, label="misclassified")
        ax.set_title(f"{figure_title('t-SNE', cfg, mode_cfg, tta=False)}\n{ttl}", fontsize=11)
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, markerscale=2.2, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir(cfg), f"tsne_features{mode_tag}.png"), dpi=200)
    plt.close(fig)

    logger.log(f"[t-SNE] Saved tsne_features{mode_tag}.png + tsne_features{mode_tag}.csv "
               f"({len(idx)} samples, perplexity={perplexity:.1f})")


def expected_figure_files(mode: str) -> List[str]:
    return [
        f"training_curves_{mode}.png", f"loss_curve_{mode}.png", f"accuracy_curve_{mode}.png",
        f"confusion_matrix_{mode}_raw.png", f"confusion_matrix_{mode}_TTA8.png",
        f"confusion_matrix_{mode}_TTA8_normalized.png",
        f"gradcam_samples_{mode}.png", f"gradcam_samples_{mode}_index.csv",
        f"tsne_features_{mode}.png", f"tsne_features_{mode}.csv",
    ]


def save_figures_manifest(cfg: Config, logger: Logger) -> Dict[str, bool]:
    fig_dir = figure_dir(cfg)
    present = {n: os.path.isfile(os.path.join(fig_dir, n))
               for n in expected_figure_files(cfg.mode)}
    missing = [n for n, ok in present.items() if not ok]
    manifest = {
        "run_dir": cfg.output_dir,
        "seed": cfg.seed,
        "mode": cfg.mode,
        "make_figures": cfg.make_figures,
        "figures_present": present,
        "figures_missing": missing,
    }
    path = os.path.join(fig_dir, "figures_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logger.log(f"[viz] Figures written: {len(present) - len(missing)}/{len(present)} -> {path}")
    logger.log(f"[viz] MISSING figures: {missing}" if missing else "[viz] All expected figure artifacts are present.")
    return present


def run_posthoc_visualizations(model: nn.Module, test_ds: WaferDataset, test_loader: DataLoader,
                               ev_raw: Dict, cfg: Config, class_names: List[str], mode_cfg: Dict,
                               device: torch.device, logger: Logger) -> None:
    if not cfg.make_figures:
        logger.log("[viz] figures disabled (--no_figures): Grad-CAM / t-SNE skipped.")
        save_figures_manifest(cfg, logger)
        return

    logger.log("=" * 90)
    logger.log("Step 4: Post-hoc analysis (Grad-CAM, t-SNE)")
    for name, fn in (("Grad-CAM", gradcam_visualize), ("t-SNE", tsne_visualize)):
        try:
            if name == "Grad-CAM":
                fn(model, test_ds, ev_raw, cfg, class_names, mode_cfg, device, logger)
            else:
                fn(model, test_loader, ev_raw, cfg, class_names, mode_cfg, device, logger)
        except Exception as e:
            import traceback
            logger.log(f"[{name}] FAILED (experiment continues): {e}")
            logger.log(traceback.format_exc())

    save_figures_manifest(cfg, logger)


CLEAN_BUNDLE_FILES = ("clean_wm811k_dataframe.pkl", "train_df.pkl", "test_df.pkl")
CL_SETTING_KEYS = ("cl_folds", "cl_epochs", "cl_model", "cl_min_pred_prob", "cl_min_margin",
                   "cl_max_remove_ratio")


def shared_clean_dir(cfg: Config) -> str:
    seed_dir = os.path.dirname(os.path.abspath(cfg.output_dir.rstrip("\\/")))
    return os.path.join(seed_dir, "_shared_clean")


def bundle_complete(d: str) -> bool:
    return all(os.path.isfile(os.path.join(d, f)) for f in CLEAN_BUNDLE_FILES)


def load_clean_bundle(d: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return tuple(pd.read_pickle(os.path.join(d, f)) for f in CLEAN_BUNDLE_FILES)


def read_clean_meta(d: str) -> dict:
    p = os.path.join(d, "clean_benchmark_metadata.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def cache_matches(meta: dict, cfg: Config, allow_other_seed: bool = False) -> Tuple[bool, str]:
    if not meta:
        return False, "no cleaning metadata found next to the cached dataset"
    if meta.get("seed") is None:
        return False, "cached cleaning records no seed (written by an older version)"
    notes = []
    if int(meta["seed"]) != int(cfg.seed):
        if not allow_other_seed:
            return False, f"cached cleaning is for seed={meta['seed']} but this run is seed={cfg.seed}"
        notes.append(f"cached cleaning is for seed={meta['seed']} while this run is seed={cfg.seed} "
                     f"(accepted because --clean_cache_dir was given explicitly)")
    cached_scope = meta.get("cleaning_scope", "full")
    if cached_scope != cfg.cleaning_scope:
        return False, (f"cleaning protocol differs: cache={cached_scope} "
                       f"vs run={cfg.cleaning_scope}")
    for k in CL_SETTING_KEYS:
        if k in meta and meta[k] != getattr(cfg, k):
            return False, f"cleaning setting {k} differs: cache={meta[k]} vs run={getattr(cfg, k)}"
    return True, ("; ".join(notes) if notes
                  else "same seed, same cleaning settings and same cleaning protocol")


def copy_clean_bundle(src_dir: str, dst_dir: str) -> None:
    ensure_dir(dst_dir)
    for f in CLEAN_BUNDLE_FILES + ("clean_benchmark_metadata.json",):
        p = os.path.join(src_dir, f)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(dst_dir, f))


def find_sibling_clean_bundle(seed_dir: str, exclude_dir: str) -> Optional[str]:
    if not os.path.isdir(seed_dir):
        return None
    for name in sorted(os.listdir(seed_dir)):
        cand = os.path.join(seed_dir, name)
        if not os.path.isdir(cand) or os.path.abspath(cand) == os.path.abspath(exclude_dir):
            continue
        if bundle_complete(cand):
            return cand
    return None


def write_clean_provenance(cfg: Config, clean_df: pd.DataFrame, removed_df: Optional[pd.DataFrame],
                           clean_source: str, cache_dir: Optional[str], logger: Logger,
                           removed_count_hint: Optional[int] = None) -> None:
    n_removed = int(len(removed_df)) if removed_df is not None else removed_count_hint
    prov = {
        "seed": int(cfg.seed),
        "mode": cfg.mode,
        "clean_source": clean_source,
        "cleaning_scope": cfg.cleaning_scope,
        "test_cleaned": bool(cfg.cleaning_scope == "full"),
        "shared_clean": bool(cfg.shared_clean),
        "shared_clean_dir": cache_dir,
        "clean_samples": int(len(clean_df)),
        "removed_samples": n_removed,
        "clean_sample_ids_sha1": ids_sha1(clean_df["sample_id"].values),
        "removed_sample_ids_sha1": (ids_sha1(removed_df["sample_id"].values)
                                    if removed_df is not None and len(removed_df) else None),
        "written_at": now_str(),
    }
    with open(os.path.join(cfg.output_dir, "clean_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=2)
    logger.log(f"[clean] source={clean_source} | clean={prov['clean_samples']} "
               f"removed={prov['removed_samples']} | clean_sha1={prov['clean_sample_ids_sha1']} "
               f"-> clean_provenance.json")


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="CL-CA-CGPD-Net clean benchmark for WM811K & MixedWM38")
    p.add_argument("--data_path", type=str, required=True, help="Path to dataset pickle file")
    p.add_argument("--dataset", type=str, default="wm811k", choices=["wm811k", "mixedwm38"],
                   help="Dataset type: wm811k or mixedwm38")
    p.add_argument("--output_dir", type=str, default="outputs_cl_ca_cgpdnet_clean_wm811k")
    p.add_argument("--task", type=str, default="8class", choices=["8class", "9class"])
    p.add_argument("--mode", type=str, default="B", choices=list(MODE_CONFIGS.keys()),
                   help="A = ResNet/ResNeXt baseline, B = + CA-CGM Tokenizer (final model)")
    p.add_argument("--backbone", type=str, default="resnext50", choices=["resnext50", "resnet50"])
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--max_per_class", type=int, default=10000)
    p.add_argument("--none_cap", type=int, default=0)

    p.add_argument("--no_cleaning", action="store_true", help="Disable confident-learning cleaning")
    p.add_argument("--cl_folds", type=int, default=5)
    p.add_argument("--cl_epochs", type=int, default=8)
    p.add_argument("--cl_model", type=str, default="resnet18", choices=["resnet18", "resnet50", "resnext50"])
    p.add_argument("--cl_batch_size", type=int, default=16)
    p.add_argument("--cl_min_pred_prob", type=float, default=0.45)
    p.add_argument("--cl_min_margin", type=float, default=0.10)
    p.add_argument("--cl_max_remove_ratio", type=float, default=0.08)
    p.add_argument("--no_shared_clean", action="store_true",
                   help="Force per-model cleaning: do not use or write the per-seed shared "
                        "cleaning cache in <seed dir>\\_shared_clean")
    p.add_argument("--cleaning_scope", type=str, default="train_only", choices=["train_only", "full"],
                   help="train_only (default): split the raw data 80/20 first, clean only the training "
                        "split (the test split stays raw). full: legacy clean-the-whole-dataset-then-split")
    p.add_argument("--clean_cache_dir", type=str, default="",
                   help="Explicit path of a cleaning cache to READ, e.g. another seed's "
                        "<seed dir>\\_shared_clean. A cache belonging to a different seed is only "
                        "read (never overwritten) and the mismatch is logged loudly. Default: the "
                        "cache of this run's own seed, next to the output directory.")
    p.add_argument("--early_stopping_patience", type=int, default=0,
                   help="Stop after N epochs without improvement (0 = train the full epoch budget)")

    p.add_argument("--backbone_lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.50)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--no_tta8", action="store_true")
    p.add_argument("--no_figures", action="store_true",
                   help="Skip the training curves, Grad-CAM and t-SNE figures "
                        "(the confusion-matrix PNGs are always written)")
    p.add_argument("--gradcam_max_per_class", type=int, default=2,
                   help="Grad-CAM: number of correctly classified samples per class (0 = none)")
    p.add_argument("--tsne_max_samples", type=int, default=3000,
                   help="t-SNE: max test samples to embed (0 = skip t-SNE)")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--no_weighted_sampler", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")

    args = p.parse_args()
    cfg = Config(
        data_path=args.data_path,
        output_dir=args.output_dir,
        dataset=args.dataset,
        task=args.task,
        mode=args.mode,
        backbone=args.backbone,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        test_size=args.test_size,
        max_per_class=args.max_per_class,
        none_cap=args.none_cap,
        run_cleaning=not args.no_cleaning,
        cl_folds=args.cl_folds,
        cl_epochs=args.cl_epochs,
        cl_model=args.cl_model,
        cl_batch_size=args.cl_batch_size,
        cl_min_pred_prob=args.cl_min_pred_prob,
        cl_min_margin=args.cl_min_margin,
        cl_max_remove_ratio=args.cl_max_remove_ratio,
        shared_clean=not args.no_shared_clean,
        clean_cache_dir=args.clean_cache_dir,
        cleaning_scope=args.cleaning_scope,
        early_stopping_patience=args.early_stopping_patience,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        ema_decay=args.ema_decay,
        num_workers=args.num_workers,
        use_tta8=not args.no_tta8,
        make_figures=not args.no_figures,
        gradcam_max_per_class=args.gradcam_max_per_class,
        tsne_max_samples=args.tsne_max_samples,
        use_pretrained=not args.no_pretrained,
        use_weighted_sampler=not args.no_weighted_sampler,
        resume=args.resume,
    )
    return cfg


def main():
    cfg = parse_args()
    ensure_dir(cfg.output_dir)
    set_seed(cfg.seed)
    logger = Logger(cfg.output_dir)
    try:
        logger.log("=" * 90)
        logger.log("CL-CA-CGPD-Net Clean Benchmark — WM811K / MixedWM38 Cross-Dataset")
        logger.log(f"Dataset: {cfg.dataset} | Start time: {now_str()}")
        logger.log(json.dumps(asdict(cfg), ensure_ascii=False, indent=2))
        class_names = DEFECT_8_CLASSES if cfg.task == "8class" else DEFECT_9_CLASSES

        clean_pkl = os.path.join(cfg.output_dir, "clean_wm811k_dataframe.pkl")
        train_pkl = os.path.join(cfg.output_dir, "train_df.pkl")
        test_pkl = os.path.join(cfg.output_dir, "test_df.pkl")

        clean_source = None
        fresh_cleaned = False
        removed_df = None
        removed_hint = None
        clean_meta_src = cfg.output_dir
        cache_dir = (os.path.abspath(cfg.clean_cache_dir) if cfg.clean_cache_dir
                     else (shared_clean_dir(cfg) if cfg.shared_clean else None))
        cache_state = "absent"
        cache_why = "no shared-clean cache"
        cache_is_foreign = False
        cache_seed = None
        if cache_dir and bundle_complete(cache_dir):
            cache_meta = read_clean_meta(cache_dir)
            if cache_meta.get("seed") is not None:
                cache_seed = int(cache_meta["seed"])
                cache_is_foreign = (cache_seed != int(cfg.seed))
            cache_ok, cache_why = cache_matches(cache_meta, cfg,
                                                allow_other_seed=bool(cfg.clean_cache_dir))
            cache_state = "usable" if cache_ok else "mismatched"

        if cfg.resume and bundle_complete(cfg.output_dir):
            logger.log("--- Resume mode: loading existing cleaned dataset and splits ---")
            clean_df, train_df, test_df = load_clean_bundle(cfg.output_dir)
            logger.log(f"Loaded clean_df={len(clean_df)} train_df={len(train_df)} test_df={len(test_df)}")
            clean_source = "resume-own-dir"
            removed_hint = read_clean_meta(cfg.output_dir).get("removed_suspicious_samples")
            ok, why = cache_matches(read_clean_meta(cfg.output_dir), cfg)
            logger.log(f"Reused-cleaning check: {why}")
            if not ok:
                logger.log("WARNING: the reused cleaned dataset does not match this run's seed/"
                           "cleaning settings (was it copied in from another model?).")
        elif cache_state == "usable":
            logger.log("=" * 90)
            if cache_is_foreign:
                logger.log(f"NOTE: this run is deliberately trained on ANOTHER seed's cleaning "
                           f"(cache seed={cache_seed}, this run seed={cfg.seed}) — the cache is "
                           f"read-only for this run.")
            logger.log(f"Cleaned dataset of seed="
                       f"{cache_seed if cache_seed is not None else cfg.seed} loaded from {cache_dir}"
                       f" — every run using this cache trains and is tested on the same rows.")
            clean_df, train_df, test_df = load_clean_bundle(cache_dir)
            logger.log(f"Loaded clean_df={len(clean_df)} train_df={len(train_df)} test_df={len(test_df)}")
            clean_source = "shared-cache"
            clean_meta_src = cache_dir
            removed_hint = read_clean_meta(cache_dir).get("removed_suspicious_samples")
        else:
            if cache_state == "mismatched":
                logger.log(f"WARNING: ignoring the shared cache at {cache_dir}: {cache_why}")

            adopted_from = None
            if cache_dir and not cfg.clean_cache_dir:
                sibling = find_sibling_clean_bundle(os.path.dirname(cache_dir), cache_dir)
                if sibling is not None:
                    ok, why = cache_matches(read_clean_meta(sibling), cfg)
                    if ok:
                        copy_clean_bundle(sibling, cache_dir)
                        adopted_from = sibling
                        logger.log(f"Adopted the cleaning already produced by {sibling} as the "
                                   f"shared cleaning of seed={cfg.seed} (nothing re-cleaned).")
                    else:
                        logger.log(f"Sibling cleaning at {sibling} not adopted: {why}")

            if adopted_from is not None:
                clean_df, train_df, test_df = load_clean_bundle(cache_dir)
                logger.log(f"Loaded clean_df={len(clean_df)} train_df={len(train_df)} test_df={len(test_df)}")
                clean_source = "shared-cache-from-sibling"
                clean_meta_src = adopted_from
                removed_hint = read_clean_meta(adopted_from).get("removed_suspicious_samples")
            else:
                logger.log("=" * 90)
                logger.log(f"This run performs the confident-learning cleaning for seed={cfg.seed}"
                           + (f" and publishes it to the shared cache {cache_dir}" if cache_dir else ""))

                if cfg.dataset == "mixedwm38":
                    df = load_mixedwm38_dataframe(cfg, logger)
                else:
                    df = load_wm811k_dataframe(cfg, logger)

                if cfg.cleaning_scope == "train_only":
                    train_df, test_df = split_clean_dataset(
                        df, cfg, logger,
                        stage_label=f"Step 1: Split the RAW dataset "
                                    f"{1 - cfg.test_size:.0%}/{cfg.test_size:.0%} "
                                    f"(the test split is never cleaned)")
                    logger.log("=" * 90)
                    logger.log("Step 2: Confident-learning cleaning of the TRAINING split only")
                    clean_df, removed_df = confident_learning_clean(train_df, cfg, class_names, logger)
                    train_df = clean_df
                else:
                    logger.log("=" * 90)
                    logger.log("Cleaning scope: FULL dataset (legacy: clean first, then split)")
                    clean_df, removed_df = confident_learning_clean(df, cfg, class_names, logger)
                    train_df, test_df = split_clean_dataset(clean_df, cfg, logger)

                logger.log("Cleaned training-class distribution:")
                for cls in class_names:
                    logger.log(f"  {cls:10s}: {int((clean_df['label_str'] == cls).sum())}")
                logger.log("Cleaning fingerprint for this experiment "
                           f"(seed={cfg.seed}): clean_sha1={ids_sha1(clean_df['sample_id'].values)} | "
                           f"removed_sha1={ids_sha1(removed_df['sample_id'].values) if len(removed_df) else 'n/a'}")
                logger.log(f"Split used by every model of seed={cfg.seed}: train={len(train_df)} "
                           f"(cleaned) | test={len(test_df)} "
                           + ("(untouched raw split)" if cfg.cleaning_scope == "train_only"
                              else "(taken from the cleaned dataset)"))
                clean_source = "fresh"
                fresh_cleaned = True

        clean_df[["sample_id", "label_str", "label"]].to_csv(os.path.join(cfg.output_dir, "clean_wm811k_index.csv"), index=False, encoding="utf-8-sig")
        train_df[["sample_id", "label_str", "label"]].to_csv(os.path.join(cfg.output_dir, "train_index.csv"), index=False, encoding="utf-8-sig")
        test_df[["sample_id", "label_str", "label"]].to_csv(os.path.join(cfg.output_dir, "test_index.csv"), index=False, encoding="utf-8-sig")
        if removed_df is not None and len(removed_df) > 0:
            removed_df[["sample_id", "label_str", "label"]].to_csv(os.path.join(cfg.output_dir, "removed_wm811k_index.csv"), index=False, encoding="utf-8-sig")
        meta_dst = os.path.join(cfg.output_dir, "clean_benchmark_metadata.json")
        if clean_meta_src and not os.path.isfile(meta_dst):
            src_meta = os.path.join(clean_meta_src, "clean_benchmark_metadata.json")
            if os.path.isfile(src_meta):
                shutil.copy2(src_meta, meta_dst)
                logger.log("Copied the cleaning metadata into this run's directory.")

        if fresh_cleaned:
            dest = (cache_dir if (cache_dir and cache_state != "mismatched" and not cache_is_foreign)
                    else cfg.output_dir)
            ensure_dir(dest)
            clean_df.to_pickle(os.path.join(dest, "clean_wm811k_dataframe.pkl"))
            train_df.to_pickle(os.path.join(dest, "train_df.pkl"))
            test_df.to_pickle(os.path.join(dest, "test_df.pkl"))
            if dest == cache_dir:
                for extra in ("clean_benchmark_metadata.json", "clean_wm811k_index.csv",
                              "train_index.csv", "test_index.csv", "removed_wm811k_index.csv"):
                    p = os.path.join(cfg.output_dir, extra)
                    if os.path.isfile(p):
                        shutil.copy2(p, os.path.join(cache_dir, extra))
                try:
                    shutil.copy2(logger.path, os.path.join(cache_dir, "shared_cleaning_log.txt"))
                except Exception as e:
                    logger.log(f"(could not copy the cleaning log into the shared cache: {e})")
                logger.log(f"Published the cleaned dataset + cleaning log to the shared cache "
                           f"{cache_dir} (reusable by every other model of seed={cfg.seed}); "
                           f"arm directories do not keep their own copy.")
            else:
                logger.log(f"Stored the cleaned dataset in this run's directory {dest} "
                           f"(no usable shared cache for this run).")

        write_clean_provenance(cfg, clean_df, removed_df, clean_source, cache_dir, logger, removed_hint)

        train_final_model(train_df, test_df, cfg, class_names, logger, resume=cfg.resume)
        logger.log(f"End time: {now_str()}")
    except Exception as e:
        import traceback
        logger.log("ERROR: " + str(e))
        logger.log(traceback.format_exc())
        raise
    finally:
        logger.close()


if __name__ == "__main__":
    main()
