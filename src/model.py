"""Small CNN for 64x64 H&E tiles and the data helpers shared by training and evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pathmnist" / "pathmnist_64.npz"
CLASSES = ["adipose", "background", "debris", "lymphocytes", "mucus",
           "smooth muscle", "normal mucosa", "stroma", "tumour epithelium"]


def load_split(split: str):
    with np.load(DATA, allow_pickle=False) as d:   # never unpickle downloaded data
        return d[f"{split}_images"], d[f"{split}_labels"].ravel().astype(np.int64)


def block(cin: int, cout: int) -> nn.Sequential:
    """Two 3x3 conv + batch norm + ReLU, then 2x2 max pooling (halves the size)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """64 -> 32 -> 16 -> 8 pixels with 32, 64, 128 channels, global average
    pooling, dropout, linear classifier. About 0.29 M parameters."""

    def __init__(self, n_classes: int = 9, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        f = self.features(x)
        # The tiny classifier runs in float32 even under mixed precision: the
        # bfloat16 matrix-multiply path failed on this laptop's cuBLAS, and the
        # cost of keeping one 128x9 layer in float32 is negligible.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.head(f.float())


def to_input(batch_uint8: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float in [-0.5, 0.5]. No per-channel
    mean/std: that would itself be a colour normalisation."""
    return batch_uint8.permute(0, 3, 1, 2).float().div_(255.0).sub_(0.5)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flips and transposes, chosen per tile. Together they give all 8
    rotations/reflections of a square; tissue has no 'up', so the label stays
    the same. No colour augmentation here, on purpose: the baseline should show
    what happens when colour changes (the "hedaug" arm adds it separately)."""
    n = x.shape[0]
    pick = lambda: (torch.rand(n, device=x.device) < 0.5)[:, None, None, None]
    x = torch.where(pick(), x.flip(3), x)
    x = torch.where(pick(), x.flip(2), x)
    return torch.where(pick(), x.transpose(2, 3), x)


# Ruifrok H, E, DAB rows (unit norm) and their inverse, as torch constants.
_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_HED = _HED / _HED.norm(dim=1, keepdim=True)
_HED_INV = torch.linalg.inv(_HED)


def hed_jitter(batch_uint8: torch.Tensor, alpha: float = 0.2, beta: float = 0.05,
               generator: torch.Generator | None = None) -> torch.Tensor:
    """Random stain augmentation (in the spirit of Tellez et al. 2018).

    Each tile is split into haematoxylin, eosin and DAB amounts with the
    Ruifrok-Johnston matrix (stain.color_deconvolution, in torch). Each amount
    is scaled by a factor in [1 - alpha, 1 + alpha] and shifted by [-beta, beta]
    (optical-density units), then the tile is rendered back. Returns uint8.
    """
    x = batch_uint8.float().clamp_(min=1.0)
    od = -torch.log(x / 255.0)                                       # (N, H, W, 3)
    conc = od @ _HED_INV.to(x.device)
    n = x.shape[0]
    a = 1 + alpha * (2 * torch.rand(n, 1, 1, 3, device=x.device, generator=generator) - 1)
    b = beta * (2 * torch.rand(n, 1, 1, 3, device=x.device, generator=generator) - 1)
    out = 255.0 * torch.exp(-((conc * a + b) @ _HED.to(x.device)))
    return out.round_().clamp_(0, 255).to(torch.uint8)


@torch.no_grad()
def predict_logits(model: nn.Module, tiles: np.ndarray, device, batch: int = 1024,
                   amp: bool = False) -> np.ndarray:
    """Logits for uint8 tiles. With amp=True the convolutions run in bfloat16,
    as during mixed-precision training (used for the per-epoch validation)."""
    model.eval()
    layout = torch.channels_last if amp else torch.contiguous_format
    out = []
    for i in range(0, len(tiles), batch):
        x = to_input(torch.from_numpy(tiles[i:i + batch]).to(device)).contiguous(memory_format=layout)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            out.append(model(x).float().cpu())
    return torch.cat(out).numpy()
