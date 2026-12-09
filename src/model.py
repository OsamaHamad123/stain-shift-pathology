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

    def __init__(self, n_classes: int = 9, dropout: float = 0.2, width: float = 1.0):
        super().__init__()
        c1, c2, c3 = (int(round(c * width)) for c in (32, 64, 128))
        self.features = nn.Sequential(block(3, c1), block(c1, c2), block(c2, c3))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c3, n_classes))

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


# --- "robust" arm: stain-colour, blur and JPEG augmentation, all on the GPU ---------

def _rotate_rows(m: torch.Tensor, max_deg: float, generator=None) -> torch.Tensor:
    """m: (N, k, 3) unit rows. Rotate each row by an angle in [0, max_deg]
    towards a random perpendicular direction."""
    r = torch.randn(m.shape, device=m.device, generator=generator)
    p = r - (r * m).sum(-1, keepdim=True) * m
    p = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ang = torch.deg2rad(max_deg * torch.rand(m.shape[:-1] + (1,), device=m.device, generator=generator))
    return torch.cos(ang) * m + torch.sin(ang) * p


def stain_colour_jitter(batch_uint8: torch.Tensor, max_deg: float = 10.0, alpha: float = 0.3,
                        beta: float = 0.05, generator=None) -> torch.Tensor:
    """hed_jitter plus a change of stain *colour*: the haematoxylin and eosin
    colour vectors used to render the tile back are each rotated by up to
    max_deg degrees. (N, H, W, 3) uint8 -> float32 in [0, 255]."""
    x = batch_uint8.float().clamp_(min=1.0)
    hed = _HED.to(x.device)
    conc = -torch.log(x / 255.0) @ torch.linalg.inv(hed)
    n = x.shape[0]
    m = hed.expand(n, 3, 3).clone()
    m[:, :2] = _rotate_rows(m[:, :2], max_deg, generator)
    a = 1 + alpha * (2 * torch.rand(n, 1, 1, 3, device=x.device, generator=generator) - 1)
    b = beta * (2 * torch.rand(n, 1, 1, 3, device=x.device, generator=generator) - 1)
    od = torch.einsum("nhwk,nkc->nhwc", conc * a + b, m)
    return (255.0 * torch.exp(-od)).clamp_(0, 255)


def random_blur(x: torch.Tensor, max_sigma: float = 1.0, p: float = 0.5, generator=None) -> torch.Tensor:
    """Gaussian blur with sigma ~ U(0, max_sigma) on a random share p of the
    tiles. x: (N, 3, H, W) float. Separable 7-tap kernels, one per tile."""
    n = x.shape[0]
    sigma = max_sigma * torch.rand(n, device=x.device, generator=generator)
    sigma = torch.where(torch.rand(n, device=x.device, generator=generator) < p, sigma, 0.0).clamp_min(1e-3)
    t = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t[None] / sigma[:, None]) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(3, 0)          # (N*3, 7)
    h, w = x.shape[2:]
    y = x.reshape(1, n * 3, h, w)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (3, 3, 0, 0), mode="reflect"),
                                   k[:, None, None, :], groups=n * 3)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, 3, 3), mode="reflect"),
                                   k[:, None, :, None], groups=n * 3)
    return y.reshape(n, 3, h, w)


# Standard JPEG quantisation tables (ITU-T T.81, Annex K).
_Q_LUMA = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_Q_CHROMA = torch.full((8, 8), 99.0)
_Q_CHROMA[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]],
                                 dtype=torch.float32)
_k = torch.arange(8, dtype=torch.float32)
_DCT = torch.cos((2 * _k[None] + 1) * _k[:, None] * torch.pi / 16) * torch.sqrt(torch.tensor(2 / 8))
_DCT[0] /= torch.sqrt(torch.tensor(2.0))                             # orthonormal DCT-II matrix


def _quant_tables(quality: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """IJG quality scaling, one table per tile: (N,) -> (N, 8, 8)."""
    scale = torch.where(quality < 50, 5000 / quality, 200 - 2 * quality)
    return torch.floor((base[None] * scale[:, None, None] + 50) / 100).clamp_(1, 255)


def _dct_quantise(ch: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """ch: (N, H, W) with H, W multiples of 8; table: (N, 8, 8)."""
    n, h, w = ch.shape
    d = _DCT.to(ch.device)
    b = (ch - 128).reshape(n, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
    c = d @ b @ d.T
    t = table[:, None, None]
    b = d.T @ (torch.round(c / t) * t) @ d
    return b.permute(0, 1, 3, 2, 4).reshape(n, h, w) + 128


def jpeg_sim(x: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
    """Simulated baseline JPEG (YCbCr, 4:2:0 chroma subsampling, 8x8 DCT,
    standard tables scaled by quality). x: (N, 3, H, W) float in [0, 255]."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    q_l = _quant_tables(quality, _Q_LUMA.to(x.device))
    q_c = _quant_tables(quality, _Q_CHROMA.to(x.device))
    y = _dct_quantise(y, q_l)
    chroma = torch.nn.functional.avg_pool2d(torch.stack([cb, cr], 1), 2)          # 4:2:0
    chroma = torch.stack([_dct_quantise(chroma[:, 0], q_c), _dct_quantise(chroma[:, 1], q_c)], 1)
    chroma = torch.nn.functional.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False)
    cb, cr = chroma[:, 0] - 128, chroma[:, 1] - 128
    out = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1)
    return out.clamp_(0, 255).round_()


def random_jpeg(x: torch.Tensor, q_range=(30, 95), p: float = 0.5, generator=None) -> torch.Tensor:
    n = x.shape[0]
    q = q_range[0] + (q_range[1] - q_range[0]) * torch.rand(n, device=x.device, generator=generator)
    out = jpeg_sim(x, q.round())
    keep = (torch.rand(n, device=x.device, generator=generator) >= p)[:, None, None, None]
    return torch.where(keep, x, out)


def robust_augment(batch_uint8: torch.Tensor, generator=None) -> torch.Tensor:
    """Lab -> scanner -> file: stain colour jitter, then blur, then JPEG.
    (N, H, W, 3) uint8 -> (N, 3, H, W) model input in [-0.5, 0.5]."""
    x = stain_colour_jitter(batch_uint8, generator=generator).permute(0, 3, 1, 2)
    x = random_blur(x, generator=generator)
    x = random_jpeg(x, generator=generator)
    return x.div_(255.0).sub_(0.5)


@torch.no_grad()
def predict_logprobs_tta(model: nn.Module, tiles: np.ndarray, device, batch: int = 1024) -> np.ndarray:
    """Test-time augmentation: average the softmax over the 8 flips/transposes
    of each tile. Returns log of the averaged probabilities (softmax of the
    result gives the averaged probabilities back)."""
    model.eval()
    out = []
    for i in range(0, len(tiles), batch):
        x = to_input(torch.from_numpy(tiles[i:i + batch]).to(device))
        p = 0
        for t in range(2):
            xt = x.transpose(2, 3) if t else x
            for f in ((), (2,), (3,), (2, 3)):
                p = p + torch.softmax(model(xt.flip(f) if f else xt).float(), 1)
        out.append(torch.log(p / 8).cpu())
    return torch.cat(out).numpy()


# --- ResNet-18 for 64x64 tiles (about 11 M parameters) -------------------------------

class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        return torch.relu(self.b2(self.c2(y)) + self.skip(x))


class ResNet18(nn.Module):
    """Standard ResNet-18 layout (2-2-2-2 basic blocks, 64-128-256-512
    channels). A 3x3 stem instead of 7x7 + max pooling, since tiles are only
    64x64; resolution goes 64 -> 32 -> 16 -> 8 -> 4."""

    def __init__(self, n_classes: int = 9, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        layers, cin = [], 64
        for cout, stride in ((64, 2), (128, 2), (256, 2), (512, 2)):
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(512, n_classes))

    def forward(self, x):
        f = self.features(self.stem(x))
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.head(f.float())


def build_model(name: str = "small", width: float = 1.0) -> nn.Module:
    return ResNet18() if name == "resnet18" else SmallCNN(width=width)
