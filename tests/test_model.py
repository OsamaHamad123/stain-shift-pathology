"""Tests for the CNN helpers. Skipped where PyTorch is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import model  # noqa: E402
import stain  # noqa: E402


def test_cnn_output_shape():
    m = model.SmallCNN()
    assert m(torch.zeros(2, 3, 64, 64)).shape == (2, 9)
    assert sum(p.numel() for p in m.parameters()) < 400_000


def test_augment_is_a_symmetry_of_the_square():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    out = model.augment(x)
    variants = []
    for t in (False, True):
        for fv in (False, True):
            for fh in (False, True):
                v = x.flip(3) if fh else x
                v = v.flip(2) if fv else v
                variants.append(v.transpose(2, 3) if t else v)
    for i in range(2):   # each tile is one of the 8 symmetries of itself
        assert any(torch.equal(out[i], v[i]) for v in variants)


def test_hed_jitter_identity_and_agreement_with_numpy():
    rng = np.random.default_rng(0)
    tiles = rng.integers(20, 250, size=(2, 8, 8, 3), dtype=np.uint8)
    same = model.hed_jitter(torch.from_numpy(tiles), alpha=0.0, beta=0.0).numpy()
    assert np.abs(same.astype(int) - tiles).max() <= 1          # rounding only
    # The torch deconvolution agrees with the NumPy one in stain.py.
    conc_np = stain.color_deconvolution(tiles, stain.unit_rows(stain.RUIFROK_HED), eps=1.0)
    od = -torch.log(torch.from_numpy(tiles).float().clamp(min=1) / 255)
    conc_t = (od @ model._HED_INV).numpy()
    assert np.allclose(conc_np, conc_t, atol=1e-4)


def test_hed_jitter_changes_colour_within_range():
    rng = np.random.default_rng(1)
    tiles = torch.from_numpy(rng.integers(60, 230, size=(16, 8, 8, 3), dtype=np.uint8))
    g = torch.Generator().manual_seed(0)
    out = model.hed_jitter(tiles, alpha=0.2, beta=0.05, generator=g)
    diff = (out.float() - tiles.float()).abs().mean().item()
    assert 0 < diff < 40


def test_jpeg_sim_close_to_opencv():
    import cv2
    rng = np.random.default_rng(0)
    # smooth random image (JPEG-like content), 64x64
    base = cv2.GaussianBlur(rng.integers(0, 256, (4, 64, 64, 3)).astype(np.uint8).reshape(-1, 64, 3),
                            (0, 0), 2).reshape(4, 64, 64, 3)
    x = torch.from_numpy(base).permute(0, 3, 1, 2).float()
    for q in (90, 50, 25):
        sim = model.jpeg_sim(x, torch.full((4,), float(q))).permute(0, 2, 3, 1).numpy()
        ref = np.stack([cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(t, cv2.COLOR_RGB2BGR),
                                                               [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1),
                                     cv2.COLOR_BGR2RGB) for t in base]).astype(float)
        damage = np.abs(ref - base).mean()
        assert np.abs(sim - ref).mean() < 0.5 * damage


def test_robust_parts_are_identity_at_zero_strength():
    rng = np.random.default_rng(1)
    tiles = torch.from_numpy(rng.integers(1, 256, (3, 16, 16, 3), dtype=np.uint8))
    out = model.stain_colour_jitter(tiles, max_deg=0, alpha=0, beta=0)
    assert (out - tiles.float()).abs().max() < 1e-3 * 255
    x = tiles.permute(0, 3, 1, 2).float()
    assert torch.allclose(model.random_blur(x, max_sigma=0.0), x, atol=1e-3)
    y = model.robust_augment(tiles)
    assert y.shape == (3, 3, 16, 16) and y.min() >= -0.5 - 1e-5 and y.max() <= 0.5 + 1e-5  # float rounding
