"""Image comparison: PSNR (RGB, 8-bit) and SSIM (luma, 11x11 Gaussian window, as in Wang et al. 2004)."""
from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def decode_png(data: bytes) -> np.ndarray:
    """PNG bytes -> uint8 RGB array [H, W, 3]; raises if it is not a valid RGB(A) PNG."""
    im = Image.open(io.BytesIO(data))
    if im.format != "PNG":
        raise ValueError(f"not a PNG ({im.format})")
    if im.mode not in ("RGB", "RGBA"):
        raise ValueError(f"PNG mode {im.mode}, expected RGB")
    return np.asarray(im.convert("RGB"))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    def luma(x):
        t = torch.from_numpy(x.astype(np.float32))
        return (0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2])[None, None]
    x, y = luma(a), luma(b)
    g = torch.exp(-((torch.arange(11, dtype=torch.float32) - 5) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    win = (g[:, None] * g[None, :])[None, None]
    mu_x, mu_y = F.conv2d(x, win), F.conv2d(y, win)
    sxx = F.conv2d(x * x, win) - mu_x ** 2
    syy = F.conv2d(y * y, win) - mu_y ** 2
    sxy = F.conv2d(x * y, win) - mu_x * mu_y
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(m.mean())
