"""Global descriptors for pair selection: GeM pooling, cosine similarity, optional DINOv2."""
from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def gem_pool(fmap: np.ndarray, p: float = 3.0, eps: float = 1e-6) -> np.ndarray:
    """GeM pooling of a (C,H,W) map to an L2-normalised (C,) float32 vector. All-zero maps give no NaN."""
    x = np.maximum(np.asarray(fmap, np.float32), eps)
    v = np.power(np.power(x, p).mean(axis=(1, 2)), 1.0 / p)
    return l2_normalize(v)


def cosine_sim(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """(n,m) cosine similarity; zero vectors give similarity 0 (not NaN)."""
    a = l2_normalize(a, axis=1)
    b = a if b is None else l2_normalize(b, axis=1)
    return (a @ b.T).astype(np.float32)


def dinov2_descriptors(rgb_images, model_dir: str, device: str = "cpu", size: int = 224, p: float = 3.0) -> np.ndarray:
    """DINOv2 CLS + GeM(patch tokens), fp32, L2-normalised (n, 2C). torch/transformers imported lazily."""
    import cv2
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    with torch.no_grad():
        for rgb in rgb_images:
            x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            t = torch.from_numpy(((x - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(device)
            h = model(pixel_values=t).last_hidden_state[0].float().cpu().numpy()
            g = np.power(np.maximum(h[1:], 1e-6), p).mean(0) ** (1.0 / p)
            out.append(np.concatenate([l2_normalize(h[0]), l2_normalize(g)]))
    return l2_normalize(np.stack(out))
