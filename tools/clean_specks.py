#!/usr/bin/env python3
"""清掉透明 PNG 裡的孤立雜點（AI 去背常見的殘留像素）。

用法：python tools/clean_specks.py in.png out.png [--max-ratio 0.002]
小於主體面積 max-ratio 的連通塊一律設為全透明；主體與正常部件不動。
"""
import argparse
import cv2
import numpy as np
from PIL import Image


def clean(arr: np.ndarray, max_ratio: float = 0.002) -> tuple[np.ndarray, int]:
    a = arr[..., 3]
    n, labels, st, _ = cv2.connectedComponentsWithStats((a > 0).astype(np.uint8), connectivity=8)
    if n <= 2:
        return arr, 0
    sizes = st[1:, cv2.CC_STAT_AREA]
    limit = sizes.max() * max_ratio
    drop = np.where(sizes < limit)[0] + 1
    out = arr.copy()
    out[np.isin(labels, drop), 3] = 0
    return out, len(drop)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-ratio", type=float, default=0.002)
    a = ap.parse_args()
    arr = np.array(Image.open(a.src).convert("RGBA"))
    out, k = clean(arr, a.max_ratio)
    Image.fromarray(out).save(a.dst)
    print(f"{a.src}: 清掉 {k} 個雜點 → {a.dst}")
