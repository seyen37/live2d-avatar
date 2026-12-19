#!/usr/bin/env python3
"""清掉透明 PNG 裡的孤立雜點（AI 去背常見的殘留像素）。

用法：python tools/clean_specks.py in.png out.png [--max-ratio 0.002] [--compare 對照圖.jpg]
小於主體面積 max-ratio 的連通塊一律設為全透明；主體與正常部件不動。
--compare：輸出修正前｜修正後｜差異三欄對照圖（紅＝被清掉的雜點），確認沒有誤刪細部件。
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
    ap.add_argument("--compare", default=None, help="前後對照圖輸出路徑（.jpg／.png）")
    a = ap.parse_args()
    arr = np.array(Image.open(a.src).convert("RGBA"))
    out, k = clean(arr, a.max_ratio)
    Image.fromarray(out).save(a.dst)
    print(f"{a.src}: 清掉 {k} 個雜點 → {a.dst}")
    if a.compare:
        from compare import before_after
        st = before_after(arr, out, a.compare, f"clean_specks {k}")
        print(f"對照圖：{a.compare}（移除 {st['removed_px']} px）")
