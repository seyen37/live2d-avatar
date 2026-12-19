#!/usr/bin/env python3
"""自動修正的前後對照圖：修正前｜修正後｜差異。

每個會改圖層的工具（clean_specks、upscale_layers…）都應該附一張對照圖，
人一眼就能確認「改了哪裡、有沒有改壞」，不用逐層打開比對。

用法（單獨使用）：python tools/compare.py before.png after.png out.jpg [--title 名稱]
程式內使用：from compare import before_after; before_after(arr0, arr1, "out.jpg", "名稱")

差異欄：灰階為修正後的圖，紅＝被移除（變透明）的像素，綠＝新增的像素，黃＝顏色改變。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAGENTA = (255, 0, 255)
COLOR_TOL = 12  # 顏色差超過這個值（0～255）才算「改變」


def _on_bg(rgba: np.ndarray, bg=MAGENTA) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.uint16)
    out = (rgba[..., :3].astype(np.uint16) * a + np.array(bg, np.uint16) * (255 - a)) // 255
    return out.astype(np.uint8)


def diff_stats(before: np.ndarray, after: np.ndarray) -> dict:
    a0, a1 = before[..., 3] > 0, after[..., 3] > 0
    both = a0 & a1
    dcol = np.abs(before[..., :3].astype(np.int16) - after[..., :3].astype(np.int16)).max(-1)
    return {
        "removed_px": int((a0 & ~a1).sum()),
        "added_px": int((~a0 & a1).sum()),
        "recolored_px": int((both & (dcol > COLOR_TOL)).sum()),
        "masks": (a0 & ~a1, ~a0 & a1, both & (dcol > COLOR_TOL)),
    }


def before_after(before: np.ndarray, after: np.ndarray, out: str | Path, title: str = "",
                 max_side: int = 900, pad: int = 24) -> dict:
    """輸出三欄對照圖，回傳變動統計（不含遮罩）。兩張圖尺寸需相同（RGBA uint8）。"""
    if before.shape != after.shape:
        raise ValueError(f"尺寸不同：{before.shape} vs {after.shape}")
    st = diff_stats(before, after)
    removed, added, recolored = st.pop("masks")
    alpha_any = (before[..., 3] > 0) | (after[..., 3] > 0)
    if alpha_any.any():
        ys, xs = np.nonzero(alpha_any)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, before.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, before.shape[1])
    else:
        y0, y1, x0, x1 = 0, before.shape[0], 0, before.shape[1]
    sl = (slice(y0, y1), slice(x0, x1))

    gray = cv2.cvtColor(_on_bg(after[sl], (255, 255, 255)), cv2.COLOR_RGB2GRAY)
    d = np.dstack([gray // 2 + 64] * 3).astype(np.uint8)
    # 小雜點縮圖後會消失，先膨脹讓它看得見
    k = np.ones((7, 7), np.uint8)
    for m, c in ((recolored, (255, 210, 0)), (added, (0, 200, 0)), (removed, (255, 0, 0))):
        mm = cv2.dilate(m[sl].astype(np.uint8), k).astype(bool)
        d[mm] = c
    panels = [_on_bg(before[sl]), _on_bg(after[sl]), d]
    h, w = panels[0].shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        panels = [cv2.resize(p, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                  for p in panels]
    ph, pw = panels[0].shape[:2]
    head = 40
    sheet = np.full((ph + head, pw * 3 + 20, 3), 255, np.uint8)
    for i, p in enumerate(panels):
        sheet[head:, i * (pw + 10):i * (pw + 10) + pw] = p
    labels = ["before", "after", f"diff  -{st['removed_px']} +{st['added_px']} ~{st['recolored_px']} px"]
    for i, t in enumerate(labels):
        cv2.putText(sheet, t, (i * (pw + 10) + 6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    if title:
        cv2.putText(sheet, title[:40], (pw * 3 - 260, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out, quality=90)
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    b = np.array(Image.open(a.before).convert("RGBA"))
    c = np.array(Image.open(a.after).convert("RGBA"))
    st = before_after(b, c, a.out, a.title or Path(a.after).stem)
    print(f"移除 {st['removed_px']} px、新增 {st['added_px']} px、變色 {st['recolored_px']} px → {a.out}")


if __name__ == "__main__":
    main()
