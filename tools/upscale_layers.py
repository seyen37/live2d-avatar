"""把低解析度的拆件 PSD（例如 See-through 1024px 輸出）放大成母圖解析度的圖層。

See-through 只能在低解析度跑，但它給的是「哪個像素屬於哪個部件」和被遮住部分的補畫。
這支工具把每一層放大到 4K 母圖的大小，然後：

- 看得見的地方（該層是合成結果裡最上面的不透明層）：顏色直接取 4K 母圖，細節最清楚。
- 被別層擋住的地方（See-through 補畫的部分）：保留放大後的補畫顏色。
- 外輪廓（母圖本身是透明背景）：alpha 取母圖的 alpha，邊緣跟母圖一樣乾淨。
- 部件之間的內部邊界：放大後的 alpha 會變糊，用銳化曲線收回到約 1px 的過渡。
  名稱含 eyelash / eyewear / glass / blush / shadow / highlight 等柔邊部件，或結尾 _SEMI，不銳化。

輸入：拆件 PSD（由下到上）＋ 母圖 PNG（RGBA，與拆件同一張圖，只是解析度不同）
輸出：<out>/<名稱>.psd、<out>/layers/NN_<層名>.png、<out>/preview.png、<out>/upscale_report.json

用法：
    python tools/upscale_layers.py work/seethrough/teacher04_half_v1_refined.psd \
        work/master/teacher04_half_v1.png -o work/layers_4k
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SOFT_HINT = re.compile(r"eyelash|lash|eyewear|glass|lens|blush|cheek|shadow|highlight|glow|tear",
                       re.I)
OWN_ALPHA = 128      # 低解析度 alpha 超過這個值，才算是該層擁有這個像素
SHARPEN_GAIN = 4.0   # 內部邊界銳化倍率：放大 4 倍後的糊邊約收回 1px


def read_psd(path: Path) -> tuple[tuple[int, int], list[tuple[str, np.ndarray]]]:
    from psd_tools import PSDImage
    psd = PSDImage.open(path)
    out = []
    for lyr in psd.descendants():
        if lyr.is_group() or not lyr.is_visible():
            continue
        im = lyr.topil()
        if im is None:
            continue
        canvas = Image.new("RGBA", psd.size, (0, 0, 0, 0))
        canvas.paste(im.convert("RGBA"), (lyr.left, lyr.top))
        out.append((lyr.name.rstrip("\x00").strip(), np.array(canvas)))
    return psd.size, out


def upscale_rgba(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """premultiplied 放大，避免透明像素的顏色滲進邊緣。傳回 float32 0..1。"""
    f = img.astype(np.float32) / 255
    a = f[..., 3:]
    pre = np.concatenate([f[..., :3] * a, a], axis=-1)
    pre = np.clip(cv2.resize(pre, size, interpolation=cv2.INTER_CUBIC), 0, 1)
    a = pre[..., 3:]
    rgb = np.divide(pre[..., :3], a, out=np.zeros_like(pre[..., :3]), where=a > 1e-4)
    return np.concatenate([np.clip(rgb, 0, 1), a], axis=-1)


def ownership(layers: list[np.ndarray]) -> np.ndarray:
    """低解析度下每個像素由哪一層「看得見」：由上往下第一個 alpha 夠高的層；-1 表示背景。"""
    h, w = layers[0].shape[:2]
    owner = np.full((h, w), -1, np.int16)
    for i in range(len(layers) - 1, -1, -1):
        free = (owner < 0) & (layers[i][..., 3] >= OWN_ALPHA)
        owner[free] = i
    return owner


def sharpen_alpha(a: np.ndarray, gain: float) -> np.ndarray:
    return np.clip((a - 0.5) * gain + 0.5, 0, 1)


def process(lo_layers, master: np.ndarray, soft_names: set[str]):
    H, W = master.shape[:2]
    size = (W, H)
    m = master.astype(np.float32) / 255
    owner_lo = ownership([img for _, img in lo_layers])
    owner = cv2.resize(owner_lo, size, interpolation=cv2.INTER_NEAREST)
    # 擁有區往內縮 1px（4K），只有確定屬於該層的像素才換成母圖顏色
    out, stats = [], []
    for i, (name, lo) in enumerate(lo_layers):
        up = upscale_rgba(lo, size)
        mine = owner == i
        core = cv2.erode(mine.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        soft = name in soft_names
        a = up[..., 3] if soft else sharpen_alpha(up[..., 3], SHARPEN_GAIN)
        # 外輪廓：擁有區內 alpha 以母圖為準（母圖背景透明）
        if not soft:
            a = np.where(core, m[..., 3], a)
        rgb = up[..., :3].copy()
        rgb[core] = m[..., :3][core]
        res = np.concatenate([rgb, a[..., None]], axis=-1)
        res = (res * 255 + 0.5).astype(np.uint8)
        res[res[..., 3] == 0] = 0
        out.append((name, res))
        vis = int(core.sum())
        stats.append({"name": name, "soft": soft, "visible_px": vis,
                      "alpha_px": int((res[..., 3] > 0).sum())})
    return out, stats


def composite(layers: list[np.ndarray]) -> np.ndarray:
    acc = np.zeros(layers[0].shape[:2] + (4,), np.float32)
    for img in layers:
        f = img.astype(np.float32) / 255
        a = f[..., 3:]
        acc[..., :3] = f[..., :3] * a + acc[..., :3] * (1 - a)
        acc[..., 3:] = a + acc[..., 3:] * (1 - a)
    return acc


def psnr_visible(comp: np.ndarray, master: np.ndarray) -> float:
    m = master.astype(np.float32) / 255
    vis = m[..., 3] > 0.99
    if not vis.any():
        return float("nan")
    err = ((comp[..., :3][vis] - m[..., :3][vis]) ** 2).mean()
    return float(10 * np.log10(1 / max(err, 1e-10)))


def write_psd(path: Path, size, layers):
    from psd_tools import PSDImage
    psd = PSDImage.new(mode="RGBA", size=size, depth=8)
    for name, img in layers:
        im = Image.fromarray(img)
        box = im.getbbox()
        if box is None:
            continue
        psd.create_pixel_layer(im.crop(box), name=name, top=box[1], left=box[0], opacity=255)
    psd.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("psd", type=Path)
    ap.add_argument("master", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--soft", default="", help="額外視為柔邊的層名，逗號分隔")
    a = ap.parse_args(argv)

    lo_size, lo_layers = read_psd(a.psd)
    if not lo_layers:
        sys.exit("PSD 沒有可用的圖層")
    master = np.array(Image.open(a.master).convert("RGBA"))
    H, W = master.shape[:2]
    if abs(lo_size[0] / lo_size[1] - W / H) > 0.01:
        sys.exit(f"長寬比不同：PSD {lo_size}，母圖 {W}x{H}")
    extra = {s.strip() for s in a.soft.split(",") if s.strip()}
    soft = {n for n, _ in lo_layers if SOFT_HINT.search(n) or n.upper().endswith("_SEMI")} | extra

    layers, stats = process(lo_layers, master, soft)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "layers").mkdir(exist_ok=True)
    for i, (name, img) in enumerate(layers):
        Image.fromarray(img).save(a.out / "layers" / f"{i:02d}_{name}.png")
    comp = composite([img for _, img in layers])
    Image.fromarray((comp * 255 + 0.5).astype(np.uint8)).save(a.out / "preview.png")
    write_psd(a.out / (a.psd.stem + "_4k.psd"), (W, H), layers)

    report = {"source_psd": str(a.psd), "source_size": lo_size, "master_size": [W, H],
              "scale": W / lo_size[0], "psnr_visible_db": round(psnr_visible(comp, master), 2),
              "layers": stats}
    (a.out / "upscale_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"{len(layers)} 層 → {W}x{H}，可見區 PSNR {report['psnr_visible_db']} dB，輸出 {a.out}")


if __name__ == "__main__":
    main()
