"""把低解析度的拆件 PSD（例如 See-through 1024px 輸出）放大成母圖解析度的圖層。

See-through 只能在低解析度跑，但它給的是「哪個像素屬於哪個部件」和被遮住部分的補畫。
這支工具把每一層放大到 4K 母圖的大小，然後：

- 看得見的地方：由上往下處理，用母圖扣掉上方圖層後反推本層顏色，所有圖層疊回去等於母圖，
  細節是 4K 的。
- 被別層擋住的地方（See-through 補畫的部分）：保留放大後的補畫顏色。
- 外輪廓（母圖本身是透明背景）：alpha 取母圖的 alpha，邊緣跟母圖一樣乾淨。
- 部件之間的內部邊界：放大後的 alpha 會變糊，用銳化曲線收回到約 1px 的過渡。
  名稱含 lens / blush / shadow / highlight 等柔邊部件，或結尾 _SEMI，不銳化。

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

# 眼鏡框、睫毛在這種畫風是實心線條，照一般圖層銳化；真正柔邊的才列在這裡
SOFT_HINT = re.compile(r"lens|blush|cheek|shadow|highlight|glow|tear", re.I)
SHARPEN_GAIN = 4.0   # 內部邊界銳化倍率：放大 4 倍後的糊邊約收回 1px
MAX_UNMIX_COVER = 0.5      # 上層覆蓋超過一半時，扣除誤差太大，改用放大的補畫顏色
SOLID_ALPHA = 0.98         # 本層 alpha 至少這麼高，才用母圖反推顏色（邊緣 1px 維持補畫顏色）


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


def letterbox(lo_size, hi_size) -> tuple[int, int, int, int]:
    """母圖等比縮進 lo_size 畫布並置中時，內容所在的範圍 (x1, y1, x2, y2)。"""
    s = min(lo_size[0] / hi_size[0], lo_size[1] / hi_size[1])
    w, h = round(hi_size[0] * s), round(hi_size[1] * s)
    x1, y1 = (lo_size[0] - w) // 2, (lo_size[1] - h) // 2
    return x1, y1, x1 + w, y1 + h


def sharpen_alpha(a: np.ndarray, gain: float) -> np.ndarray:
    return np.clip((a - 0.5) * gain + 0.5, 0, 1)


def below_composite(lo_layers: list[np.ndarray]) -> list[np.ndarray]:
    """低解析度下，每層「下方所有圖層」合成後的顏色（非 premultiplied，float32 0..1）。"""
    acc = np.zeros(lo_layers[0].shape[:2] + (3,), np.float32)
    res = []
    for img in lo_layers:
        res.append(acc.copy())
        f = img.astype(np.float32) / 255
        acc = f[..., :3] * f[..., 3:] + acc * (1 - f[..., 3:])
    return res


def process(lo_layers, master: np.ndarray, soft_names: set[str]):
    """由上往下處理。上方圖層的 4K 結果先定下來，本層看得見的地方就能精確反推：
    母圖 = 上方合成(premultiplied) + (1 − 上方α) × 本層  →  本層 = (母圖 − 上方) / (1 − 上方α)
    這樣所有圖層疊回去會等於母圖。上方遮住一半以上的地方反推誤差太大，改用放大的補畫顏色。"""
    H, W = master.shape[:2]
    size = (W, H)
    m = master.astype(np.float32) / 255
    above = np.zeros((H, W, 4), np.float32)        # 已處理（上方）圖層的 premultiplied 合成
    belows = below_composite([img for _, img in lo_layers])
    edge = m[..., 3] < 0.999                       # 母圖外輪廓的反鋸齒帶
    out, stats = [None] * len(lo_layers), [None] * len(lo_layers)
    for i in range(len(lo_layers) - 1, -1, -1):
        name, lo = lo_layers[i]
        up = upscale_rgba(lo, size)
        soft = name in soft_names
        a = up[..., 3].copy() if soft else sharpen_alpha(up[..., 3], SHARPEN_GAIN)
        # 任何圖層都不能超出母圖輪廓；輪廓上的反鋸齒直接用母圖 alpha
        a[edge] = np.where(a[edge] > 0.5, m[..., 3][edge], np.minimum(a[edge], m[..., 3][edge]))
        cover = above[..., 3]
        exact = (a >= SOLID_ALPHA) & (cover < MAX_UNMIX_COVER)
        rgb = up[..., :3]
        seen = (m[..., :3] - above[..., :3]) / np.maximum(1 - cover, 1e-3)[..., None]
        rgb[exact] = np.clip(seen[exact], 0, 1)
        # 邊緣（α 0.5～0.98）：下方圖層還沒處理，先用低解析度的下方合成估計，再反推本層顏色。
        # α 低於 0.5 的部分不用管，下方圖層之後會把誤差補回來
        ramp = (a >= 0.5) & (a < SOLID_ALPHA) & (cover < MAX_UNMIX_COVER)
        if ramp.any():
            below = cv2.resize(belows[i], size, interpolation=cv2.INTER_LINEAR)[ramp]
            ar = a[ramp][:, None]
            rgb[ramp] = np.clip((seen[ramp] - (1 - ar) * below[:, :3]) / ar, 0, 1)
        res = np.concatenate([rgb, a[..., None]], axis=-1)
        res = (res * 255 + 0.5).astype(np.uint8)
        res[res[..., 3] == 0] = 0
        out[i] = (name, res)
        f = res.astype(np.float32) / 255
        fa = f[..., 3:]
        above += np.concatenate([f[..., :3] * fa, fa], axis=-1) * (1 - above[..., 3:])
        stats[i] = {"name": name, "soft": soft, "exact_px": int(exact.sum()),
                    "alpha_px": int((res[..., 3] > 0).sum())}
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


def write_psd(path: Path, size, layers, merged: np.ndarray):
    """寫出分層 PSD。合成圖（看圖軟體的縮圖、Cubism 匯入預覽）也一起寫入並用 RLE 壓縮，
    psd-tools 預設會存成未壓縮的空白圖，4K 會多出 65 MB。"""
    from psd_tools import PSDImage
    from psd_tools.constants import Compression
    psd = PSDImage.new(mode="RGBA", size=size, depth=8)
    for name, img in layers:
        im = Image.fromarray(img)
        box = im.getbbox()
        if box is None:
            continue
        psd.create_pixel_layer(im.crop(box), name=name, top=box[1], left=box[0], opacity=255)
    rec = psd._record
    rec.image_data.compression = Compression.RLE
    chans = [np.ascontiguousarray(merged[..., c]).tobytes() for c in range(rec.header.channels)]
    rec.image_data.set_data(chans, rec.header)
    psd.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("psd", type=Path)
    ap.add_argument("master", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--soft", default="", help="額外視為柔邊的層名，逗號分隔")
    ap.add_argument("--clear-below", default="", metavar="層名=值,...",
                    help="把指定圖層 alpha 低於此值（0..255）的像素清掉，例如 eyewear=90："
                         "See-through 常替眼鏡加一層母圖沒有的淡白鏡片，會讓底下的眼睛變霧")
    a = ap.parse_args(argv)

    lo_size, lo_layers = read_psd(a.psd)
    if not lo_layers:
        sys.exit("PSD 沒有可用的圖層")
    for item in filter(None, (x.strip() for x in a.clear_below.split(","))):
        name, _, val = item.partition("=")
        hit = [img for n, img in lo_layers if n == name]
        if not hit:
            sys.exit(f"--clear-below 找不到圖層 {name}")
        for img in hit:
            img[img[..., 3] < int(val)] = 0
    master = np.array(Image.open(a.master).convert("RGBA"))
    H, W = master.shape[:2]
    if abs(lo_size[0] / lo_size[1] - W / H) > 0.01:
        # See-through 會把圖置中縮進正方形畫布（上下或左右留白），先把內容區切回來
        box = letterbox(lo_size, (W, H))
        print(f"長寬比不同：PSD {lo_size}，母圖 {W}x{H}，視為置中留白，取內容區 {box}")
        lo_layers = [(n, img[box[1]:box[3], box[0]:box[2]]) for n, img in lo_layers]
        lo_size = (box[2] - box[0], box[3] - box[1])
    extra = {s.strip() for s in a.soft.split(",") if s.strip()}
    soft = {n for n, _ in lo_layers if SOFT_HINT.search(n) or n.upper().endswith("_SEMI")} | extra

    layers, stats = process(lo_layers, master, soft)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "layers").mkdir(exist_ok=True)
    for i, (name, img) in enumerate(layers):
        Image.fromarray(img).save(a.out / "layers" / f"{i:02d}_{name}.png")
    comp = composite([img for _, img in layers])
    merged = (comp * 255 + 0.5).astype(np.uint8)
    Image.fromarray(merged).save(a.out / "preview.png")
    write_psd(a.out / (a.psd.stem + "_4k.psd"), (W, H), layers, merged)

    report = {"source_psd": str(a.psd), "source_size": lo_size, "master_size": [W, H],
              "scale": W / lo_size[0], "psnr_visible_db": round(psnr_visible(comp, master), 2),
              "layers": stats}
    (a.out / "upscale_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"{len(layers)} 層 → {W}x{H}，可見區 PSNR {report['psnr_visible_db']} dB，輸出 {a.out}")


if __name__ == "__main__":
    main()
