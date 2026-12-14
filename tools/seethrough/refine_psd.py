"""整理 See-through 拆出的 PSD：補臉、拆出衣領後片、分左右、改成合規名稱、清雜點。

See-through 的頭部階段常拆不出戴眼鏡角色的 face（整層是空的）。身體階段產生的 head.png
已經去掉頭髮並補好頭皮，拿它再跑一次頭部階段就能得到完整的臉。

topwear 也包含衣領內側的後片，會擋在脖子前面；這裡把它拆成 topwear_back，放到脖子後面。

輸入（run_seethrough.ps1 的輸出）：<輸出資料夾>/<名稱>.psd 和 <輸出資料夾>/<名稱>/ 裡的 head.png、src_img.png
輸出：<輸出資料夾>/<名稱>_refined.psd 和 <名稱>_refined.png（合成預覽）；原本的 PSD 不會被覆寫。

用法（用 see-through 的 .venv 執行，工作目錄必須是 see-through 的根目錄）：
    python refine_psd.py <輸出資料夾>/<名稱>.psd [--force-face] [--seed 42]

左右以角色為準：畫面右側是 _L，畫面左側是 _R。只適用正面姿勢（以頭部中線分左右）。
半透明像素（柔邊、鏡片、睫毛）保留模型原本的輸出，不修改 alpha。
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from clean_specks import clean  # noqa: E402

HEAD_TAGS = ["headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash", "eyewear",
             "ears", "earwear", "nose", "mouth"]
SPLIT_LR = {"handwear", "ears", "eyewhite", "irides", "eyelash", "eyebrow"}
# 頭部由下到上的順序。See-through 依深度中位數排序，會把眼白疊在虹膜上、嘴巴疊在脖子下。
HEAD_ORDER = ["ears", "earwear", "face", "mouth", "nose", "eyewhite", "irides", "eyelash",
              "eyebrow", "eyewear", "front_hair", "headwear"]
BOTTOM = ["back_hair", "topwear_back"]
ALPHA_MIN = 15          # 找 head 範圍時忽略的微弱 alpha（和 See-through 相同）
HEAD_MARGIN = 20        # head 裁切時四周留白
COLLAR_TOL = 45          # 衣領後片的顏色容差（RGB 差總和）
FACE_MIN_RATIO = 0.3    # 補出的臉至少要有 head 面積的 30%，否則視為失敗


def head_bbox(head: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(head[..., 3] > ALPHA_MIN)
    if len(xs) == 0:
        sys.exit("head.png 是空的，無法補臉")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def resize_rgba(img: np.ndarray, size: int) -> np.ndarray:
    """先乘上 alpha 再縮放，避免透明像素的顏色滲進邊緣。"""
    f = img.astype(np.float32)
    a = f[..., 3:] / 255
    f = np.concatenate([f[..., :3] * a, f[..., 3:]], axis=-1)
    f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
    a = f[..., 3:] / 255
    rgb = np.divide(f[..., :3], a, out=np.zeros_like(f[..., :3]), where=a > 0)
    return np.clip(np.concatenate([rgb, f[..., 3:]], axis=-1).round(), 0, 255).astype(np.uint8)


def generate_face(head: np.ndarray, seed: int, resolution: int) -> np.ndarray:
    """對 head 再跑一次頭部階段，傳回和 head 同畫布的 face。"""
    import torch
    root = Path.cwd()
    if not (root / "inference/scripts/inference_psd_quantized.py").is_file():
        sys.exit("請在 see-through 根目錄執行")
    sys.path.insert(0, str(root / "inference/scripts"))
    sys.path.insert(0, str(root / "inference"))
    import run_quantized  # noqa: F401  套用 4-bit 權重修正
    import inference_psd_quantized as q

    x1, y1, x2, y2 = head_bbox(head)
    side = max(x2 - x1, y2 - y1) + 2 * HEAD_MARGIN
    ox, oy = (x1 + x2 - side) // 2, (y1 + y2 - side) // 2
    square = Image.fromarray(head).crop((ox, oy, ox + side, oy + side))
    page = q.smart_resize(np.array(square), (resolution, resolution))

    pipe = q.build_layerdiff_pipeline(argparse.Namespace(
        quant_mode="nf4", cpu_offload=False, group_offload=True,
        repo_id_layerdiff="24yearsold/seethroughv0.0.2_layerdiff3d_nf4"))
    rng = torch.Generator(device=pipe.unet.device).manual_seed(seed)
    images = pipe(strength=1.0, num_inference_steps=30, batch_size=1, generator=rng,
                  guidance_scale=1.0, prompt=HEAD_TAGS, negative_prompt="",
                  fullpage=page, group_index=1).images
    face = resize_rgba(np.asarray(images[HEAD_TAGS.index("face")]), side)

    canvas = Image.new("RGBA", (head.shape[1], head.shape[0]), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(face), (ox, oy))
    return np.array(canvas)


def split_lr(img: np.ndarray, mid: float) -> dict[str, np.ndarray]:
    """依連通塊中心分左右；同一塊明顯跨過中線時，直接從中線切開。"""
    n, labels, st, cen = cv2.connectedComponentsWithStats((img[..., 3] > 0).astype(np.uint8),
                                                          connectivity=8)
    right_half = np.arange(img.shape[1])[None, :] >= mid
    to_left = np.zeros(img.shape[:2], bool)     # 角色左側＝畫面右側
    for i in range(1, n):
        m = labels == i
        share = float((m & right_half).sum()) / st[i, cv2.CC_STAT_AREA]
        if 0.1 < share < 0.9:
            to_left |= m & right_half
        elif cen[i][0] >= mid:
            to_left |= m
    out = {}
    for side, keep in (("L", to_left), ("R", ~to_left)):
        part = img.copy()
        part[~keep] = 0
        out[side] = part
    return out


def split_collar_back(top: np.ndarray, neck: np.ndarray, src: np.ndarray):
    """topwear 和 neck 重疊、但原圖在那裡看到的是脖子 → 衣領後片。傳回 (前片, 後片)；沒有就傳回 None。"""
    def dist(a, b):
        return np.abs(a[..., :3].astype(int) - b[..., :3].astype(int)).sum(-1)

    both = (top[..., 3] > ALPHA_MIN) & (neck[..., 3] > ALPHA_MIN)
    seed = (both & (dist(src, neck) < dist(src, top))).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, st, _ = cv2.connectedComponentsWithStats(seed, connectivity=4)
    if n < 2:
        return None
    big = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    if st[big, cv2.CC_STAT_AREA] < 0.05 * (neck[..., 3] > ALPHA_MIN).sum():
        return None
    core = labels == big
    # 往外長到同色且相連的區域，把脖子兩側露出的後片也帶走
    color = np.median(top[core][:, :3], axis=0)
    similar = (top[..., 3] > ALPHA_MIN) & (np.abs(top[..., :3] - color).sum(-1) < COLLAR_TOL)
    ys, xs = np.nonzero(core)
    near = np.zeros_like(core)
    near[max(ys.min() - 15, 0):ys.max() + 15, max(xs.min() - 15, 0):xs.max() + 15] = True
    _, labels = cv2.connectedComponents((core | (similar & near)).astype(np.uint8), connectivity=4)
    back = labels == labels[ys[0], xs[0]]
    front_img, back_img = top.copy(), top.copy()
    front_img[back] = 0
    back_img[~back] = 0
    return front_img, back_img


def read_layers(psd_path: Path) -> tuple[tuple[int, int], dict[str, np.ndarray]]:
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    layers = {}
    for lyr in psd:                             # 由下到上
        canvas = Image.new("RGBA", psd.size, (0, 0, 0, 0))
        canvas.paste(lyr.topil().convert("RGBA"), (lyr.left, lyr.top))
        layers[lyr.name.rstrip("\x00").strip().lower().replace(" ", "_")] = np.array(canvas)
    return psd.size, layers


def order_names(names: list[str]) -> list[str]:
    body = [n for n in names if n not in BOTTOM and n not in HEAD_ORDER]
    return [n for n in BOTTOM if n in names] + body + [n for n in HEAD_ORDER if n in names]


def write_psd(path: Path, size: tuple[int, int], layers: list[tuple[str, np.ndarray]]):
    from psd_tools import PSDImage
    psd = PSDImage.new(mode="RGBA", size=size, depth=8)
    preview = Image.new("RGBA", size, (0, 0, 0, 0))
    for name, img in layers:
        im = Image.fromarray(img)
        box = im.getchannel("A").getbbox()
        psd.create_pixel_layer(im.crop(box), name=name, top=box[1], left=box[0], opacity=255)
        preview.alpha_composite(im)
    psd.save(path)
    preview.save(path.with_suffix(".png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("psd", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--force-face", action="store_true", help="重新產生臉，不用上次的結果")
    a = ap.parse_args()

    psd_path = a.psd.resolve()
    parts_dir = psd_path.with_suffix("")
    head = np.array(Image.open(parts_dir / "head.png").convert("RGBA"))
    size, layers = read_layers(psd_path)
    if (head.shape[1], head.shape[0]) != tuple(size):
        sys.exit(f"head.png 尺寸 {head.shape[1]}x{head.shape[0]} 和 PSD 畫布 {size} 不同")

    if "face" in layers:
        print("PSD 已經有 face，不重新產生")
    else:
        cache = parts_dir / "face_refined.png"
        if cache.exists() and not a.force_face:
            print(f"使用上次產生的臉：{cache}")
            face = np.array(Image.open(cache).convert("RGBA"))
        else:
            face = generate_face(head, a.seed, a.resolution)
            Image.fromarray(face).save(cache)
        ratio = (face[..., 3] > ALPHA_MIN).sum() / (head[..., 3] > ALPHA_MIN).sum()
        print(f"補臉：面積是 head 的 {ratio:.0%}")
        if ratio < FACE_MIN_RATIO:
            sys.exit("補出的臉太小或是空的，請換 --seed 並加 --force-face 再試")
        layers["face"] = face

    if "topwear" in layers and "neck" in layers:
        src = np.array(Image.open(parts_dir / "src_img.png").convert("RGBA"))
        parts = split_collar_back(layers["topwear"], layers["neck"], src)
        if parts:
            layers["topwear"], layers["topwear_back"] = parts
            print(f"拆出 topwear_back：{int((parts[1][..., 3] > 0).sum())} px")

    x1, _, x2, _ = head_bbox(head)
    mid = (x1 + x2) / 2
    result = []
    for name in order_names(list(layers)):
        sides = ({f"{name}_{s}": p for s, p in split_lr(layers[name], mid).items()}
                 if name in SPLIT_LR else {name: layers[name]})
        for out_name, img in sides.items():
            if not img[..., 3].any():
                print(f"略過空圖層 {out_name}")
                continue
            img, dropped = clean(img)
            if dropped:
                print(f"{out_name}：清掉 {dropped} 個雜點")
            result.append((out_name, img))

    out = psd_path.with_name(psd_path.stem + "_refined.psd")
    write_psd(out, size, result)
    print(f"{len(result)} 層，已存到 {out}")


if __name__ == "__main__":
    main()
