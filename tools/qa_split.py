#!/usr/bin/env python3
"""拆件自動驗收（Split QA）。

檢查一份分層 PSD（或一個放滿透明 PNG 的資料夾）是否符合 docs/split-checklist.md
裡標 🤖 的項目，輸出 Markdown／JSON 報告與每層的高對比預覽圖。

用法：
    python tools/qa_split.py <model.psd | png資料夾> [-o 輸出資料夾] [--parts 部件表.md]

--parts：對照部件表（Markdown）檢查「部件齊全」與「剪裁遮罩」，防止拆件或綁定時漏步驟。
  部件表裡表頭含「名稱」的表格，每列的第一個 `反引號名稱` 算一個必備部件；
  表頭含「被剪裁」的表格，每列寫 `被剪裁部件` 與 `遮罩部件`（例如虹膜要剪裁在眼白裡）。

結束碼：0 = 全部通過（可以有 WARN），1 = 有 FAIL，2 = 輸入讀不到。
相依：psd-tools、numpy、opencv-python-headless、Pillow
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---- 規則門檻（對應 split-checklist.md）---------------------------------
MIN_LONG_EDGE = 3000            # §1 畫布長邊
MAX_NAME_LEN = 28               # §3 膠水名 64 字元限制 → (64-8)/2
MAX_GROUP_CHILDREN = 15         # §3 每組圖層數
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
SPECIAL_PREFIXES = ("REF_", "MASK_", "INV_MASK_")
ALLOWED_BLEND = {"normal", "linear_dodge", "multiply", "pass_through"}  # Add = linear_dodge
SIDE_SHORT = re.compile(r"_(L|R|M)(?=$|_|\d)")
SIDE_LONG = re.compile(r"_(Left|Right|Middle|left|right|middle)(?=$|_|\d)")
NUM_AT_END_AFTER_SIDE = re.compile(r"_(L|R|M)\d+$")
# §4／§6 像素檢查
SEMI_LO, SEMI_HI = 8, 247       # 視為「半透明」的 alpha 範圍
EDGE_BAND_PX = 2                # 輪廓內幾 px 算邊緣（允許抗鋸齒）
INTERIOR_SEMI_WARN = 0.002      # 內部半透明像素比例 > 0.2% → WARN
INTERIOR_SEMI_FAIL = 0.02       # > 2% → FAIL
FRINGE_WIDTH_WARN = 2.5         # 半透明邊平均寬度（px）超過 → 毛邊；正常抗鋸齒約 1px
SEMI_OK_SUFFIX = ("_ADD", "_MTP", "_SEMI")  # 本來就半透明的部件，用這些後綴豁免內部檢查
SEMI_HINT = re.compile(r"blush|shadow|highlight|glow|cheek|tear|glass", re.I)  # 常見半透明部件：FAIL 降為 WARN
SPECK_MAX_RATIO = 0.002         # 小於主體 0.2% 的孤立碎塊算雜點
# §2 部件齊全／剪裁遮罩
CLIP_MIN_INSIDE = 0.3           # 被剪裁部件至少 30% 像素落在遮罩內，否則剪裁後幾乎看不到


@dataclass
class Issue:
    level: str   # FAIL | WARN
    code: str
    msg: str


@dataclass
class LayerReport:
    path: str
    name: str
    kind: str                      # pixel | group | special
    bbox: tuple | None = None
    blend: str = "normal"
    issues: list[Issue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, level, code, msg):
        self.issues.append(Issue(level, code, msg))


# ---- 讀檔 ------------------------------------------------------------------
def load_psd(path: Path):
    from psd_tools import PSDImage
    psd = PSDImage.open(path)
    info = {
        "source": str(path),
        "width": psd.width,
        "height": psd.height,
        "color_mode": getattr(psd.color_mode, "name", str(psd.color_mode)),
        "depth": psd.depth,
    }
    layers = []

    def walk(group, prefix):
        for lyr in group:
            name = lyr.name.rstrip("\x00").strip("\u0000")  # Photoshop Unicode 名稱常帶結尾 NUL
            p = f"{prefix}/{name}" if prefix else name
            blend = str(lyr.blend_mode).split(".")[-1].lower()
            if lyr.is_group():
                layers.append(("group", p, name, None, None, blend, len(list(lyr))))
                walk(lyr, p)
            else:
                arr = None
                try:
                    img = lyr.topil()
                    if img is not None:
                        arr = np.array(img.convert("RGBA"))
                except Exception as e:  # 調整圖層、文字圖層等
                    arr = e
                layers.append(("pixel", p, name, lyr.bbox, arr, blend, None))

    walk(psd, "")
    return info, layers


def load_png_dir(path: Path):
    files = sorted(path.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"{path} 裡沒有 PNG")
    first = Image.open(files[0])
    info = {"source": str(path), "width": first.width, "height": first.height,
            "color_mode": "RGB", "depth": 8}
    layers = []
    for f in files:
        img = Image.open(f)
        if img.mode != "RGBA":
            arr = np.array(img.convert("RGBA"))
            mode_note = img.mode
        else:
            arr = np.array(img)
            mode_note = None
        layers.append(("pixel", f.name, f.stem, (0, 0, img.width, img.height), arr, "normal",
                       mode_note))
        info["width"] = max(info["width"], img.width)
        info["height"] = max(info["height"], img.height)
    return info, layers


# ---- 檢查 ------------------------------------------------------------------
def check_file(info) -> list[Issue]:
    out = []
    if info["color_mode"].upper() not in ("RGB",):
        out.append(Issue("FAIL", "color_mode", f"色彩模式是 {info['color_mode']}，需要 RGB（sRGB）"))
    if info["depth"] != 8:
        out.append(Issue("FAIL", "depth", f"位元深度是 {info['depth']}，需要 8 bit/channel"))
    long_edge = max(info["width"], info["height"])
    if long_edge < MIN_LONG_EDGE:
        out.append(Issue("WARN", "canvas", f"畫布長邊 {long_edge}px，建議 ≥ {MIN_LONG_EDGE}px"))
    return out


def check_name(rep: LayerReport):
    n = rep.name
    if not NAME_RE.match(n):
        rep.add("FAIL", "name_chars", "名稱只能用英文字母、數字、底線，且要以字母開頭")
    if len(n) > MAX_NAME_LEN:
        rep.add("FAIL", "name_len", f"名稱 {len(n)} 字元，超過 {MAX_NAME_LEN}")
    if re.fullmatch(r"(layer|part|圖層|图层)\s*_?\d*", n, re.I):
        rep.add("FAIL", "name_vague", "名稱沒有描述部件（像 layer3、part2）")
    if NUM_AT_END_AFTER_SIDE.search(n):
        rep.add("WARN", "name_number_pos", "編號建議放在方位前：HairBang1_L，而不是 HairBang_L1")


def check_pixels(rep: LayerReport, arr: np.ndarray):
    a = arr[..., 3]
    opaque_any = a > 0
    area = int(opaque_any.sum())
    rep.stats["area_px"] = area
    if area == 0:
        rep.add("FAIL", "empty", "圖層是空的（沒有任何像素）")
        return

    # 孤立雜點：alpha>0 的連通塊裡，比主體小很多的
    n, labels, cc, _ = cv2.connectedComponentsWithStats(opaque_any.astype(np.uint8), connectivity=8)
    sizes = cc[1:, cv2.CC_STAT_AREA]
    main = int(sizes.max())
    specks = [int(s) for s in sizes if s < main * SPECK_MAX_RATIO]
    rep.stats["components"] = int(n - 1)
    rep.stats["specks"] = len(specks)
    if specks:
        rep.add("FAIL" if len(specks) > 5 else "WARN", "specks",
                f"有 {len(specks)} 個孤立雜點（共 {sum(specks)} px），拆件時沒擦乾淨")

    # 內部半透明 vs 邊緣毛邊
    solid = (a > SEMI_LO).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_BAND_PX + 1,) * 2)
    interior = cv2.erode(solid, k).astype(bool)
    band = solid.astype(bool) & ~interior
    semi = (a > SEMI_LO) & (a < SEMI_HI)
    int_ratio = float((semi & interior).sum()) / max(int(interior.sum()), 1)
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    fringe_w = float((semi & ~interior).sum()) / max(perimeter, 1.0)
    rep.stats["interior_semi_ratio"] = round(int_ratio, 5)
    rep.stats["fringe_width_px"] = round(fringe_w, 2)
    if rep.name.endswith(SEMI_OK_SUFFIX):
        pass
    elif int_ratio > INTERIOR_SEMI_FAIL:
        rep.add("WARN" if SEMI_HINT.search(rep.name) else "FAIL", "interior_semi", f"內部有 {int_ratio:.1%} 半透明像素（漏色或補畫不實）；"
                "若此部件本來就半透明（例如透明眉、陰影），請在名稱加 _ADD／_MTP／_SEMI 後綴豁免")
    elif int_ratio > INTERIOR_SEMI_WARN:
        rep.add("WARN", "interior_semi", f"內部有 {int_ratio:.2%} 半透明像素，請確認")
    # 太細的部件（眉毛、睫毛）整個都是邊緣，略過毛邊判定
    if interior.sum() > band.sum() and fringe_w > FRINGE_WIDTH_WARN:
        rep.add("WARN", "fringe", f"半透明邊平均寬 {fringe_w:.1f}px（正常約 1px），可能有毛邊")


def check_side_consistency(reports: list[LayerReport]) -> list[Issue]:
    short = [r.name for r in reports if SIDE_SHORT.search(r.name)]
    long_ = [r.name for r in reports if SIDE_LONG.search(r.name)]
    if short and long_:
        return [Issue("FAIL", "side_mixed",
                      f"方位後綴混用：{len(short)} 個用 _L/_R/_M，{len(long_)} 個用 _Left/_Right，"
                      f"例如 {long_[:3]}")]
    return []


def check_pairs(reports: list[LayerReport]):
    """有 _L 就該有 _R（反之亦然）。刻意只做單邊的部件（例如右手手勢）會是 WARN，確認後可忽略。"""
    names = {r.name for r in reports}
    swap = {"L": "R", "R": "L"}
    for r in reports:
        m = re.search(r"_(L|R)(?=$|_|\d)", r.name)
        if not m:
            continue
        twin = r.name[:m.start(1)] + swap[m.group(1)] + r.name[m.end(1):]
        if twin not in names:
            r.add("WARN", "pair_missing", f"找不到對側部件 `{twin}`；若刻意只做單邊請忽略")


def parse_parts(md_path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """從部件表 Markdown 讀出必備部件名稱與剪裁關係。"""
    parts, clips = [], []
    mode = None
    for line in md_path.read_text("utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            mode = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if mode is None:
            if any("被剪裁" in c for c in cells):
                mode = "clip"
            elif any("名稱" in c for c in cells):
                mode = "parts"
            else:
                mode = "skip"
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        ticks = re.findall(r"`([A-Za-z][A-Za-z0-9_]*)`", line)
        if mode == "parts" and ticks:
            parts.append(ticks[0])
        elif mode == "clip" and len(ticks) >= 2:
            clips.append((ticks[0], ticks[1]))
    return list(dict.fromkeys(parts)), clips


def check_parts(reports: list[LayerReport], parts: list[str], clips: list[tuple[str, str]]) -> tuple[list[Issue], dict]:
    import difflib
    pix = {r.name: r for r in reports if r.kind != "group"}
    issues: list[Issue] = []
    lower = {n.lower(): n for n in pix}
    missing = [p for p in parts if p not in pix]
    for p in missing:
        near = lower.get(p.lower()) or next(iter(difflib.get_close_matches(p, list(pix), 1, 0.75)), None)
        hint = f"（有名稱相近的 `{near}`，是不是要改名？）" if near else ""
        issues.append(Issue("FAIL", "part_missing", f"部件表有 `{p}`，PSD 裡沒有{hint}"))
    extra = [n for n, r in pix.items() if parts and n not in parts and r.kind != "special"]
    for n in extra:
        issues.append(Issue("WARN", "part_extra", f"`{n}` 不在部件表裡，確認是新增部件還是要刪掉"))

    clip_rows = []
    for child, mask in clips:
        row = {"child": child, "mask": mask, "inside": None, "status": "OK"}
        if child not in pix or mask not in pix:
            row["status"] = "缺圖層"
            issues.append(Issue("FAIL", "clip_missing",
                                f"剪裁關係 `{child}` → `{mask}` 缺圖層：{[n for n in (child, mask) if n not in pix]}"))
        else:
            ca, ma = getattr(pix[child], "_arr", None), getattr(pix[mask], "_arr", None)
            if isinstance(ca, np.ndarray) and isinstance(ma, np.ndarray) and ca.shape == ma.shape:
                c = ca[..., 3] > SEMI_LO
                inside = float((c & (ma[..., 3] > SEMI_LO)).sum()) / max(int(c.sum()), 1)
                row["inside"] = round(inside, 3)
                if inside < CLIP_MIN_INSIDE:
                    row["status"] = "位置不對"
                    issues.append(Issue("FAIL", "clip_outside",
                                        f"`{child}` 只有 {inside:.0%} 落在遮罩 `{mask}` 裡，剪裁後幾乎看不到，檢查位置或遮罩"))
        clip_rows.append(row)
    summary = {"parts_total": len(parts), "missing": missing, "extra": extra, "clips": clip_rows}
    return issues, summary


def run(src: Path, outdir: Path, parts_md: Path | None = None) -> int:
    try:
        info, raw = load_psd(src) if src.suffix.lower() == ".psd" else load_png_dir(src)
    except Exception as e:
        print(f"讀不到輸入：{e}", file=sys.stderr)
        return 2

    file_issues = check_file(info)
    reports: list[LayerReport] = []
    for kind, path, name, bbox, arr, blend, extra in raw:
        special = name.startswith(SPECIAL_PREFIXES) or name in ("REF", "MASK")
        rep = LayerReport(path=path, name=name, kind="special" if special else kind,
                          bbox=tuple(bbox) if bbox else None, blend=blend)
        check_name(rep)
        if blend not in ALLOWED_BLEND:
            rep.add("FAIL", "blend", f"混合模式 {blend} 不支援，只能用 Normal／Add／Multiply，其他請合併")
        if kind == "group" and extra and extra >= MAX_GROUP_CHILDREN:
            rep.add("WARN", "group_size", f"群組內有 {extra} 個圖層，建議 < {MAX_GROUP_CHILDREN}")
        if kind == "pixel":
            if isinstance(arr, Exception) or arr is None:
                rep.add("FAIL", "not_raster", "不是點陣圖層（調整圖層／文字／智慧物件），請合併或點陣化")
            else:
                if isinstance(extra, str):
                    rep.add("FAIL", "no_alpha", f"PNG 模式是 {extra}，沒有 Alpha 通道")
                if not special:
                    check_pixels(rep, arr)
                rep._arr = arr  # 給預覽用
        reports.append(rep)

    names = Counter(r.name for r in reports if r.kind != "group")
    for r in reports:
        if r.kind != "group" and names[r.name] > 1:
            r.add("FAIL", "name_dup", f"名稱重複 {names[r.name]} 次")
    file_issues += check_side_consistency([r for r in reports if r.kind != "group"])
    check_pairs([r for r in reports if r.kind != "group"])
    parts_summary = None
    if parts_md:
        parts, clips = parse_parts(parts_md)
        pi, parts_summary = check_parts(reports, parts, clips)
        parts_summary["source"] = str(parts_md)
        file_issues += pi

    outdir.mkdir(parents=True, exist_ok=True)
    write_previews(reports, outdir)
    n_fail = write_reports(info, file_issues, reports, outdir, parts_summary)
    return 1 if n_fail else 0


# ---- 輸出 ------------------------------------------------------------------
def write_previews(reports, outdir: Path, tile=256):
    """每層放在洋紅底上（高對比，殘留雜點和毛邊一眼可見），拼成一張總覽。"""
    tiles = []
    for r in reports:
        arr = getattr(r, "_arr", None)
        if arr is None or not isinstance(arr, np.ndarray) or arr[..., 3].max() == 0:
            continue
        ys, xs = np.nonzero(arr[..., 3])
        crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        im = Image.fromarray(crop)
        im.thumbnail((tile - 16, tile - 40))
        t = Image.new("RGBA", (tile, tile), (255, 0, 255, 255))
        t.alpha_composite(im, ((tile - im.width) // 2, 8))
        bad = any(i.level == "FAIL" for i in r.issues)
        cv2_t = np.array(t.convert("RGB"))
        cv2.rectangle(cv2_t, (0, 0), (tile - 1, tile - 1), (220, 0, 0) if bad else (0, 160, 0), 4)
        cv2.putText(cv2_t, r.name[:28], (6, tile - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(cv2_t)
    if not tiles:
        return
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * tile, cols * tile, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t
    Image.fromarray(sheet).save(outdir / "qa_contact_sheet.png")


def write_reports(info, file_issues, reports, outdir: Path, parts_summary=None) -> int:
    all_issues = list(file_issues) + [i for r in reports for i in r.issues]
    n_fail = sum(i.level == "FAIL" for i in all_issues)
    n_warn = sum(i.level == "WARN" for i in all_issues)
    data = {
        "file": info,
        "summary": {"layers": len(reports), "fail": n_fail, "warn": n_warn,
                    "passed": n_fail == 0},
        "file_issues": [asdict(i) for i in file_issues],
        "parts": parts_summary,
        "layers": [{k: v for k, v in asdict(r).items()} for r in reports],
    }
    (outdir / "qa_report.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")

    lines = [f"# 拆件驗收報告", "",
             f"- 來源：`{info['source']}`",
             f"- 畫布：{info['width']}×{info['height']}，{info['color_mode']} {info['depth']} bit",
             f"- 圖層：{len(reports)}｜**FAIL {n_fail}**｜WARN {n_warn}｜"
             f"結果：{'✅ 通過' if n_fail == 0 else '❌ 未通過'}", "",
             "預覽：`qa_contact_sheet.png`（洋紅底，紅框＝有 FAIL）", ""]
    if parts_summary:
        ps = parts_summary
        lines += [f"## 部件齊全（對照 `{ps['source']}`）", "",
                  f"- 部件表 {ps['parts_total']} 項｜缺 {len(ps['missing'])}｜表外 {len(ps['extra'])}", ""]
        if ps["clips"]:
            lines += ["### 剪裁遮罩（綁定時要在 Cubism 設定的剪裁，漏了最常見）", "",
                      "| 被剪裁 | 遮罩 | 落在遮罩內 | 狀態 |", "|---|---|---|---|"]
            for c in ps["clips"]:
                pct = "—" if c["inside"] is None else f"{c['inside']:.0%}"
                lines.append(f"| `{c['child']}` | `{c['mask']}` | {pct} | {c['status']} |")
            lines.append("")
    if file_issues:
        lines += ["## 檔案層級", ""] + [f"- **{i.level}** `{i.code}` {i.msg}" for i in file_issues] + [""]
    bad = [r for r in reports if r.issues]
    if bad:
        lines += ["## 圖層問題", "", "| 圖層 | 等級 | 項目 | 說明 |", "|---|---|---|---|"]
        for r in bad:
            for i in r.issues:
                lines.append(f"| `{r.path}` | {i.level} | `{i.code}` | {i.msg} |")
    (outdir / "qa_report.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines[:6]))
    return n_fail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="分層 PSD，或放透明 PNG 的資料夾")
    ap.add_argument("-o", "--out", type=Path, default=None, help="報告輸出資料夾（預設：<來源>_qa）")
    ap.add_argument("--parts", type=Path, default=None, help="部件表 Markdown，檢查部件齊全與剪裁遮罩")
    args = ap.parse_args()
    out = args.out or args.src.with_name(args.src.stem + "_qa")
    sys.exit(run(args.src, out, args.parts))


if __name__ == "__main__":
    main()
