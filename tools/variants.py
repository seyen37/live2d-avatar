#!/usr/bin/env python3
"""一次生成多個版本讓人挑：Nano Banana 3 對同一張母圖、同一個提示詞生 N 版，排成編號總覽圖。

AI 擅長出很多版本，但「哪一版好看」要人決定。這支工具把挑選變成看一張圖、回一個編號。
每一版還會自動算兩個分數，幫你先排除壞掉的版本：
  - 區域外差異（outside）：指定要改的區域以外，跟母圖平均差多少（0～255，越低越好，
    超過 OUTSIDE_WARN 代表 AI 動到不該動的地方，例如臉變了、衣服變了）
  - 區域內改變比例（changed）：指定區域內有多少像素真的變了（太低代表 AI 沒照做）

用法：
    python tools/variants.py tools/jobs/teacher04_gesture_exp.json --base 母圖.png -o 輸出資料夾 [-n 4] [--only EXP_Smile]
    python tools/variants.py jobs.json --base 母圖.png -o 輸出資料夾 --rescore   # 不呼叫 API，只重算分數與總覽

輸出：<名稱>_v1.png…、variants_sheet_<名稱>.jpg（每個工作一張總覽）、variants.json（分數）
金鑰：環境變數 GOOGLE_API_KEY（Gemini Developer API，標頭 x-goog-api-key）。
工作檔格式見 tools/jobs/teacher04_gesture_exp.json：keep（共用的「其他不准動」句）、
jobs：{名稱: {prompt, region: [x0, y0, x1, y1]（預期會改的區域，母圖座標）}}。
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MODEL = "gemini-nano-banana-3"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OUTSIDE_WARN = 6.0      # 區域外平均差超過這個值 → 標紅
CHANGED_MIN = 0.02      # 區域內改變像素 < 2% → 標紅（AI 沒照做）
DIFF_THRESH = 40        # 單一像素差超過這個值算「改變」
TILE = 420


def flatten_white(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGBA")).astype(np.int32)
    a = arr[..., 3:4]
    return ((arr[..., :3] * a + 255 * (255 - a)) // 255).astype(np.uint8)


def call_nb3(prompt: str, base_png: bytes, size: str, aspect: str, retries: int = 3) -> bytes:
    body = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(base_png).decode()}},
        ]}],
        "generationConfig": {"responseModalities": ["IMAGE"],
                             "imageConfig": {"aspectRatio": aspect, "imageSize": size}},
    }
    req = urllib.request.Request(
        API.format(model=os.environ.get("NB3_MODEL", MODEL)), data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": os.environ.get("GOOGLE_API_KEY", "")})
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.load(r)
            for part in data["candidates"][0]["content"]["parts"]:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline:
                    return base64.b64decode(inline["data"])
            raise RuntimeError(f"回應裡沒有圖片：{str(data)[:300]}")
        except Exception as e:  # 網路錯誤、配額、安全過濾
            last = e
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"生成失敗：{last}")


def score(base: np.ndarray, var: np.ndarray, region) -> dict:
    d = np.abs(base.astype(np.int16) - var.astype(np.int16)).max(-1)
    inside = np.zeros(d.shape, bool)
    if region:
        x0, y0, x1, y1 = region
        inside[y0:y1, x0:x1] = True
    outside = float(d[~inside].mean()) if (~inside).any() else 0.0
    changed = float((d[inside] > DIFF_THRESH).mean()) if inside.any() else float((d > DIFF_THRESH).mean())
    flags = []
    if outside > OUTSIDE_WARN:
        flags.append("區域外被改動")
    if changed < CHANGED_MIN:
        flags.append("幾乎沒改")
    return {"outside": round(outside, 2), "changed": round(changed, 4), "flags": flags}


def crop_view(arr: np.ndarray, region, pad=0.15) -> np.ndarray:
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = region or (0, 0, w, h)
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    c = arr[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    s = TILE / max(c.shape[:2])
    return cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_AREA)


def write_sheet(name: str, base: np.ndarray, region, variants: list[tuple[int, np.ndarray, dict]], out: Path):
    tiles = [(f"{name} base", crop_view(base, region), None)]
    tiles += [(f"v{i}  out {s['outside']:.1f}  chg {s['changed']:.0%}", crop_view(v, region), s)
              for i, v, s in variants]
    th = max(t[1].shape[0] for t in tiles) + 36
    tw = max(330, max(t[1].shape[1] for t in tiles))  # 留夠寬放標籤
    sheet = np.full((th, (tw + 10) * len(tiles), 3), 255, np.uint8)
    for k, (label, img, s) in enumerate(tiles):
        x = k * (tw + 10)
        sheet[36:36 + img.shape[0], x:x + img.shape[1]] = img
        bad = s is not None and s["flags"]
        cv2.putText(sheet, label, (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (200, 0, 0) if bad else (0, 0, 0), 2 if bad else 1, cv2.LINE_AA)
        if bad:
            cv2.rectangle(sheet, (x, 34), (x + img.shape[1] - 1, 35 + img.shape[0]), (220, 0, 0), 4)
    Image.fromarray(sheet).save(out / f"variants_sheet_{name}.jpg", quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--base", type=Path, required=True, help="母圖（透明背景會先鋪白底）")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("-n", type=int, default=4, help="每個工作生幾版（預設 4）")
    ap.add_argument("--only", nargs="*", help="只跑這些工作名稱")
    ap.add_argument("--size", default="4K", help="imageSize：1K／2K／4K")
    ap.add_argument("--aspect", default="3:4")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rescore", action="store_true", help="不呼叫 API，用已存在的 _vN.png 重算分數與總覽")
    a = ap.parse_args()

    spec = json.loads(a.jobs.read_text("utf-8"))
    keep = spec.get("keep", "")
    jobs = {k: v for k, v in spec["jobs"].items() if not a.only or k in a.only}
    base = flatten_white(Image.open(a.base))
    buf = io.BytesIO()
    Image.fromarray(base).save(buf, "PNG")
    base_png = buf.getvalue()
    a.out.mkdir(parents=True, exist_ok=True)

    todo = [(name, i) for name in jobs for i in range(1, a.n + 1)
            if not a.rescore and not (a.out / f"{name}_v{i}.png").exists()]

    def gen(task):
        name, i = task
        t = time.time()
        png = call_nb3(jobs[name]["prompt"] + " " + keep, base_png, a.size, a.aspect)
        img = Image.open(io.BytesIO(png)).convert("RGB")
        if img.size != (base.shape[1], base.shape[0]):
            img = img.resize((base.shape[1], base.shape[0]), Image.LANCZOS)
        img.save(a.out / f"{name}_v{i}.png")
        return f"{name}_v{i} {time.time() - t:.0f}s"

    errors = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for task, fut in zip(todo, [ex.submit(gen, t) for t in todo]):
            try:
                print(fut.result(), flush=True)
            except Exception as e:
                errors.append(f"{task[0]}_v{task[1]}: {e}")
                print("ERR", errors[-1], file=sys.stderr, flush=True)

    report = {}
    for name, job in jobs.items():
        region = job.get("region")
        vs = []
        for i in range(1, a.n + 1):
            p = a.out / f"{name}_v{i}.png"
            if p.exists():
                v = np.array(Image.open(p).convert("RGB"))
                vs.append((i, v, score(base, v, region)))
        if vs:
            write_sheet(name, base, region, vs, a.out)
        report[name] = {f"v{i}": s for i, _, s in vs}
        best = sorted((s["outside"], i) for i, _, s in vs if not s["flags"])
        print(f"{name}: " + "  ".join(f"v{i}={s['outside']}{'⚠' if s['flags'] else ''}" for i, _, s in vs)
              + (f"  → 區域外最乾淨 v{best[0][1]}" if best else "  → 全部有警告"))
    (a.out / "variants.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
