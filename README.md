# live2d-avatar

把一張靜態人物設定圖做成 **Live2D Cubism 模型**（`.model3.json` ＋ `.moc3`），並用 GitHub Pages 提供網頁展示。

> 狀態：建置中（2026-12）。

## 製作流程（規劃）
1. 母圖：正面 A 字姿勢、長邊 ≥ 3000px
2. 拆件：[See-through](https://github.com/shitagaki-lab/see-through) 拆成分層 PSD
3. 自動驗收：檢查圖層命名、半透明毛邊、殘留雜點、補畫完整度
4. 修補：OpenCV 修邊，缺的部分用 AI 補畫
5. 細分到 47 層：眼睛多層、5 個視素嘴型、頭髮分段
6. 綁定：psd2live 自動布網格、變形器、物理演算，加上待機循環動畫
7. 網頁展示：pixi-live2d-display ＋ GitHub Pages

姊妹專案：[live2d-avatar-studio](https://github.com/seyen37/live2d-avatar-studio)，用同一套圖層做成零 SDK 的 WebGL2 網頁版。

## 工具
### `tools/qa_split.py`：拆件自動驗收
檢查分層 PSD（或透明 PNG 資料夾）是否符合 [拆件驗收清單](docs/split-checklist.md) 中標 🤖 的項目：色彩模式與位元深度、畫布尺寸、圖層命名（英文底線、長度 ≤ 28、方位後綴統一、編號位置）、混合模式、空圖層、孤立雜點、內部半透明、半透明毛邊。輸出 `qa_report.md`、`qa_report.json` 與洋紅底的 `qa_contact_sheet.png`。

```sh
pip install -r tools/requirements.txt
python tools/qa_split.py character.psd -o character_qa
python -m unittest tools/test_qa_split.py
```

本來就半透明的部件（腮紅、陰影、玻璃）在名稱加上 `_ADD`、`_MTP` 或 `_SEMI` 後綴，就不會被判內部半透明。

加上 `--parts 部件表.md` 會再檢查**部件齊全**與**剪裁遮罩**：部件表裡表頭含「名稱」的表格列出必備部件，表頭含「被剪裁」的表格列出剪裁關係（例如虹膜剪裁在眼白裡）。缺部件、缺遮罩、被剪裁部件跑到遮罩外都會 FAIL，名稱只差大小寫會提示改名。

```sh
python tools/qa_split.py character.psd --parts docs/parts.md
```

### `tools/variants.py`：一次生多版讓人挑
用 Nano Banana 3 對同一張母圖、同一個提示詞生 N 版（預設 4），每個工作排成一張編號總覽圖，人只要回「Smile 選 v3」。每版自動算「指定區域外跟母圖差多少」與「指定區域內改了多少」，AI 動到不該動的地方或沒照做的版本會標紅。工作檔範例：[`tools/jobs/teacher04_gesture_exp.json`](tools/jobs/teacher04_gesture_exp.json)。

```sh
GOOGLE_API_KEY=... python tools/variants.py tools/jobs/teacher04_gesture_exp.json --base master.png -o variants -n 4
```

### `tools/compare.py`：修正前後對照圖
自動修正的工具都附一張「修正前｜修正後｜差異」三欄圖（紅＝移除、綠＝新增、黃＝變色），一眼確認有沒有改壞。`clean_specks.py --compare out.jpg` 已接上。

```sh
python tools/clean_specks.py in.png out.png --compare in_vs_out.jpg
python -m unittest tools/test_qa_split.py tools/test_compare.py
```

## 授權
- 程式碼：MIT（見 [LICENSE](LICENSE)）
- 角色圖層與模型：版權屬於 seyen37，授權條款另行標示
- Live2D Cubism Core 依 Live2D 官方授權條款使用，不適用本 repo 的 MIT 授權
