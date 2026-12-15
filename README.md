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

### `tools/upscale_layers.py`：低解析度拆件放大成 4K 圖層
See-through 只能在 1024px 左右跑。這支把拆件 PSD 每層放大到母圖解析度：由上往下處理，看得見的部分用 4K 母圖扣掉上方圖層反推顏色（疊回去等於母圖），被擋住的補畫部分保留放大結果，外輪廓用母圖 alpha，部件間邊界銳化。See-through 輸出的正方形畫布（上下或左右留白）會自動切回內容區。
```bash
python tools/upscale_layers.py work/seethrough/teacher04_half_v1_refined.psd work/master/teacher04_half_v1.png -o work/layers_4k_half --clear-below eyewear=90
python -m unittest tools/test_upscale_layers.py
```
`--clear-below eyewear=90`：See-through 常替眼鏡加一層母圖沒有的淡白鏡片，清掉後眼睛才不會起霧。
輸出 `<名稱>_4k.psd`、`layers/*.png`、`preview.png` 與 `upscale_report.json`（含可見區 PSNR），接著可再跑 `qa_split.py`。

## 授權
- 程式碼：MIT（見 [LICENSE](LICENSE)）
- 角色圖層與模型：版權屬於 seyen37，授權條款另行標示
- Live2D Cubism Core 依 Live2D 官方授權條款使用，不適用本 repo 的 MIT 授權
