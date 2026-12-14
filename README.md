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

## 授權
- 程式碼：MIT（見 [LICENSE](LICENSE)）
- 角色圖層與模型：版權屬於 seyen37，授權條款另行標示
- Live2D Cubism Core 依 Live2D 官方授權條款使用，不適用本 repo 的 MIT 授權
