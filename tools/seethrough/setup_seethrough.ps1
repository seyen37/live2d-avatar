# 一次性安裝 See-through（Windows + NVIDIA）。約需 30～60 分鐘、25GB 空間。
# 執行：.\setup_seethrough.ps1            （預設裝到 %USERPROFILE%\see-through）
param([string]$Dir = "$env:USERPROFILE\see-through")
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Dir)) { git clone --depth 1 https://github.com/shitagaki-lab/see-through.git $Dir }
Set-Location $Dir
if (-not (Test-Path ".venv")) { py -3.12 -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip
# PyTorch（CUDA 12.8 版，與官方 README 一致）
.\.venv\Scripts\pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\pip install -r requirements.txt
# 低顯存用的 NF4 量化
.\.venv\Scripts\pip install -r requirements-inference-bnb.txt
# 官方用 symlink；Windows 直接複製比較不會遇到權限問題
if (-not (Test-Path "assets")) { Copy-Item -Recurse common\assets assets }
.\.venv\Scripts\python -c "import torch;print('CUDA 可用:',torch.cuda.is_available(),'| GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
Write-Host "安裝完成。下一步：.\run_seethrough.ps1 -Image <母圖路徑>"
