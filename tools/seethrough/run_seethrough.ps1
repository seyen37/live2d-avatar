# 用 See-through 把母圖拆成分層 PSD（低顯存設定：NF4 量化 + group offload）。
# 執行：.\run_seethrough.ps1 -Image C:\Users\USER\Documents\Cowork\Live2D\work\master\teacher04_half_v1.png
# 6GB 顯存若出現 CUDA out of memory，加上 -Resolution 896 再試；還不行加 -CpuOffload。
param(
  [Parameter(Mandatory=$true)][string]$Image,
  [int]$Resolution = 1024,
  [string]$Dir = "$env:USERPROFILE\see-through",
  [string]$OutDir = "$env:USERPROFILE\Documents\Cowork\Live2D\work\seethrough",
  [switch]$CpuOffload
)
$ErrorActionPreference = "Stop"
$Image = (Resolve-Path $Image).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Set-Location $Dir
$pyArgs = @("inference/scripts/inference_psd_quantized.py", "--srcp", $Image, "--save_to_psd",
          "--save_dir", $OutDir, "--resolution", $Resolution, "--resolution_depth", 720)
if ($CpuOffload) { $pyArgs += "--cpu_offload" }
$t = Get-Date
.\.venv\Scripts\python @pyArgs
Write-Host ("完成，用時 {0:N1} 分鐘，輸出在 {1}" -f ((Get-Date) - $t).TotalMinutes, $OutDir)
Get-ChildItem $OutDir -Recurse -Include *.psd | Select-Object FullName, Length
