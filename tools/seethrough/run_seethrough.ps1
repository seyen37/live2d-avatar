# 用 See-through 把母圖拆成分層 PSD（低顯存設定：NF4 量化 + group offload）。
# 執行：.\run_seethrough.ps1 -Image C:\Users\USER\Documents\Cowork\Live2D\work\master\teacher04_half_v1.png
# 6GB 顯存若出現 CUDA out of memory，加上 -Resolution 896 再試；還不行加 -CpuOffload。
param(
  [Parameter(Mandatory=$true)][string]$Image,
  [int]$Resolution = 1024,
  [string]$Dir = "$env:USERPROFILE\see-through",
  [string]$OutDir = "$env:USERPROFILE\Documents\Cowork\Live2D\work\seethrough",
  [switch]$CpuOffload,
  [switch]$SkipRefine   # 只要 See-through 的原始 PSD，不補臉、不分左右、不改名
)
$ErrorActionPreference = "Stop"
$Image = (Resolve-Path $Image).Path
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Set-Location $Dir
# 透過 run_quantized.py 執行：修正 4-bit 權重在 group offload 下的 illegal memory access
$pyArgs = @("$PSScriptRoot\run_quantized.py", "--srcp", $Image, "--save_to_psd",
          "--save_dir", $OutDir, "--resolution", $Resolution, "--resolution_depth", 720)
if ($CpuOffload) { $pyArgs += "--cpu_offload" }
$t = Get-Date
.\.venv\Scripts\python @pyArgs
if ($LASTEXITCODE -ne 0) {
  Write-Host "拆件失敗（結束碼 $LASTEXITCODE），請看上面的錯誤訊息"
  exit $LASTEXITCODE
}
if (-not $SkipRefine) {
  # 補臉、分左右、改名、清雜點 → <名稱>_refined.psd
  $psd = Join-Path $OutDir ([IO.Path]::GetFileNameWithoutExtension($Image) + ".psd")
  .\.venv\Scripts\python "$PSScriptRoot\refine_psd.py" $psd --force-face
  if ($LASTEXITCODE -ne 0) {
    Write-Host "整理失敗（結束碼 $LASTEXITCODE）；原始 PSD 還在 $psd"
    exit $LASTEXITCODE
  }
}
Write-Host ("完成，用時 {0:N1} 分鐘，輸出在 {1}" -f ((Get-Date) - $t).TotalMinutes, $OutDir)
Get-ChildItem $OutDir -Recurse -Include *.psd | Select-Object FullName, Length
