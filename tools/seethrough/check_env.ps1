# 檢查筆電能不能跑 See-through。執行：在 PowerShell 輸入  .\check_env.ps1
# 結果同時存成 check_env.txt，把這個檔案內容貼回對話即可（不含任何密碼或金鑰）。
$out = @()
$out += "== 作業系統 =="
$out += (Get-CimInstance Win32_OperatingSystem | Select-Object -ExpandProperty Caption)
$out += "== 顯示卡（名稱, 顯存MB, 驅動） =="
try { $out += (nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) }
catch { $out += "找不到 nvidia-smi：請先安裝 NVIDIA 驅動" }
$out += "== CUDA（nvidia-smi 標頭） =="
try { $out += (nvidia-smi | Select-String "CUDA Version") } catch {}
$out += "== Python =="
try { $out += (py -3.12 --version 2>&1) } catch { $out += "沒有 Python 3.12（請從 python.org 安裝 3.12）" }
$out += "== Git =="
try { $out += (git --version) } catch { $out += "沒有 Git（請安裝 Git for Windows）" }
$out += "== 記憶體 GB =="
$out += [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$out += "== C 槽剩餘 GB（模型約需 25GB） =="
$out += [math]::Round((Get-PSDrive C).Free / 1GB, 1)
$out | Tee-Object -FilePath check_env.txt
