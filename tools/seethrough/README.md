# See-through 在 Windows 筆電上的安裝與執行

給 RTX 3060 這類 6～8GB 顯存的筆電用。See-through 只拿來產生**拆件遮罩**；高解析像素之後再從 4K 母圖切，所以 1024 解析度就夠了。

1. `.\check_env.ps1`：檢查顯卡、Python 3.12、Git、空間，把 `check_env.txt` 的內容貼回對話
2. `.\setup_seethrough.ps1`：一次性安裝（約 30～60 分鐘）
3. `.\run_seethrough.ps1 -Image <母圖>`：拆件並整理，輸出到 `Live2D\work\seethrough\`
   - `<名稱>.psd`：See-through 的原始結果
   - `<名稱>_refined.psd`：`refine_psd.py` 補臉、拆出衣領後片、分左右（角色的左＝畫面右側＝`_L`）、改名、清雜點後的版本
   - 只要原始結果就加 `-SkipRefine`
4. 在 `<名稱>_refined.psd` 上跑 `python tools/qa_split.py <psd>` 驗收

如果 PowerShell 擋住腳本，先執行：`Set-ExecutionPolicy -Scope Process Bypass`
