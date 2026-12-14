"""執行 See-through 的 inference_psd_quantized.py，並修正 4-bit 權重與 group offload 的相容問題。

diffusers 的 group offload 把 bitsandbytes 4-bit 權重搬回顯示卡時，只搬 param.data，
量化狀態（quant_state 的 absmax／code）會留在 CPU。CUDA 核心讀到 CPU 位址就會出現
「illegal memory access」，常被誤報成 CUBLAS_STATUS_ALLOC_FAILED，看起來像顯存不足。
這裡在每次 4-bit 運算前，先確認量化狀態和權重在同一個裝置上。

用法（工作目錄必須是 see-through 的根目錄）：
    python run_quantized.py <inference_psd_quantized.py 的參數...>
"""
import runpy
import sys
from pathlib import Path

import bitsandbytes as bnb

_matmul_4bit = bnb.matmul_4bit


def _matmul_4bit_same_device(A, B, quant_state, *args, **kwargs):
    if quant_state is not None and quant_state.absmax.device != B.device:
        quant_state.to(B.device)
    return _matmul_4bit(A, B, quant_state, *args, **kwargs)


bnb.matmul_4bit = _matmul_4bit_same_device

if __name__ == "__main__":
    script = Path("inference/scripts/inference_psd_quantized.py").resolve()
    if not script.is_file():
        sys.exit(f"找不到 {script}，請在 see-through 根目錄執行")
    sys.argv = [str(script), *sys.argv[1:]]
    runpy.run_path(str(script), run_name="__main__")
