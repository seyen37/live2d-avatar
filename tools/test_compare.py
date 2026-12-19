"""compare.py 的合成資料測試：python -m unittest tools/test_compare.py"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare import before_after  # noqa: E402
from clean_specks import clean  # noqa: E402


class CompareTest(unittest.TestCase):
    def test_counts_and_output(self):
        a = np.zeros((200, 200, 4), np.uint8)
        a[50:150, 50:150] = (100, 100, 100, 255)
        a[5:8, 5:8] = (0, 0, 0, 255)                # 9 px 雜點
        b, k = clean(a)
        b[60:70, 60:70, :3] = 200                   # 100 px 變色
        b[150:152, 50:150] = (100, 100, 100, 255)   # 200 px 新增
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "c.jpg")
            st = before_after(a, b, out, "t")
            self.assertTrue(out.exists())
        self.assertEqual(k, 1)
        self.assertEqual(st, {"removed_px": 9, "added_px": 200, "recolored_px": 100})

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            before_after(np.zeros((5, 5, 4), np.uint8), np.zeros((6, 5, 4), np.uint8), "x.jpg")


if __name__ == "__main__":
    unittest.main()
