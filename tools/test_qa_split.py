"""qa_split.py 的合成資料測試：python -m unittest tools/test_qa_split.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import qa_split  # noqa: E402


def disc():
    a = np.zeros((400, 400, 4), np.uint8)
    cv2.circle(a, (200, 200), 120, (200, 80, 80, 255), -1, lineType=cv2.LINE_AA)
    return a


class QaSplitTest(unittest.TestCase):
    def run_on(self, layers):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d, "in"), Path(d, "out")
            src.mkdir()
            for name, arr in layers.items():
                Image.fromarray(arr).save(src / f"{name}.png")
            code = qa_split.run(src, out)
            data = json.loads((out / "qa_report.json").read_text("utf-8"))
        issues = {l["name"]: {i["code"]: i["level"] for i in l["issues"]} for l in data["layers"]}
        file_issues = {i["code"]: i["level"] for i in data["file_issues"]}
        return code, issues, file_issues

    def test_clean_layer_passes(self):
        code, issues, _ = self.run_on({"Face_M": disc()})
        self.assertEqual(issues["Face_M"], {})
        self.assertEqual(code, 0)

    def test_specks_detected(self):
        a = disc()
        for i in range(8):
            cv2.circle(a, (20 + i * 12, 20), 1, (0, 0, 0, 255), -1)
        _, issues, _ = self.run_on({"Hair1_L": a})
        self.assertEqual(issues["Hair1_L"].get("specks"), "FAIL")

    def test_interior_semi_and_exemptions(self):
        a = disc()
        a[150:250, 150:250, 3] = 120
        _, issues, _ = self.run_on({"Body_M": a, "Body_SEMI": a, "Blush_L": a})
        self.assertEqual(issues["Body_M"].get("interior_semi"), "FAIL")
        self.assertNotIn("interior_semi", issues["Body_SEMI"])
        self.assertEqual(issues["Blush_L"].get("interior_semi"), "WARN")

    def test_naming_rules(self):
        empty = np.zeros((50, 50, 4), np.uint8)
        _, issues, file_issues = self.run_on(
            {"layer3": disc(), "Eye_Left": disc(), "Eye_R": disc(), "VeryLongPartNameThatExceedsLimit": disc(),
             "Bang_L2": disc(), "Nothing_M": empty})
        self.assertEqual(issues["layer3"].get("name_vague"), "FAIL")
        self.assertEqual(issues["VeryLongPartNameThatExceedsLimit"].get("name_len"), "FAIL")
        self.assertEqual(issues["Bang_L2"].get("name_number_pos"), "WARN")
        self.assertEqual(issues["Nothing_M"].get("empty"), "FAIL")
        self.assertEqual(file_issues.get("side_mixed"), "FAIL")
        self.assertEqual(file_issues.get("canvas"), "WARN")


if __name__ == "__main__":
    unittest.main()
