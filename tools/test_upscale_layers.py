"""upscale_layers 的合成資料測試：低解析度拆件放大後，顏色和 alpha 都要比單純放大更接近原圖。"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import upscale_layers as U  # noqa: E402

W, H, S = 768, 1024, 4


def make_layer(rng, mask, color, blur):
    m = cv2.GaussianBlur(mask.astype(np.uint8) * 255, (0, 0), blur)
    img = np.zeros((H, W, 4), np.uint8)
    img[..., :3] = np.clip(np.array(color) + rng.integers(-12, 12, (H, W, 1)), 0, 255)
    img[..., 3] = m
    img[m == 0] = 0
    return img


class UpscaleTest(unittest.TestCase):
    def test_visible_detail_and_outline(self):
        from psd_tools import PSDImage
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:H, :W]
        hi = [("body", make_layer(rng, (abs(xx - W / 2) < 250) & (yy > 450), (40, 60, 120), 0.8)),
              ("face", make_layer(rng, ((xx - W / 2) ** 2 / 190 ** 2 + (yy - 350) ** 2 / 225 ** 2) < 1,
                                  (230, 190, 170), 0.8)),
              # 眼鏡框：8px 細線，低解析度下只剩 2px，單純放大會糊掉
              ("eyewear", make_layer(rng, (abs(xx - W / 2 - 75) < 55) & (abs(yy - 300) < 4),
                                     (10, 10, 10), 0.6))]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            master = (U.composite([i for _, i in hi]) * 255 + 0.5).astype(np.uint8)
            Image.fromarray(master).save(d / "master.png")
            psd = PSDImage.new(mode="RGBA", size=(W // S, H // S), depth=8)
            for n, i in hi:
                im = Image.fromarray(cv2.resize(i, (W // S, H // S), interpolation=cv2.INTER_AREA))
                b = im.getbbox()
                psd.create_pixel_layer(im.crop(b), name=n, top=b[1], left=b[0], opacity=255)
            psd.save(d / "lo.psd")
            U.main([str(d / "lo.psd"), str(d / "master.png"), "-o", str(d / "out")])

            _, lo = U.read_psd(d / "lo.psd")
            outs = sorted((d / "out" / "layers").glob("*.png"))
            self.assertEqual(len(outs), 3)
            self.assertTrue((d / "out" / "lo_4k.psd").is_file())
            face = np.array(Image.open(outs[1])).astype(float)
            g = hi[1][1].astype(float)
            naive = U.upscale_rgba(lo[1][1], (W, H)) * 255
            vis = g[..., 3] > 250
            err_tool = abs(face[..., :3][vis] - g[..., :3][vis]).mean()
            err_naive = abs(naive[..., :3][vis] - g[..., :3][vis]).mean()
            self.assertLess(err_tool, err_naive / 5)
            # 細線（眼鏡框）alpha 要比單純放大更接近原圖
            frame = np.array(Image.open(outs[2]))[..., 3].astype(float)
            g_frame = hi[2][1][..., 3].astype(float)
            n_frame = U.upscale_rgba(lo[2][1], (W, H))[..., 3] * 255
            self.assertLess(abs(frame - g_frame).mean(), abs(n_frame - g_frame).mean() / 2)

if __name__ == "__main__":
    unittest.main()
