"""Checks for the real-world training data (fetch_real_data.py / atlas_ai/realdata.py), offline:

    python -m unittest tests.test_real_data -v

The downloads themselves aren't tested here (they need the internet); the decoding and the
conversion into Atlas's layers and classes are, on small made-up inputs.
"""
import struct
import unittest
import zlib

import numpy as np

from atlas_ai.data import NUM_CLASSES, NUM_INPUT_CHANNELS
from atlas_ai.realdata import decode_png, mercator_pixel, shrink, terrarium_metres, to_atlas


def png_with_filters(rgb):
    """An RGB PNG whose rows use each of the five PNG filters in turn (as real encoders mix them)."""
    h, w, _ = rgb.shape
    data = rgb.astype(np.int32)
    raw = bytearray()
    prev = np.zeros(w * 3, dtype=np.int32)
    for r in range(h):
        line = data[r].reshape(-1)
        f = r % 5
        left = np.concatenate([np.zeros(3, dtype=np.int32), line[:-3]])
        upleft = np.concatenate([np.zeros(3, dtype=np.int32), prev[:-3]])
        if f == 0:
            enc = line
        elif f == 1:
            enc = line - left
        elif f == 2:
            enc = line - prev
        elif f == 3:
            enc = line - ((left + prev) >> 1)
        else:
            p = left + prev - upleft
            pa, pb, pc = np.abs(p - left), np.abs(p - prev), np.abs(p - upleft)
            enc = line - np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, prev, upleft))
        raw.append(f)
        raw += bytes((enc & 255).astype(np.uint8))
        prev = line

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


class DecodingTests(unittest.TestCase):
    def test_png_with_every_filter_decodes_exactly(self):
        rgb = np.random.default_rng(1).integers(0, 256, size=(23, 17, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(decode_png(png_with_filters(rgb)), rgb))

    def test_terrarium_heights(self):
        # 0 m is (128, 0, 0); 8848 m is 32768 + 8848 = 41616 = 162 * 256 + 144
        rgb = np.array([[[128, 0, 0], [162, 144, 0], [127, 156, 0]]], dtype=np.uint8)
        self.assertTrue(np.allclose(terrarium_metres(rgb), [[0.0, 8848.0, -100.0]]))

    def test_mercator_pixels(self):
        x, y = mercator_pixel(np.array(0.0), np.array(0.0), 0)
        self.assertAlmostEqual(float(x), 128.0)
        self.assertAlmostEqual(float(y), 128.0)


def made_up_place(size=64):
    """A coast: sea on the west (deep far out), land rising to a snowy peak in the east, a lake,
    a river, forest low down and bare desert ground."""
    yy, xx = np.mgrid[0:size, 0:size]
    elev = (xx - size * 0.3) * 120.0                       # sea west of x = 0.3 size, rising eastward
    elev[(xx < size * 0.1)] = -800.0                       # deep water far out
    elev[(elev > 0) & (xx < size * 0.3 + 2)] = 4.0         # a low shore
    cover = np.full((size, size), 30, dtype=np.uint8)      # grassland
    cover[elev <= 0] = 0                                   # the sea is outside the land files
    cover[(elev > 0) & (elev < 1000) & (yy < size // 3)] = 10                       # forest in the north
    cover[(elev > 0) & (elev < 1000) & (yy > 2 * size // 3)] = 60                   # bare ground in the south
    cover[(xx > size * 0.92)] = 70                                                  # ice on the top
    lake = (xx - size * 0.45) ** 2 + (yy - size * 0.5) ** 2 < (size * 0.08) ** 2
    cover[lake] = 80
    elev[lake] = 1500.0
    cover[(yy == size // 2 + size // 5) & (xx > size * 0.35)] = 80                  # a one-pixel river
    return elev.astype(np.float32), cover


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.elev, self.cover = made_up_place()
        self.guide, self.labels = to_atlas(self.elev, self.cover, lat_center=40.0)

    def test_shapes_and_ranges(self):
        self.assertEqual(self.guide.shape, (NUM_INPUT_CHANNELS, 64, 64))
        self.assertEqual(self.labels.shape, (64, 64))
        self.assertTrue(np.isfinite(self.guide).all())
        self.assertGreaterEqual(self.labels.min(), 0)
        self.assertLess(self.labels.max(), NUM_CLASSES)
        self.assertTrue(((self.guide[1] == 0) | (self.guide[1] == 1)).all())   # land mask
        self.assertTrue((self.guide[2] >= -1).all() and (self.guide[2] <= 1).all())   # shoreline

    def test_classes_where_they_belong(self):
        L, e, c = self.labels, self.elev, self.cover
        self.assertTrue((L[e < -200] == 0).all(), "deep sea")
        self.assertTrue((L[(e <= 0) & (e >= -200)] == 1).all(), "shallow sea")
        self.assertTrue((L[c == 70] == 8).all(), "ice is snow")
        self.assertEqual(L[32, 29], 1, "the lake")
        self.assertTrue((L[44, 30:60] == 9).all(), "the thin river")
        self.assertEqual(L[5, 25], 4, "forest low down")
        self.assertEqual(L[60, 25], 5, "bare ground is desert")
        self.assertEqual(L[32, 50], 7, "high ground is mountain")
        self.assertIn(2, L[20:30, 19:21], "a beach where land meets the sea")

    def test_inputs_follow_the_place(self):
        g = self.guide
        self.assertTrue((g[1][self.elev <= 0] == 0).all() and g[1][32, 40] == 1, "land mask")
        self.assertLess(g[2][32, 5], 0)    # shoreline: negative out at sea ...
        self.assertGreater(g[2][32, 60], 0)  # ... positive inland
        self.assertAlmostEqual(float(g[3][0, 0]), 1.0 - 35.0 / 65.0, places=5)   # climate from latitude
        self.assertTrue((g[5][44, 30:60] == 1).all(), "river layer")

    def test_shrinking_keeps_rivers(self):
        g, L = shrink(self.guide, self.labels, 32)
        self.assertEqual(g.shape, (NUM_INPUT_CHANNELS, 32, 32))
        self.assertIn(9, L[22])


if __name__ == "__main__":
    unittest.main()
