"""Checks for the v0.3.1 fixes. These need only numpy (no PyTorch), so they run anywhere:

    python -m unittest tests.test_fixes -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atlas_ai.data import make_example, snow_line_for, trace_river
from atlas_ai.export import export_world, read_gray_png, world_heights, write_gray_png

SNOW = 8
RIVER = 9


class SnowLineTests(unittest.TestCase):
    def test_snow_line_rises_as_climate_warms(self):
        self.assertLess(snow_line_for(0.0), snow_line_for(0.5))
        self.assertLess(snow_line_for(0.5), snow_line_for(1.0))

    def test_cold_worlds_have_more_snow_than_warm_ones(self):
        cold_total = warm_total = 0
        for seed in range(8):
            # same seed: the same land and mountains, only the climate differs
            _, cold = make_example(64, np.random.default_rng(seed), climate=0.05, landmass=1.2)
            _, warm = make_example(64, np.random.default_rng(seed), climate=0.95, landmass=1.2)
            cold_snow, warm_snow = int((cold == SNOW).sum()), int((warm == SNOW).sum())
            self.assertGreaterEqual(cold_snow, warm_snow, f"seed {seed}: cold {cold_snow} < warm {warm_snow}")
            cold_total += cold_snow
            warm_total += warm_snow
        self.assertGreater(cold_total, warm_total)


class RiverTests(unittest.TestCase):
    def test_river_spills_out_of_a_dip_and_reaches_the_sea(self):
        # land sloping down to the sea on the left (columns 0-2), with a dip in the middle
        size = 24
        cols = np.arange(size, dtype=np.float32)
        elevation = np.tile(cols / size, (size, 1))
        rows, cs = np.mgrid[0:size, 0:size]
        elevation -= 0.3 * np.exp(-((rows - 12) ** 2 + (cs - 12) ** 2) / 6.0)   # the dip
        land = np.ones((size, size), dtype=np.float32)
        land[:, :3] = 0.0
        path = trace_river(elevation, land, (12, 20), size * 4, np.zeros((size, size), dtype=bool))
        self.assertEqual(len(path), len(set(path)), "the river went over the same cell twice")
        end_r, end_c = path[-1]
        self.assertLessEqual(land[end_r, end_c], 0.5, f"the river stopped on land at {path[-1]} after {len(path)} cells")

    def test_rivers_in_generated_worlds_are_real_lines(self):
        # (a sanity check that whole worlds still get proper rivers; the dip test above is
        # the one that catches the old stuck-river bug: v0.3 circled 9 cells for 96 steps there)
        lengths = []
        for seed in range(6):
            _, labels = make_example(64, np.random.default_rng(seed), climate=0.4, landmass=1.2)
            lengths.append(int((labels == RIVER).sum()))
        self.assertGreater(np.mean(lengths), 15, f"river cells per world: {lengths}")


class ExportTests(unittest.TestCase):
    def test_png_round_trip_8_and_16_bit(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            for dtype, top in ((np.uint8, 255), (np.uint16, 65535)):
                image = rng.integers(0, top + 1, (37, 53)).astype(dtype)
                path = Path(tmp) / f"img{np.dtype(dtype).itemsize}.png"
                write_gray_png(path, image)
                np.testing.assert_array_equal(read_gray_png(path), image)

    def test_exported_world_matches_the_map(self):
        guide, labels = make_example(64, np.random.default_rng(7), climate=0.3, landmass=1.1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = export_world(Path(tmp) / "world", guide, labels, seed=7, climate=0.3, landmass=1.1,
                                  source="procedural", world_size_m=1024, height_m=300, depth_m=50)
            info = json.loads((folder / "world.json").read_text())
            height = read_gray_png(folder / "height.png")
            terrain = read_gray_png(folder / "terrain.png")
            water = read_gray_png(folder / "water.png")

        self.assertEqual(info["width"], 64)
        self.assertAlmostEqual(info["metres_per_pixel"], 16.0)
        np.testing.assert_array_equal(terrain, labels)
        np.testing.assert_array_equal(water == 255, guide[1] <= 0.5)

        # decoding the heightmap the way world.json says gives back the heights in metres
        metres = info["height_min_m"] + height / 65535.0 * (info["height_max_m"] - info["height_min_m"])
        expected = world_heights(guide, 300, 50)
        self.assertLess(np.abs(metres - expected).max(), 0.01)
        land = guide[1] > 0.5
        self.assertTrue(np.all(metres[land] > 0), "some land is at or below sea level")
        sea = (~land) & (guide[2] <= 0)
        self.assertTrue(np.all(metres[sea] < 0), "some sea is above sea level")


if __name__ == "__main__":
    unittest.main()
