"""Checks for the v0.4 natural-terrain and satellite-colour work (numpy only):

    python -m unittest tests.test_terrain_look -v

(The coastline change, domain warping instead of sine waves, was judged by eye against real satellite
maps; a simple number like perimeter / area doesn't capture "natural", so it isn't claimed here.)
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atlas_ai.colorize import satellite_colors
from atlas_ai.data import make_example
from atlas_ai.export import export_world, world_heights

SNOW = 8


def world(seed, climate, size=256, landmass=1.1):
    guide, labels = make_example(size, np.random.default_rng(seed), climate=climate, landmass=landmass)
    heights = world_heights(guide, 320, 50)
    return guide, labels, heights


class ColourTests(unittest.TestCase):
    def test_many_colours_not_ten(self):
        guide, labels, h = world(4, 0.5)
        rgb = satellite_colors(guide, labels, h, 8.0, 4)
        self.assertEqual(rgb.shape, labels.shape + (3,))
        self.assertEqual(rgb.dtype, np.uint8)
        unique = len(np.unique(rgb.reshape(-1, 3), axis=0))
        self.assertGreater(unique, 2000, f"only {unique} colours")

    def test_deeper_water_is_darker(self):
        guide, labels, h = world(6, 0.5)
        rgb = satellite_colors(guide, labels, h, 8.0, 6).astype(np.float32)
        sea = (guide[1] <= 0.5) & (guide[2] <= 0)
        bright = rgb.sum(axis=2)
        shallow = bright[sea & (h > -4)].mean()
        deep = bright[sea & (h < -35)].mean()
        self.assertGreater(shallow, deep + 60, f"shallow {shallow:.0f} vs deep {deep:.0f}")

    def test_snow_is_the_brightest_land(self):
        for seed in range(8):
            guide, labels, h = world(seed, 0.1)
            snow = labels == SNOW
            if snow.sum() < 50:
                continue
            rgb = satellite_colors(guide, labels, h, 8.0, seed).astype(np.float32).sum(axis=2)
            land = guide[1] > 0.5
            self.assertGreater(rgb[snow].mean(), rgb[land & ~snow].mean() + 120)
            return
        self.skipTest("no cold world with snow among these seeds")

    def test_warm_wet_worlds_are_greener_than_cold_ones(self):
        def greenness(climate):
            values = []
            for seed in range(4):
                guide, labels, h = world(seed, climate)
                rgb = satellite_colors(guide, labels, h, 8.0, seed).astype(np.float32)
                land = (guide[1] > 0.5) & (labels != SNOW)
                values.append((rgb[..., 1] - 0.5 * (rgb[..., 0] + rgb[..., 2]))[land].mean())
            return float(np.mean(values))
        self.assertGreater(greenness(0.8), greenness(0.1) + 3)


class ShapeTests(unittest.TestCase):
    def test_land_rises_from_the_coast(self):
        guide, _, _ = world(9, 0.5, size=256)
        land, shoreline, elevation = guide[1] > 0.5, guide[2], guide[0]
        coast = land & (shoreline < 0.3)
        inland = land & (shoreline >= 0.95)
        self.assertTrue(coast.any() and inland.any())
        self.assertLess(elevation[coast].mean(), elevation[inland].mean())

    def test_interiors_still_reach_mountain_heights(self):
        tops = [float(world(s, 0.5)[0][0][world(s, 0.5)[0][1] > 0.5].max()) for s in range(6)]
        self.assertGreater(min(tops), 0.8, f"highest land per world: {tops}")


class ExportColourTests(unittest.TestCase):
    def test_color_png_is_exported(self):
        guide, labels, _ = world(3, 0.4, size=64)
        with tempfile.TemporaryDirectory() as tmp:
            folder = export_world(Path(tmp) / "w", guide, labels, seed=3, climate=0.4, landmass=1.1, source="procedural")
            data = (folder / "color.png").read_bytes()
            info = json.loads((folder / "world.json").read_text())
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(int.from_bytes(data[16:20], "big"), info["width"])
        self.assertEqual(data[25], 2)   # colour type 2: RGB


if __name__ == "__main__":
    unittest.main()
