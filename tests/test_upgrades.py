"""Checks for the v0.3.2 upgrades (numpy only):

    python -m unittest tests.test_upgrades -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from atlas_ai.data import make_example
from atlas_ai.export import export_world, world_heights


class EdgeTests(unittest.TestCase):
    def test_islands_never_touch_the_map_edge(self):
        for seed in range(25):
            for landmass in (0.7, 1.4):   # (the largest landmass is the hardest case)
                guide, _ = make_example(64, np.random.default_rng(seed), climate=0.5, landmass=landmass)
                land = guide[1] > 0.5
                ring = np.concatenate([land[0], land[-1], land[:, 0], land[:, -1]])
                self.assertFalse(ring.any(), f"seed {seed}, landmass {landmass}: land on the map edge")

    def test_worlds_still_have_plenty_of_land(self):
        fractions = []
        for seed in range(10):
            guide, _ = make_example(64, np.random.default_rng(seed), climate=0.5, landmass=1.0)
            fractions.append(float((guide[1] > 0.5).mean()))
        self.assertGreater(np.mean(fractions), 0.08, f"land fraction per world: {fractions}")


class BigMapTests(unittest.TestCase):
    def test_small_maps_are_unchanged_by_the_detail_layers(self):
        # the detail layers start at 256 pixels: a 64 map (the training size) is untouched
        from atlas_ai.data import DETAIL_LAYERS
        self.assertTrue(all(f * 8 > 64 for f, _ in DETAIL_LAYERS))

    def test_a_2048_map_is_detailed_whole_and_has_wide_rivers(self):
        import time
        start = time.time()
        guide, labels = make_example(2048, np.random.default_rng(5), climate=0.35, landmass=1.0)
        seconds = time.time() - start
        self.assertEqual(labels.shape, (2048, 2048))
        self.assertLess(seconds, 60, f"took {seconds:.1f} s")
        land = guide[1] > 0.5
        self.assertGreater(land.mean(), 0.05)
        self.assertFalse(np.concatenate([land[0], land[-1], land[:, 0], land[:, -1]]).any(), "land on the edge")
        # fine detail: neighbouring land pixels differ (a stretched small map would be almost flat pixel to pixel)
        elevation = guide[0]
        step = np.abs(np.diff(elevation, axis=1))[land[:, 1:] & land[:, :-1]]
        self.assertGreater(float(np.percentile(step, 90)), 2e-4)
        # rivers wider than one pixel: some river pixel has river on both sides
        river = labels == 9
        self.assertTrue(river.any(), "no rivers")
        both = river[:, 1:-1] & river[:, :-2] & river[:, 2:]
        self.assertTrue(both.any(), "rivers are only one pixel wide")


class RawHeightTests(unittest.TestCase):
    def test_height_r32_holds_the_exact_heights(self):
        guide, labels = make_example(32, np.random.default_rng(3), climate=0.4, landmass=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            folder = export_world(Path(tmp) / "w", guide, labels, seed=3, climate=0.4, landmass=1.0,
                                  source="procedural", height_m=250, depth_m=40)
            raw = np.fromfile(folder / "height.r32", dtype="<f4")
            info = json.loads((folder / "world.json").read_text())
        self.assertEqual(raw.size, info["width"] * info["height"])
        np.testing.assert_allclose(raw.reshape(32, 32), world_heights(guide, 250, 40), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
