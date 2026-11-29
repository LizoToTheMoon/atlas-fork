import unittest

import numpy as np
import torch

from atlas_ai.data import NUM_INPUT_CHANNELS, NUM_CLASSES, create_dataset, make_example
from atlas_ai.model import AtlasNet


class DataPipelineTests(unittest.TestCase):
    def test_dataset_shapes_types_and_repeatability(self):
        first_x, first_y = create_dataset(count=3, size=16, seed=10)
        second_x, second_y = create_dataset(count=3, size=16, seed=10)

        self.assertEqual(first_x.shape, (3, NUM_INPUT_CHANNELS, 16, 16))
        self.assertEqual(first_y.shape, (3, 16, 16))
        self.assertEqual(first_x.dtype, np.float32)
        self.assertEqual(first_y.dtype, np.int64)
        np.testing.assert_array_equal(first_x, second_x)
        np.testing.assert_array_equal(first_y, second_y)
        self.assertGreaterEqual(first_y.min(), 0)
        self.assertLess(first_y.max(), NUM_CLASSES)

    def test_controls_are_encoded_in_input(self):
        guide, labels = make_example(
            16, np.random.default_rng(4), climate=0.25, landmass=0.8
        )

        self.assertTrue(np.all(guide[3] == np.float32(0.25)))
        self.assertEqual(guide.shape, (NUM_INPUT_CHANNELS, 16, 16))
        self.assertEqual(labels.shape, (16, 16))

    def test_generated_world_has_geographical_features_and_valid_classes(self):
        _, labels = make_example(
            64,
            np.random.default_rng(2026),
            climate=0.25,
            landmass=1.1,
        )
        present = np.unique(labels)

        self.assertIn(0, present)
        self.assertIn(2, present)
        self.assertTrue(np.all(present >= 0))
        self.assertTrue(np.all(present < NUM_CLASSES))

    def test_multiple_worlds_are_diverse(self):
        first, _ = make_example(64, np.random.default_rng(11), climate=0.2, landmass=0.7)
        second, _ = make_example(64, np.random.default_rng(12), climate=0.8, landmass=1.3)

        self.assertFalse(np.array_equal(first, second))


class ModelTests(unittest.TestCase):
    def test_model_outputs_one_logit_map_per_terrain_class(self):
        model = AtlasNet()
        sample = torch.zeros((2, NUM_INPUT_CHANNELS, 16, 16))
        output = model(sample)

        self.assertEqual(output.shape, (2, NUM_CLASSES, 16, 16))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()