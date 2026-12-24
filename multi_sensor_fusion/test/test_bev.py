import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from multi_sensor_fusion.bev import lidar_to_bev, radar_to_bev  # noqa: E402


class LidarBevTest(unittest.TestCase):
    def test_shape_and_dtype(self):
        image = lidar_to_bev(np.zeros((0, 4)))
        self.assertEqual(image.shape, (600, 600, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.max(), 0)

    def test_point_location(self):
        # x=0, y=0 -> centre; x=+5 -> row 450; y=-5 -> column 150.
        image = lidar_to_bev(np.array([[0.0, 0.0], [5.0, -5.0]]))
        self.assertTrue((image[300, 300] == 255).all())
        self.assertTrue((image[450, 150] == 255).all())
        self.assertEqual(np.count_nonzero(image[..., 0]), 2)

    def test_out_of_range_and_nan_dropped(self):
        pts = np.array([[10.0, 0.0], [-10.0, 0.0], [0.0, 12.0],
                        [np.nan, 0.0], [9.9999, 9.9999]])
        image = lidar_to_bev(pts)
        self.assertEqual(np.count_nonzero(image[..., 0]), 1)
        self.assertTrue((image[599, 599] == 255).all())


class RadarBevTest(unittest.TestCase):
    def test_exact_projection_without_jitter(self):
        image = radar_to_bev(np.array([[18.0, 0.0]]), jitter_std=(0.0,))
        # col = 2.5 * (18 + 2) = 50, row = 600 - 2.5 * 120 = 300
        self.assertTrue((image[300, 50] == 255).all())
        self.assertEqual(np.count_nonzero(image[..., 0]), 1)

    def test_out_of_range_dropped(self):
        pts = np.array([[-5.0, 0.0], [300.0, 0.0], [10.0, -125.0]])
        image = radar_to_bev(pts, rng=np.random.default_rng(0))
        self.assertEqual(np.count_nonzero(image), 0)

    def test_jitter_reproducible(self):
        pts = np.array([[20.0, 3.0], [40.0, -7.0]])
        a = radar_to_bev(pts, rng=np.random.default_rng(1))
        b = radar_to_bev(pts, rng=np.random.default_rng(1))
        np.testing.assert_array_equal(a, b)
        self.assertGreater(np.count_nonzero(a[..., 0]), 2)

    def test_empty_input(self):
        self.assertEqual(np.count_nonzero(radar_to_bev([])), 0)


if __name__ == "__main__":
    unittest.main()
