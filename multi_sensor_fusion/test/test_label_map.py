import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from multi_sensor_fusion.label_map import load_label_map  # noqa: E402


class LabelMapTest(unittest.TestCase):
    def test_bundled_label_map(self):
        labels = load_label_map(os.path.join(HERE, "..", "config", "label_map.pbtxt"))
        self.assertEqual(labels, {1: "car", 2: "pedestrian"})

    def test_display_name_and_double_quotes(self):
        with tempfile.NamedTemporaryFile("w", suffix=".pbtxt", delete=False) as f:
            f.write('item {\n  id: 3\n  display_name: "truck"\n}\n')
        try:
            self.assertEqual(load_label_map(f.name), {3: "truck"})
        finally:
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
