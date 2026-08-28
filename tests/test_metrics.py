import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from metrics import connected_components, dice, false_positive_count, hd95, iou, lesion_recall


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.zeros((12, 12), dtype=bool)
        self.reference[2:6, 2:6] = True
        self.reference[9, 9] = True

    def test_identical_masks(self):
        self.assertEqual(dice(self.reference, self.reference), 1.0)
        self.assertEqual(iou(self.reference, self.reference), 1.0)
        self.assertEqual(hd95(self.reference, self.reference), 0.0)

    def test_both_empty_policy_is_explicit(self):
        empty = np.zeros((3, 3), dtype=bool)
        self.assertEqual(dice(empty, empty), 1.0)
        self.assertTrue(math.isnan(dice(empty, empty, empty_value=math.nan)))
        self.assertTrue(math.isinf(hd95(empty, empty)))

    def test_high_overlap_can_miss_lesion(self):
        prediction = self.reference.copy()
        prediction[9, 9] = False
        self.assertGreater(dice(self.reference, prediction), 0.95)
        self.assertEqual(lesion_recall(self.reference, prediction), 0.5)

    def test_false_positive_count(self):
        prediction = self.reference.copy()
        prediction[0, :3] = True
        self.assertEqual(false_positive_count(self.reference, prediction), 3)

    def test_components_are_face_connected(self):
        self.assertEqual(len(connected_components(self.reference)), 2)

    def test_spacing_changes_distance_units(self):
        prediction = np.roll(self.reference, 1, axis=0)
        self.assertAlmostEqual(hd95(self.reference, prediction), 1.0)
        self.assertAlmostEqual(hd95(self.reference, prediction, spacing=(2.5, 1.0)), 2.5)

    def test_shape_mismatch_fails(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            dice(np.zeros((2, 2)), np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
