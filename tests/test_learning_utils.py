import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from losses import binary_cross_entropy_with_logits, soft_dice_loss, tversky_loss
from patches import extract_patch, sample_centers
from preprocessing import ct_window, random_flip, remap_labels, zscore
from reporting import summarize_cases
from splits import assert_disjoint, grouped_kfold


class PreprocessingTests(unittest.TestCase):
    def test_ct_window_bounds(self):
        result = ct_window(np.array([-200, 0, 200]), level=0, width=200)
        np.testing.assert_allclose(result, [0, 0.5, 1])

    def test_zscore_uses_mask_statistics(self):
        image = np.array([0, 10, 20, 100], dtype=float)
        mask = np.array([0, 1, 1, 0], dtype=bool)
        result = zscore(image, mask=mask)
        np.testing.assert_allclose(result[mask], [-1, 1])

    def test_label_remap_rejects_unknown(self):
        with self.assertRaisesRegex(ValueError, "unmapped labels"):
            remap_labels(np.array([0, 2]), {0: 0, 1: 1})

    def test_flip_keeps_image_and_mask_aligned(self):
        image = np.arange(9).reshape(3, 3)
        mask = image > 5
        flipped_image, flipped_mask = random_flip(
            image, mask, axis=1, probability=1, rng=np.random.default_rng(1)
        )
        np.testing.assert_array_equal(flipped_mask, flipped_image > 5)


class TrainingUtilityTests(unittest.TestCase):
    def test_good_logits_have_lower_losses(self):
        target = np.array([0, 0, 1, 1])
        good = np.array([-4, -4, 4, 4])
        bad = -good
        self.assertLess(binary_cross_entropy_with_logits(good, target), binary_cross_entropy_with_logits(bad, target))
        self.assertLess(soft_dice_loss(good, target), soft_dice_loss(bad, target))
        self.assertLess(tversky_loss(good, target), tversky_loss(bad, target))

    def test_patch_padding_and_positive_sampling(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[0, 0] = True
        patch = extract_patch(mask, (0, 0), (3, 3))
        self.assertEqual(patch.shape, (3, 3))
        self.assertTrue(patch[1, 1])
        centers = sample_centers(mask, 10, positive_fraction=0.5, rng=np.random.default_rng(2))
        self.assertEqual(sum(mask[center] for center in centers), 5)

    def test_grouped_split_has_no_leakage(self):
        patient_ids = ["p1", "p1", "p2", "p3", "p4", "p5"]
        folds = grouped_kfold(patient_ids, folds=2)
        assert_disjoint(*folds)
        self.assertEqual(set().union(*map(set, folds)), set(patient_ids))

    def test_reporting_keeps_worst_case(self):
        records = [
            {"case_id": "a", "size": "small", "dice": 0.2},
            {"case_id": "b", "size": "small", "dice": 0.8},
        ]
        summary = summarize_cases(records, "dice", "size")
        self.assertEqual(summary["small"]["worst_case"], "a")
        self.assertEqual(summary["small"]["median"], 0.5)


if __name__ == "__main__":
    unittest.main()
