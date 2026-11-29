import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.preprocessor import extract_features, features, process, read_pair
from src.evaluate import evaluate_cnn, metrics
from src.data_loader import held_out, split_training


class PreprocessingTests(unittest.TestCase):
    def test_texture_and_shape_ignore_background(self):
        mask = np.zeros((6, 6), bool)
        mask[:2, :2] = mask[4:, 4:] = True
        image = np.full(mask.shape, 80, np.uint8)
        image[mask] = [0, 4] * 4
        result = features(image, mask, "slice_3.png")
        image[~mask] = 255
        self.assertEqual(result, features(image, mask, "slice_3.png"))
        self.assertEqual(result["area"], 8)
        self.assertEqual(result["perimeter"], 8)
        self.assertEqual(result["contrast"], 16)
        self.assertEqual(result["mean_intensity"], 2)
        self.assertEqual(len(result) - 2, 15)

    def test_binary_encodings_and_invalid_pairs(self):
        with TemporaryDirectory() as temp:
            img, mask = (Path(temp) / n for n in ("img_1.png", "mask.png"))
            pixels = np.ones((4, 4), np.uint8)
            cv2.imwrite(str(img), pixels)
            self.assertIsNone(extract_features(img, mask))
            for scale in (1, 255):
                cv2.imwrite(str(mask), pixels * scale)
                self.assertEqual(extract_features(img, mask)["area"], 16)
            for bad, reason in [(pixels * 0, "empty mask"), (pixels[:2], "dimensions")]:
                cv2.imwrite(str(mask), bad)
                with self.assertRaisesRegex(ValueError, reason):
                    read_pair(img, mask)
            mask.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "unreadable"):
                read_pair(img, mask)
            with self.assertRaisesRegex(ValueError, "no horizontal"):
                features(pixels, np.eye(4, dtype=bool), img.name)

    def test_skip_report_survives_empty_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "kepek").mkdir()
            (root / "kepek" / "image_2.png").touch()
            with self.assertRaises(ValueError):
                process(root, root / "features.csv", root)
            report = json.loads((root / "preprocessing.json").read_text())
            self.assertEqual(report["skipped"][0]["reason"], "missing mask")


class EvaluationTests(unittest.TestCase):
    def test_order_and_summary(self):
        result = metrics([2, 2, 1], [1, 2, 1], [2, 1, 3], ["two", "one", "three"])
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(result["accuracy"], 2/3)
        self.assertAlmostEqual(result["macro_f1-score"], 4/9)
        for truth, predicted in [([1], []), ([3], [1])]:
            with self.assertRaises(ValueError):
                metrics(truth, predicted, [1, 2], ["one", "two"])

    def test_disjoint_reproducible_partitions(self):
        records = [(f"image{i}", i % 2, str(i // 2)) for i in range(40)]
        train, val = split_training(records)
        self.assertEqual((train, val), split_training(records))
        self.assertEqual(len(val), 8)
        self.assertFalse({r[2] for r in train} & {r[2] for r in val})
        test = [records[0], ("new", 1, "new"), ("copy", 1, "new")]
        kept, audit = held_out(test, {r[2] for r in records})
        self.assertEqual(kept, test[1:2])
        self.assertEqual(audit["overlaps_with_original_training"], 1)
        self.assertEqual(audit["repeated_within_remaining_test"], 1)


    def test_cnn_labels_follow_the_image_batch(self):
        class BrightnessModel:
            output_shape = (None, 2)

            def __call__(self, images, training=False):
                means = np.mean(images, axis=(1, 2, 3))
                return np.stack([255 - means, means], axis=1)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            names = ["dark", "light"]
            for name, value in zip(names, [0, 255]):
                directory = root / "Testing" / name
                directory.mkdir(parents=True)
                cv2.imwrite(str(directory / "slice.png"), np.full((6, 6), value, np.uint8))
            (root / "training_hashes.json").write_text("[]")
            with patch("src.evaluate.FOUR_CLASS", root):
                with self.assertRaisesRegex(ValueError, "Class folders"):
                    evaluate_cnn(BrightnessModel(), names[::-1], root)
                evaluate_cnn(BrightnessModel(), names, root)
            result = json.loads((root / "metrics.json").read_text())
            self.assertEqual(result["class_order"], names)
            self.assertEqual(result["confusion_matrix"], [[1, 0], [0, 1]])
