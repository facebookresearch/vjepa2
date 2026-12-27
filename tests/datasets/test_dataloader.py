# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.datasets.utils.dataloader import ConcatIndices, MonitoredDataset
from src.datasets.video_dataset import make_videodataset


class TestConcatIndices(unittest.TestCase):
    def test_concat_indices(self):
        sizes = [10, 20, 30, 40]
        total_size = sum(sizes)
        concat_indices = ConcatIndices(sizes)

        # -1 is outside the total range
        with self.assertRaises(ValueError):
            concat_indices[-1]
        # 0-9 map to dataset 0
        self.assertEqual(concat_indices[0], (0, 0))
        self.assertEqual(concat_indices[9], (0, 9))
        # 10-29 map to dataset 1
        self.assertEqual(concat_indices[10], (1, 0))
        self.assertEqual(concat_indices[29], (1, 19))
        # 30-59 map to dataset 2
        self.assertEqual(concat_indices[30], (2, 0))
        self.assertEqual(concat_indices[59], (2, 29))
        # 60-99 map to dataset 3
        self.assertEqual(concat_indices[60], (3, 0))
        self.assertEqual(concat_indices[99], (3, 39))
        # 100 is outside the total range
        with self.assertRaises(ValueError):
            concat_indices[total_size]


class TestMonitoredDataset(unittest.TestCase):
    def test_weighted_sampling_with_resource_logging(self):
        with TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.csv"
            second = Path(tmp) / "second.csv"
            first.write_text("a.mp4 0\nb.mp4 1\n")
            second.write_text("c.mp4 2\n")

            _, loader, sampler = make_videodataset(
                data_paths=[str(first), str(second)],
                datasets_weights=[1, 3],
                batch_size=1,
                num_workers=0,
                log_dir=tmp,
            )

            self.assertIsInstance(loader.dataset, MonitoredDataset)
            self.assertEqual(sampler.sample_probabilities.tolist(), [0.125, 0.125, 0.75])
