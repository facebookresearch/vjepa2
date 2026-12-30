# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace

from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule


class TestCosineSchedules(unittest.TestCase):
    def test_lr_stays_at_final_value_after_warmup_and_decay(self):
        optimizer = SimpleNamespace(param_groups=[{}])
        schedule = WarmupCosineSchedule(optimizer, warmup_steps=2, start_lr=0.0, ref_lr=1.0, T_max=4, final_lr=0.2)

        for expected in (0.5, 1.0, 0.6, 0.2, 0.2, 0.2):
            self.assertAlmostEqual(schedule.step(), expected)
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], expected)

    def test_weight_decay_stays_at_final_value_in_both_directions(self):
        for start, final in ((0.1, 0.5), (0.5, 0.1)):
            with self.subTest(start=start, final=final):
                excluded = {"WD_exclude": True, "weight_decay": 0.0}
                optimizer = SimpleNamespace(param_groups=[{}, excluded])
                schedule = CosineWDSchedule(optimizer, ref_wd=start, T_max=2, final_wd=final)

                for expected in (0.3, final, final, final):
                    self.assertAlmostEqual(schedule.step(), expected)
                    self.assertAlmostEqual(optimizer.param_groups[0]["weight_decay"], expected)
                    self.assertEqual(excluded["weight_decay"], 0.0)
