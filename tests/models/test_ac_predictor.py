# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from src.models.ac_predictor import vit_ac_predictor


class TestACPredictor(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.embed_dim = 64
        self.num_patches = 16
        self.predictor = vit_ac_predictor(
            img_size=(64, 64),
            patch_size=16,
            num_frames=16,
            tubelet_size=2,
            embed_dim=self.embed_dim,
            predictor_embed_dim=96,
            depth=2,
            num_heads=4,
            use_rope=True,
            is_frame_causal=True,
        ).eval()

    def test_offset_zero(self):
        B, T = 2, 3
        x = torch.randn(B, T * self.num_patches, self.embed_dim)
        actions = torch.randn(B, T, 7)
        states = torch.randn(B, T, 7)
        with torch.no_grad():
            y0 = self.predictor(x, actions, states)
            y1 = self.predictor(x, actions, states, temporal_pos_offset=0)
        self.assertEqual(y0.shape, (B, T * self.num_patches, self.embed_dim))
        torch.testing.assert_close(y0, y1, atol=0.0, rtol=0.0)

    def test_nonzero_offset(self):
        B, T = 2, 2
        x = torch.randn(B, T * self.num_patches, self.embed_dim)
        actions = torch.randn(B, T, 7)
        states = torch.randn(B, T, 7)
        with torch.no_grad():
            y0 = self.predictor(x, actions, states, temporal_pos_offset=0)
            y2 = self.predictor(x, actions, states, temporal_pos_offset=2)
        self.assertEqual(y2.shape, y0.shape)
        self.assertTrue(torch.isfinite(y2).all())
        self.assertGreater((y2 - y0).abs().max().item(), 1e-4)

    def test_checkpointing_offset(self):
        self.predictor.use_activation_checkpointing = True
        B, T = 1, 2
        x = torch.randn(B, T * self.num_patches, self.embed_dim, requires_grad=True)
        actions = torch.randn(B, T, 7)
        states = torch.randn(B, T, 7)
        y = self.predictor(x, actions, states, temporal_pos_offset=2)
        self.assertEqual(y.shape, (B, T * self.num_patches, self.embed_dim))
        y.sum().backward()
        self.assertIsNotNone(x.grad)


if __name__ == "__main__":
    unittest.main()
