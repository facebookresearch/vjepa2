import unittest
from unittest import mock

import torch

from src.masks.utils import apply_masks


class TestApplyMasks(unittest.TestCase):
    def test_read_only_indices_share_mask_storage(self):
        x = torch.arange(48.0).reshape(2, 6, 4).requires_grad_()
        masks = [torch.tensor([[0, 2, 2], [5, 1, 0]])]
        gather = torch.gather
        with mock.patch("src.masks.utils.torch.gather", wraps=gather) as observed:
            actual = apply_masks(x, masks)
        index = observed.call_args.kwargs["index"]
        self.assertEqual(index.untyped_storage().data_ptr(), masks[0].untyped_storage().data_ptr())
        self.assertEqual(index.stride(-1), 0)
        expected = torch.stack([x[b, masks[0][b]] for b in range(2)])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertEqual(x.grad[0, 2].tolist(), [2.0] * 4)

    def test_noncontiguous_and_variable_length_masks(self):
        x = torch.arange(48.0).reshape(2, 4, 6).transpose(1, 2)
        masks = [torch.tensor([[2], [4]]), torch.tensor([[0, 5], [1, 3]])]
        actual = apply_masks(x, masks, concat=False)
        for output, mask in zip(actual, masks):
            torch.testing.assert_close(output, torch.stack([x[b, mask[b]] for b in range(2)]))
        empty = apply_masks(x, [torch.empty(2, 0, dtype=torch.long)])
        self.assertEqual(empty.shape, (2, 0, 4))


if __name__ == "__main__":
    unittest.main()
