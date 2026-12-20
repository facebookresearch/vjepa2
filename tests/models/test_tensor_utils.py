import unittest

import torch

from src.utils.tensors import repeat_interleave_batch


class TestRepeatInterleaveBatch(unittest.TestCase):
    def test_order_gradient_and_single_output_allocation(self):
        x = torch.arange(24.0).reshape(6, 4).requires_grad_()
        with torch.profiler.profile(profile_memory=True) as profile:
            actual = repeat_interleave_batch(x, 2, 3)
        expected = torch.cat([x[:2], x[:2], x[:2], x[2:4], x[2:4], x[2:4], x[4:], x[4:], x[4:]])
        torch.testing.assert_close(actual, expected)
        cats = [event for event in profile.key_averages() if event.key == "aten::cat"]
        self.assertEqual(sum(event.count for event in cats), 1)
        self.assertEqual(sum(event.cpu_memory_usage for event in cats), actual.numel() * actual.element_size())
        actual.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 3))

    def test_noncontiguous_tail_and_errors(self):
        x = torch.arange(30.0).reshape(6, 5).transpose(0, 1)
        actual = repeat_interleave_batch(x, 2, 2)
        torch.testing.assert_close(actual, torch.cat([x[:2], x[:2], x[2:4], x[2:4]]))
        for batch, repeat in [(0, 2), (2, 0), (2, -1), (6, 2)]:
            with self.subTest(batch=batch, repeat=repeat):
                with self.assertRaises((RuntimeError, ValueError, ZeroDivisionError)):
                    repeat_interleave_batch(x, batch, repeat)


if __name__ == "__main__":
    unittest.main()
