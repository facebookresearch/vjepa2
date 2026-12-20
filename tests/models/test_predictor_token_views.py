import importlib
import unittest
from unittest import mock

import torch


class TestPredictorTokenViews(unittest.TestCase):
    def test_native_predictors_gather_from_parameter_view(self):
        for name in ["src.models.predictor", "app.vjepa_2_1.models.predictor"]:
            with self.subTest(predictor=name):
                module = importlib.import_module(name)
                model = module.VisionTransformerPredictor(
                    img_size=8,
                    patch_size=2,
                    embed_dim=12,
                    predictor_embed_dim=24,
                    depth=4,
                    num_heads=2,
                    use_mask_tokens=True,
                    use_rope=True,
                    n_output_distillation=1,
                ).eval()
                context = torch.tensor([[0, 1], [0, 1]])
                target = torch.tensor([[2, 2, 3], [2, 3, 4]])
                x = torch.randn(2, 2, 12, requires_grad=True)
                gathered = []
                apply_masks = module.apply_masks

                def observe(value, masks, *args, **kwargs):
                    gathered.append(value)
                    return apply_masks(value, masks, *args, **kwargs)

                with mock.patch.object(module, "apply_masks", side_effect=observe):
                    output = model(x, context, target)
                self.assertEqual(len(gathered), 1)
                token = model.mask_tokens[1]
                self.assertEqual(gathered[0].untyped_storage().data_ptr(), token.untyped_storage().data_ptr())
                self.assertEqual(gathered[0].untyped_storage().nbytes(), token.untyped_storage().nbytes())
                if isinstance(output, tuple):
                    output = output[0]
                output.square().sum().backward()
                self.assertIsNotNone(token.grad)
                self.assertTrue(torch.isfinite(token.grad).all())
                self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
