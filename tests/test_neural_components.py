import math
import unittest
try:
    import torch
    from torch import nn
except ImportError:
    torch = nn = None

from dupar.audio_encoder import Qwen3OmniInitializedAudioEncoder
from dupar.audio_encoder_adaptation import AdditiveLoRALinear, MultiScaleTemporalPooling, configure_audio_encoder_adaptation
from dupar.alignment import speech_text_alignment_loss


@unittest.skipUnless(torch is not None, 'Install the training extra for neural checks')
class NeuralSpecificationTests(unittest.TestCase):
    def test_loss_is_sample_weighted_and_audio_to_text(self):
        audio = torch.tensor([[1., 0.], [0., -1.]])
        text = torch.eye(2)
        loss, parts = speech_text_alignment_loss(audio, text, torch.tensor([1., 2.]), temperature=.5)
        self.assertAlmostEqual(parts['weighted_cosine'].item(), 2., places=6)
        self.assertAlmostEqual(loss.item(), 3.+math.log1p(math.exp(-2)), places=6)

    def test_pooling_uses_first_and_last_temporal_quarters(self):
        pool = MultiScaleTemporalPooling(2, 8)
        with torch.no_grad():
            pool.proj.weight.copy_(torch.eye(8)); pool.proj.bias.zero_()
        features = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2)
        expected_statistics = torch.tensor([[7., 8., 14., 15., 1., 2., 13., 14.]])
        torch.testing.assert_close(pool(features), torch.nn.functional.layer_norm(expected_statistics, (8,)))

    def test_additive_lora_initially_preserves_frozen_projection(self):
        layer = nn.Linear(3, 2)
        adapted = AdditiveLoRALinear(layer, rank=2, alpha=4)
        x = torch.randn(4, 3)
        torch.testing.assert_close(adapted(x), layer(x), atol=0, rtol=0)
        adapted(x).sum().backward()
        self.assertIsNone(layer.weight.grad)
        self.assertIsNotNone(adapted.lora_B.grad)

    def test_production_trainable_layout_without_allocating_weights(self):
        with torch.device('meta'):
            model = Qwen3OmniInitializedAudioEncoder()
            low_rank, tuned = configure_audio_encoder_adaptation(model)
            pool = MultiScaleTemporalPooling()
        self.assertEqual(len(low_rank), 144)
        self.assertEqual(sum(p.numel() for p in low_rank), 11796480)
        self.assertEqual(sum(p.numel() for p in pool.parameters()), 8391680)
        self.assertTrue(all(not p.requires_grad for name,p in model.named_parameters() if 'layers.' not in name))
        self.assertTrue(all(p.requires_grad for layer in model.layers[24:] for p in layer.parameters()))


if __name__ == '__main__':
    unittest.main()
