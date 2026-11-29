import unittest

import torch

from src.tinyattn.model import (
    CausalAttention,
    ModelConfig,
    TinyStoriesLM,
    attention_schedule,
)


class TinyStoriesModelTests(unittest.TestCase):
    def make_config(self, architecture: str) -> ModelConfig:
        return ModelConfig(
            vocab_size=128,
            seq_len=16,
            d_model=32,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            architecture=architecture,  # type: ignore[arg-type]
            window_size=4,
            mla_latent_dim=8,
        )

    def test_attention_variants_return_logits_and_loss(self) -> None:
        for architecture in (
            "mha",
            "gqa",
            "mla",
            "swa",
            "hybrid-interleaved",
            "hybrid-depth",
        ):
            with self.subTest(architecture=architecture):
                model = TinyStoriesLM(self.make_config(architecture))
                tokens = torch.randint(0, 128, (2, 12))
                logits, loss = model(tokens, tokens)
                self.assertEqual(logits.shape, (2, 12, 128))
                self.assertIsNotNone(loss)
                self.assertTrue(torch.isfinite(loss).item())

    def test_attention_schedules_have_expected_layers(self) -> None:
        interleaved = attention_schedule(self.make_config("hybrid-interleaved"))
        depth = attention_schedule(self.make_config("hybrid-depth"))
        self.assertEqual(interleaved, ["swa", "swa", "swa", "mha"])
        self.assertEqual(depth, ["swa", "swa", "mha", "mha"])

    def test_swa_uses_full_key_value_heads(self) -> None:
        model = TinyStoriesLM(self.make_config("swa"))
        attention = model.blocks[0].attention
        if not isinstance(attention, CausalAttention):
            self.fail("SWA should use CausalAttention")
        self.assertEqual(attention.n_kv_heads, self.make_config("swa").n_heads)

    def test_cached_decode_matches_full_sequence_logits(self) -> None:
        for architecture in (
            "mha",
            "gqa",
            "mla",
            "swa",
            "hybrid-interleaved",
            "hybrid-depth",
        ):
            with self.subTest(architecture=architecture):
                torch.manual_seed(19)
                model = TinyStoriesLM(self.make_config(architecture)).eval()
                tokens = torch.randint(0, 128, (2, 9))
                with torch.inference_mode():
                    _, cache = model.forward_with_cache(tokens[:, :-1])
                    cached_logits, _ = model.decode_step(
                        tokens[:, -1:], position=8, caches=cache
                    )
                    full_logits, _ = model(tokens)
                torch.testing.assert_close(
                    cached_logits[:, -1], full_logits[:, -1], rtol=1e-4, atol=1e-4
                )

    def test_future_tokens_do_not_change_earlier_logits(self) -> None:
        for architecture in (
            "mha",
            "gqa",
            "mla",
            "swa",
            "hybrid-interleaved",
            "hybrid-depth",
        ):
            with self.subTest(architecture=architecture):
                torch.manual_seed(7)
                model = TinyStoriesLM(self.make_config(architecture)).eval()
                first = torch.randint(0, 128, (1, 8))
                changed_future = first.clone()
                changed_future[:, 4:] = (changed_future[:, 4:] + 1) % 128
                with torch.no_grad():
                    first_logits, _ = model(first)
                    changed_logits, _ = model(changed_future)
                torch.testing.assert_close(first_logits[:, :4], changed_logits[:, :4])

    def test_model_rejects_context_longer_than_config(self) -> None:
        model = TinyStoriesLM(self.make_config("mha"))
        with self.assertRaisesRegex(ValueError, "exceeds configured seq_len"):
            model(torch.ones((1, 17), dtype=torch.long))

    def test_initial_loss_is_in_a_reasonable_range(self) -> None:
        torch.manual_seed(7)
        model = TinyStoriesLM(self.make_config("mha"))
        tokens = torch.randint(0, 128, (2, 12))
        _, loss = model(tokens, tokens)
        self.assertIsNotNone(loss)
        self.assertLess(loss.item(), 12.0)


if __name__ == "__main__":
    unittest.main()
