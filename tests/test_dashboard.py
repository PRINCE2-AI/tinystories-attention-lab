import json
import unittest

from tokenizers import Tokenizer, models, pre_tokenizers

from dashboard import RESULTS_PATH, build_architecture_svg, generate_cached
from src.tinyattn.model import ModelConfig, TinyStoriesLM


class DashboardTests(unittest.TestCase):
    def test_recorded_results_cover_all_architectures(self) -> None:
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        architecture_ids = {row["id"] for row in results["architectures"]}
        self.assertEqual(
            architecture_ids,
            {
                "mha",
                "gqa",
                "swa",
                "mla",
                "hybrid-interleaved",
                "hybrid-depth",
            },
        )

    def test_architecture_diagram_includes_animated_flow(self) -> None:
        svg = build_architecture_svg("hybrid-interleaved")
        self.assertIn('<meta charset="utf-8">', svg)
        self.assertIn("animate attributeName", svg)
        self.assertIn("Sliding window", svg)
        self.assertIn("Full MHA", svg)

    def test_cached_story_generation_returns_prompt_and_new_text(self) -> None:
        tokenizer = Tokenizer(
            models.WordLevel(
                {
                    "[UNK]": 0,
                    "Once": 1,
                    "upon": 2,
                    "a": 3,
                    "time": 4,
                    "<|endoftext|>": 5,
                },
                unk_token="[UNK]",
            )
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        model = TinyStoriesLM(
            ModelConfig(
                vocab_size=6,
                seq_len=12,
                d_model=16,
                n_layers=1,
                n_heads=2,
                n_kv_heads=1,
                architecture="mla",
                mla_latent_dim=4,
                window_size=2,
            )
        )
        output = generate_cached(
            model,
            tokenizer,
            prompt="Once upon",
            max_new_tokens=3,
            temperature=0.8,
            top_k=3,
        )
        self.assertTrue(output.startswith("Once upon"))

    def test_generation_rejects_context_overflow(self) -> None:
        tokenizer = Tokenizer(
            models.WordLevel({"[UNK]": 0, "Once": 1}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        model = TinyStoriesLM(
            ModelConfig(
                vocab_size=2,
                seq_len=2,
                d_model=8,
                n_layers=1,
                n_heads=2,
                n_kv_heads=1,
            )
        )
        with self.assertRaisesRegex(ValueError, "exceed context limit"):
            generate_cached(model, tokenizer, "Once", 2, 0.8, 2)


if __name__ == "__main__":
    unittest.main()
