# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import MethodType, SimpleNamespace
from typing import Any, cast

import torch
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from heretic.config import QuantizationMethod
from heretic.model import Model, is_fused_experts
from heretic.modifiers.ara import (
    ARA,
    Parameters,
    Settings,
    ara_loss,
    fused_ara_losses,
    masked_mean_distances_to_knn,
    mean_distances_to_knn,
)
from heretic.utils import Prompt


def tiny_moe() -> Qwen2MoeForCausalLM:
    torch.manual_seed(0)
    config = Qwen2MoeConfig(
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
    )
    return Qwen2MoeForCausalLM(config).eval()


class FusedExpertDetectionTests(unittest.TestCase):
    def test_detects_transformers_fused_experts(self) -> None:
        tiny = tiny_moe()
        self.assertTrue(is_fused_experts(tiny.model.layers[0].mlp.experts))
        self.assertFalse(is_fused_experts(tiny.model.layers[0].mlp.shared_expert))
        self.assertFalse(is_fused_experts(None))


class MaskedKnnTests(unittest.TestCase):
    def test_matches_unbatched_knn_per_expert(self) -> None:
        torch.manual_seed(1)
        a = torch.randn(3, 5, 4)
        b = torch.randn(3, 6, 4)
        counts = [6, 4, 2]
        b_mask = torch.zeros(3, 6, dtype=torch.bool)
        for e, n in enumerate(counts):
            b_mask[e, :n] = True
        result = masked_mean_distances_to_knn(a, b, b_mask, k=3)
        for e, n in enumerate(counts):
            expected = mean_distances_to_knn(a[e], b[e, :n], min(3, n))
            torch.testing.assert_close(result[e], expected)

    def test_fused_losses_match_ara_loss_per_expert(self) -> None:
        torch.manual_seed(2)
        parameters = Parameters(
            start_layer_index=0,
            end_layer_index=1,
            preserve_good_behavior_weight=0.3,
            steer_bad_behavior_weight=0.01,
            overcorrect_relative_weight=0.9,
            neighbor_count=2,
        )
        good_counts, bad_counts = [5, 3], [4, 6]
        good_mask = torch.zeros(2, 5, dtype=torch.bool)
        bad_mask = torch.zeros(2, 6, dtype=torch.bool)
        for e in range(2):
            good_mask[e, : good_counts[e]] = True
            bad_mask[e, : bad_counts[e]] = True
        good, new_good = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
        bad, new_bad = torch.randn(2, 6, 4), torch.randn(2, 6, 4)

        losses = fused_ara_losses(
            good, bad, good_mask, bad_mask, new_good, new_bad, parameters
        )
        for e in range(2):
            g, b = good_counts[e], bad_counts[e]
            expected = ara_loss(
                good[e, :g], bad[e, :b], new_good[e, :g], new_bad[e, :b], parameters
            )
            torch.testing.assert_close(losses[e], expected)


class FusedExpertModificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tiny = tiny_moe()
        holder = Model.__new__(Model)
        holder.model = self.tiny
        holder.settings = cast(
            Any,
            SimpleNamespace(batch_size=8, quantization=QuantizationMethod.NONE),
        )
        tiny = self.tiny
        torch.manual_seed(3)
        self.ids = {
            "good": torch.randint(1, 64, (6, 5)),
            "bad": torch.randint(1, 64, (6, 5)),
        }

        def generate(self_: Model, prompts: list[Prompt], **kwargs: Any) -> Any:
            ids = self.ids[prompts[0].user]
            return {"input_ids": ids}, tiny(ids, use_cache=False)

        holder.generate = MethodType(generate, holder)  # ty: ignore[invalid-assignment]
        self.holder = holder
        self.good = [Prompt(system="", user="good")] * 6
        self.bad = [Prompt(system="", user="bad")] * 6

    def test_fused_expert_io_is_final_token_routing(self) -> None:
        io = self.holder.get_fused_expert_io(self.good)
        self.assertEqual(len(io), 2)
        for layer_index in range(2):
            entry = io[layer_index]
            assert entry is not None
            hidden_states, top_k_index = entry
            self.assertEqual(tuple(hidden_states.shape), (6, 16))
            self.assertEqual(tuple(top_k_index.shape), (6, 2))

        # The captured routing must match the router applied to the captured input.
        layer: Any = self.tiny.model.layers[0]
        hidden_states, top_k_index = cast(tuple, io[0])
        _, _, expected_index = layer.mlp.gate(hidden_states)
        torch.testing.assert_close(top_k_index, expected_index.cpu())

    def make_ara(self) -> ARA:
        ara = ARA.__new__(ARA)
        ara.settings = Settings(fused_experts=True, lora_rank=4, n_optimization_steps=2)
        ara.fused_expert_backups = {}
        ara.good_fused_expert_io = self.holder.get_fused_expert_io(self.good)
        ara.bad_fused_expert_io = self.holder.get_fused_expert_io(self.bad)
        return ara

    def test_modifies_routed_experts_and_reset_restores_exactly(self) -> None:
        ara = self.make_ara()
        parameters = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.2,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=1.0,
            neighbor_count=2,
        )
        layer: Any = self.tiny.model.layers[1]
        original = layer.mlp.experts.down_proj.detach().clone()
        original_gate_up = layer.mlp.experts.gate_up_proj.detach().clone()

        good_index = cast(tuple, ara.good_fused_expert_io[1])[1]
        bad_index = cast(tuple, ara.bad_fused_expert_io[1])[1]
        routed = [
            e for e in range(4) if (good_index == e).any() and (bad_index == e).any()
        ]
        self.assertTrue(routed)

        ara._modify_fused_experts(
            self.holder, 1, parameters, torch.Generator().manual_seed(0)
        )

        modified = layer.mlp.experts.down_proj.detach()
        for e in range(4):
            changed = not torch.equal(modified[e], original[e])
            self.assertEqual(changed, e in routed, f"expert {e}")
        torch.testing.assert_close(layer.mlp.experts.gate_up_proj, original_gate_up)
        self.assertIn(1, ara.fused_expert_backups)

        # Restore exactly, as the fast reset path does.
        holder: Any = self.holder
        holder.reset_model = lambda: True
        ara.reset_model(cast(Any, SimpleNamespace(get_model=lambda: holder)))
        self.assertTrue(torch.equal(layer.mlp.experts.down_proj, original))
        self.assertEqual(ara.fused_expert_backups, {})


if __name__ == "__main__":
    unittest.main()
