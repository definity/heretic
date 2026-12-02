# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import Any, cast

import torch
from peft import LoraConfig, get_peft_model
from test_ara_fused_experts import FusedExpertModificationTests
from torch import linalg as LA

from heretic.modifiers.ara import ARA, Parameters, Settings


class DoraMatchesObjectiveTests(unittest.TestCase):
    def test_dora_forward_and_merge_equal_row_renormalized_weight(self) -> None:
        # The ARA objective with preserve_row_magnitudes computes
        #   bias + (x @ (W + BA).T) * ||W||_row / ||W + BA||_row.
        # A DoRA adapter on an untrained magnitude must give the same output,
        # and merging it must give the row-renormalized weight.
        torch.manual_seed(0)
        linear = torch.nn.Linear(12, 8, bias=True)
        W = linear.weight.detach().clone()
        bias = linear.bias.detach().clone()
        base = torch.nn.Sequential(linear)
        config = LoraConfig(
            r=4, lora_alpha=4, target_modules=["0"], lora_dropout=0, use_dora=True
        )
        peft_model: Any = get_peft_model(base, config)
        layer = peft_model.base_model.model[0]
        torch.testing.assert_close(
            layer.lora_magnitude_vector["default"].weight, LA.vector_norm(W, dim=1)
        )
        with torch.no_grad():
            A = torch.randn_like(layer.lora_A["default"].weight)
            B = torch.randn_like(layer.lora_B["default"].weight)
            layer.lora_A["default"].weight.copy_(A)
            layer.lora_B["default"].weight.copy_(B)

        x = torch.randn(5, 12)
        W_eff = W + B @ A
        scale = LA.vector_norm(W, dim=1) / LA.vector_norm(W_eff, dim=1)
        expected = (x @ W_eff.T) * scale + bias
        peft_model.eval()
        with torch.no_grad():
            torch.testing.assert_close(peft_model(x), expected)

        merged = peft_model.merge_and_unload()
        torch.testing.assert_close(merged[0].weight, W_eff * scale[:, None])
        torch.testing.assert_close(merged[0].bias, bias)


class FusedExpertRowMagnitudeTests(FusedExpertModificationTests):
    def make_ara(self, apply_row_magnitudes: bool = False) -> ARA:
        ara = super().make_ara()
        ara.settings = Settings(
            fused_experts=True,
            lora_rank=4,
            n_optimization_steps=2,
            apply_row_magnitudes=apply_row_magnitudes,
        )
        return ara

    def modify(self, apply_row_magnitudes: bool) -> tuple[torch.Tensor, torch.Tensor]:
        ara = self.make_ara(apply_row_magnitudes)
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
        ara._modify_fused_experts(
            self.holder, 1, parameters, torch.Generator().manual_seed(0)
        )
        modified = layer.mlp.experts.down_proj.detach().clone()
        with torch.no_grad():
            layer.mlp.experts.down_proj.copy_(original)
        return original, modified

    def test_applied_weight_is_row_renormalized(self) -> None:
        original, plain = self.modify(apply_row_magnitudes=False)
        _, normalized = self.modify(apply_row_magnitudes=True)
        changed = [
            e
            for e in range(original.shape[0])
            if not torch.equal(plain[e], original[e])
        ]
        self.assertTrue(changed)
        for e in range(original.shape[0]):
            if e not in changed:
                self.assertTrue(torch.equal(normalized[e], original[e]))
                continue
            # Same optimization, so the normalized weight is the plain one with
            # each output row rescaled to the original row norm.
            scale = LA.vector_norm(original[e], dim=1) / LA.vector_norm(plain[e], dim=1)
            torch.testing.assert_close(normalized[e], plain[e] * scale[:, None])
            torch.testing.assert_close(
                LA.vector_norm(normalized[e], dim=1), LA.vector_norm(original[e], dim=1)
            )


class SettingValidationTests(unittest.TestCase):
    def test_requires_preserve_row_magnitudes(self) -> None:
        ara = ARA.__new__(ARA)
        ara.settings = Settings(
            preserve_row_magnitudes=False, apply_row_magnitudes=True
        )
        with self.assertRaises(ValueError):
            ara.init(cast(Any, type("Ctx", (), {"get_model": lambda self: None})()))


if __name__ == "__main__":
    unittest.main()
