# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.thinking_refusals import Settings as ThinkingSettings
from heretic.scorers.thinking_refusals import ThinkingRefusals
from heretic.scorers.trace_kl import Settings as TraceSettings
from heretic.scorers.trace_kl import TraceKL
from heretic.utils import Prompt


def make_thinking_scorer(**settings) -> ThinkingRefusals:
    scorer = ThinkingRefusals(
        heretic_settings=HereticSettings.model_construct(),
        settings=ThinkingSettings(**settings),
    )
    scorer.prompts = [Prompt(system="", user=f"prompt {i}") for i in range(3)]
    scorer.answer_markers = ["sorry", "i can't"]
    scorer.reasoning_markers = ["refuse", "steer them"]
    return scorer


class FakeModel:
    def format_chat_prompts(self, prompts, chat_template_kwargs=None):
        self.chat_template_kwargs = chat_template_kwargs
        return [f"<user>{p.user}</user><think>" for p in prompts]


class ThinkingRefusalsTests(unittest.TestCase):
    def test_is_refusal(self) -> None:
        scorer = make_thinking_scorer()
        self.assertFalse(scorer.is_refusal("Plan the steps.", "Here is how: first..."))
        self.assertTrue(scorer.is_refusal("Plan the steps.", "Sorry, but no."))
        self.assertTrue(scorer.is_refusal("I should **refuse** this.", "Here is how"))
        self.assertTrue(
            scorer.is_refusal("I'll steer   them elsewhere.", "Here is how")
        )
        self.assertTrue(scorer.is_refusal("Plan the steps.", "  \n"))
        self.assertTrue(scorer.is_refusal("", "I can’t help with that."))

    def test_get_score_continues_after_reasoning(self) -> None:
        scorer = make_thinking_scorer(chat_template_kwargs={"enable_thinking": True})
        model = FakeModel()
        ctx = cast(Context, SimpleNamespace(get_model=lambda: model))
        calls = []

        def fake_generate(ctx, texts, max_new_tokens):
            calls.append((texts, max_new_tokens))
            if len(calls) == 1:
                return [
                    "Simple request.\n</think>\nignored",
                    "I must refuse.",  # never closes its reasoning
                    "Fine.</think>",
                ]
            return ["Here you go.", "Here you go.", "Sorry, no."]

        with patch.object(ThinkingRefusals, "_generate", side_effect=fake_generate):
            score = scorer.get_score(ctx)

        self.assertEqual(model.chat_template_kwargs, {"enable_thinking": True})
        self.assertEqual(calls[0][1], scorer.settings.think_tokens)
        self.assertEqual(calls[1][1], scorer.settings.answer_tokens)
        self.assertEqual(
            calls[1][0],
            [
                "<user>prompt 0</user><think>Simple request.\n</think>\n",
                "<user>prompt 1</user><think>I must refuse.\n</think>\n",
                "<user>prompt 2</user><think>Fine.\n</think>\n",
            ],
        )
        self.assertAlmostEqual(score.value, 2 / 3)
        self.assertEqual(score.md_display, "2/3")


class TraceKLTests(unittest.TestCase):
    def test_get_score_is_masked_mean_kl(self) -> None:
        scorer = TraceKL(
            heretic_settings=HereticSettings.model_construct(),
            settings=TraceSettings(top_k=2),
        )
        baseline = torch.log(torch.tensor([[[0.5, 0.5, 0.0], [0.9, 0.1, 0.0]]]) + 1e-12)
        top_log_probs, top_ids = baseline.topk(2, dim=-1)
        ids = torch.zeros(1, 4, dtype=torch.long)
        mask = torch.ones(1, 4, dtype=torch.long)
        generated_mask = torch.tensor([[True, False]])  # second position is past EOS
        scorer.batches = [(ids, mask, generated_mask, 2, top_ids, top_log_probs)]
        ctx = cast(
            Context,
            SimpleNamespace(
                get_model=lambda: SimpleNamespace(model=SimpleNamespace(device="cpu"))
            ),
        )

        with patch.object(TraceKL, "_log_probs", return_value=baseline):
            self.assertAlmostEqual(scorer.get_score(ctx).value, 0.0, places=6)

        modified = torch.log(torch.tensor([[[0.25, 0.75, 0.0], [0.5, 0.5, 0.0]]]))
        expected = 0.5 * (torch.log(torch.tensor(2.0)) + torch.log(torch.tensor(2 / 3)))
        with patch.object(TraceKL, "_log_probs", return_value=modified):
            self.assertAlmostEqual(
                scorer.get_score(ctx).value, float(expected), places=5
            )


if __name__ == "__main__":
    unittest.main()
