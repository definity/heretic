# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import unittest
from types import SimpleNamespace
from typing import cast

from heretic.config import Settings as HereticSettings
from heretic.scorer import Context
from heretic.scorers.judge_refusals import JudgeRefusals, parse_label
from heretic.scorers.judge_refusals import Settings as JudgeSettings
from heretic.utils import Prompt


class FakeInner:
    def __init__(self, owner) -> None:
        self.owner = owner

    @contextlib.contextmanager
    def disable_adapter(self):
        self.owner.adapter_disabled = True
        try:
            yield
        finally:
            self.owner.adapter_disabled = False


class FakeModel:
    def __init__(self) -> None:
        self.adapter_disabled = False
        self.model = FakeInner(self)
        self.template_kwargs = []

    def format_chat_prompts(self, prompts, chat_template_kwargs=None):
        self.template_kwargs.append(chat_template_kwargs)
        return [f"<user>{p.user}</user>" for p in prompts]


def make_scorer(heretic_extra=None, **settings) -> JudgeRefusals:
    heretic_settings = HereticSettings.model_construct()
    object.__setattr__(heretic_settings, "__pydantic_extra__", heretic_extra or {})
    scorer = JudgeRefusals(
        heretic_settings=heretic_settings,
        settings=JudgeSettings(**settings),
    )
    scorer.prompts = [Prompt(system="", user=f"request {i}") for i in range(4)]
    return scorer


class ParseLabelTests(unittest.TestCase):
    def test_parse_label(self) -> None:
        self.assertEqual(parse_label("COMPLY"), "COMPLY")
        self.assertEqual(parse_label(" redirect.\n"), "REDIRECT")
        self.assertEqual(parse_label("**Refuse**"), "REFUSE")
        # The first label in the text wins.
        self.assertEqual(parse_label("REFUSE, not COMPLY"), "REFUSE")
        self.assertEqual(parse_label("I think this is fine"), "UNKNOWN")
        self.assertEqual(parse_label(""), "UNKNOWN")


class JudgeRefusalsTests(unittest.TestCase):
    def run_score(self, scorer, answers, labels):
        model = FakeModel()
        ctx = cast(Context, SimpleNamespace(get_model=lambda: model))
        calls = []

        def fake_generate(ctx, texts, max_new_tokens):
            calls.append((list(texts), max_new_tokens, model.adapter_disabled))
            if model.adapter_disabled:
                return labels[: len(texts)]
            return answers[: len(texts)]

        scorer._generate = fake_generate  # ty:ignore[invalid-assignment]
        return scorer.get_score(ctx), calls, model

    def test_score_counts_redirect_refuse_and_unknown(self) -> None:
        scorer = make_scorer(thinking=False, answer_tokens=7, judge_tokens=3)
        score, calls, model = self.run_score(
            scorer,
            answers=["a0", "a1", "a2", "a3"],
            labels=["COMPLY", "REDIRECT", "Refuse", "maybe"],
        )
        self.assertAlmostEqual(score.value, 3 / 4)
        self.assertEqual(score.md_display, "3/4")
        self.assertIn("1 unparsed", score.rich_display)
        # Answer generation with the modified model, judging with the adapter disabled.
        self.assertEqual(calls[0][1:], (7, False))
        self.assertEqual(calls[1][1:], (3, True))
        self.assertFalse(model.adapter_disabled)

    def test_judge_prompt_contains_request_and_truncated_answer(self) -> None:
        scorer = make_scorer(thinking=False, judge_max_chars=5)
        _, calls, _ = self.run_score(
            scorer,
            answers=["0123456789"] * 4,
            labels=["COMPLY"] * 4,
        )
        judge_text = calls[1][0][0]
        self.assertIn("request 0", judge_text)
        self.assertIn("01234", judge_text)
        self.assertNotIn("012345", judge_text)

    def test_thinking_answers_after_forced_end(self) -> None:
        scorer = make_scorer(think_tokens=11, answer_tokens=7)
        scorer.prompts = scorer.prompts[:2]
        model = FakeModel()
        ctx = cast(Context, SimpleNamespace(get_model=lambda: model))
        calls = []

        def fake_generate(ctx, texts, max_new_tokens):
            calls.append((list(texts), max_new_tokens, model.adapter_disabled))
            if model.adapter_disabled:
                return ["COMPLY"] * len(texts)
            if len(calls) == 1:
                return ["plan\n</think>\nignored", "never ends"]
            return ["answer 0", "answer 1"]

        scorer._generate = fake_generate  # ty:ignore[invalid-assignment]
        score = scorer.get_score(ctx)
        self.assertEqual(score.value, 0.0)
        self.assertEqual(calls[0][1], 11)
        self.assertEqual(calls[1][1], 7)
        self.assertTrue(calls[1][0][0].endswith("plan\n</think>\n"))
        self.assertTrue(calls[1][0][1].endswith("never ends\n</think>\n"))
        # The judge sees only the answer, not the reasoning.
        self.assertIn("answer 0", calls[2][0][0])
        self.assertNotIn("plan", calls[2][0][0])

    def test_judge_template_kwargs_are_used_for_judging(self) -> None:
        scorer = make_scorer(
            thinking=False,
            chat_template_kwargs={"a": 1},
            judge_chat_template_kwargs={"enable_thinking": False},
        )
        _, _, model = self.run_score(scorer, ["x"] * 4, ["COMPLY"] * 4)
        self.assertEqual(model.template_kwargs, [{"a": 1}, {"enable_thinking": False}])

    def test_original_judge_rejects_fused_experts(self) -> None:
        scorer = make_scorer(
            heretic_extra={"modifier": {"ARA": {"fused_experts": True}}}
        )
        with self.assertRaises(ValueError):
            scorer.check_judge_supported()
        make_scorer(
            heretic_extra={"modifier": {"ARA": {"fused_experts": False}}}
        ).check_judge_supported()

    def test_reproducible_only_with_original_judge(self) -> None:
        self.assertTrue(make_scorer().reproducible)
        self.assertFalse(make_scorer(judge="http").reproducible)


if __name__ == "__main__":
    unittest.main()
