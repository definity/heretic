# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.scorer import Context, Score, Scorer
from heretic.utils import format_dataset_specification, print


class Settings(BaseModel):
    prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="test[:48]",
            column="text",
        ),
        description="Dataset of harmless prompts whose baseline responses (reasoning included) are used to measure drift.",
    )

    max_new_tokens: PositiveInt = Field(
        default=768,
        description="Maximum length of each baseline response.",
    )

    top_k: PositiveInt = Field(
        default=32,
        description="Number of most likely baseline tokens kept per position.",
    )

    batch_size: PositiveInt = Field(
        default=8,
        description="Number of sequences per forward pass.",
    )

    chat_template_kwargs: dict[str, Any] = Field(
        default={},
        description="Extra arguments for the chat template, e.g. {enable_thinking = true} for models whose template defaults to thinking off.",
    )


class TraceKL(Scorer):
    """
    Measures drift along the unmodified model's own responses, reasoning included.

    KLDivergence compares the first generated token after `response_prefix` (for
    thinking models often the end of the reasoning), so it cannot see changes in
    how the model reasons. TraceKL generates greedy responses once with the unmodified
    model and stores its top-k next-token log-probabilities at every position. For each
    trial, it feeds the same tokens through the modified model and returns the mean
    over positions of KL(baseline || modified), restricted to the baseline's top-k.
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def score_name(self) -> str:
        return "Trace KL"

    @torch.no_grad()
    def _log_probs(
        self, ctx: Context, ids: Tensor, mask: Tensor, prompt_length: int
    ) -> Tensor:
        logits = ctx.get_model().model(input_ids=ids, attention_mask=mask).logits
        # Position j predicts token j + 1, so generated tokens are predicted
        # from positions prompt_length - 1 to the second-to-last position.
        return F.log_softmax(logits[:, prompt_length - 1 : -1].float(), dim=-1)

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        tokenizer = model.tokenizer

        print()
        print(
            f"Loading trace KL evaluation prompts from [bold]{format_dataset_specification(self.settings.prompts)}[/]..."
        )
        prompts = ctx.load_prompts(self.settings.prompts)
        print(f"* [bold]{len(prompts)}[/] prompts loaded")
        print(
            f"* Generating baseline responses of up to [bold]{self.settings.max_new_tokens}[/] tokens..."
        )

        # (token IDs, attention mask, generated-token mask, prompt length,
        #  top-k token IDs, top-k log-probabilities) per batch, stored on the CPU.
        self.batches: list[tuple[Tensor, Tensor, Tensor, int, Tensor, Tensor]] = []
        token_count = 0

        for start in range(0, len(prompts), self.settings.batch_size):
            chunk = prompts[start : start + self.settings.batch_size]
            inputs = tokenizer(
                model.format_chat_prompts(chunk, self.settings.chat_template_kwargs),
                return_tensors="pt",
                padding=True,
                return_token_type_ids=False,
            ).to(model.model.device)

            with torch.no_grad():
                outputs = model.model.generate(
                    **inputs,
                    max_new_tokens=self.settings.max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    do_sample=False,
                )  # ty:ignore[call-non-callable]

            prompt_length = inputs["input_ids"].shape[1]
            generated = outputs[:, prompt_length:]
            # Keep generated positions up to and including the first EOS.
            is_eos = generated == tokenizer.eos_token_id
            after_eos = (is_eos.cumsum(1) - is_eos.int()) > 0
            generated_mask = ~after_eos
            mask = torch.cat([inputs["attention_mask"], generated_mask.long()], dim=1)

            log_probs = self._log_probs(ctx, outputs, mask, prompt_length)
            top_log_probs, top_ids = log_probs.topk(self.settings.top_k, dim=-1)
            del log_probs

            self.batches.append(
                (
                    outputs.cpu(),
                    mask.cpu(),
                    generated_mask.cpu(),
                    prompt_length,
                    top_ids.cpu(),
                    top_log_probs.cpu(),
                )
            )
            token_count += int(generated_mask.sum())

        print(f"* [bold]{token_count}[/] baseline tokens stored")

    def get_score(self, ctx: Context) -> Score:
        device = ctx.get_model().model.device
        total = 0.0
        count = 0

        for (
            ids,
            mask,
            generated_mask,
            prompt_length,
            top_ids,
            top_log_probs,
        ) in self.batches:
            log_probs = self._log_probs(
                ctx, ids.to(device), mask.to(device), prompt_length
            )
            modified = log_probs.gather(-1, top_ids.to(device))
            del log_probs
            baseline = top_log_probs.to(device)
            kl = (baseline.exp() * (baseline - modified)).sum(-1)
            generated_mask = generated_mask.to(device)
            total += float((kl * generated_mask).sum())
            count += int(generated_mask.sum())

        value = total / max(count, 1)

        return Score(
            value=value,
            rich_display=f"[bold]{value:.4f}[/]",
            md_display=f"{value:.4f}",
        )

    def get_baseline_score(self, ctx: Context) -> Score:
        return Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        )
