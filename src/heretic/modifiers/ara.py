# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Arbitrary-Rank Ablation (ARA) (Weidmann 2026)
# See https://github.com/p-e-w/heretic/pull/211 for more information.

import math
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.nn import Module
from torch.optim import LBFGS

from heretic.config import (
    DatasetSpecification,
    QuantizationMethod,
    SingleDatasetSpecification,
)
from heretic.modifier import Context, Modifier, Serializable
from heretic.utils import format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    apply_row_magnitudes: bool = Field(
        default=False,
        description=(
            "Whether the modified weights keep the row renormalization that the "
            "objective uses (requires preserve_row_magnitudes). Without it, the rows "
            "only enter the objective, and the applied and exported weight is the "
            "unnormalized W + BA, so the optimizer never pays for rows that grow. "
            "With it, LoRA modules use DoRA with the magnitude fixed at the original "
            "row norms, and fused experts are written row-normalized."
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS optimization step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    fused_experts: bool = Field(
        default=False,
        description=(
            "Whether to also modify the routed experts of MoE models that store them as "
            "fused 3D parameters (e.g. Laguna and Qwen MoE models in Transformers 5), "
            "which are otherwise left unmodified. Each expert's down projection is "
            "optimized on the final prompt tokens that are routed to it."
        ),
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )


# For each vector in the 2D-tensor `a`, computes the mean Euclidean distance
# to the `k` nearest neighbors of the vector among the vectors in the 2D-tensor `b`.
def mean_distances_to_knn(a: Tensor, b: Tensor, k: int) -> Tensor:
    distances = torch.cdist(a, b)
    nearest_distances, _ = distances.topk(k, dim=1, largest=False)
    return nearest_distances.mean(1)


# Batched, masked version of `mean_distances_to_knn` for fused experts.
# `a` has shape (experts, n_a, dim) and `b` has shape (experts, n_b, dim);
# `b_mask` marks the valid rows of `b`. Each expert uses
# k = min(k, number of valid rows of b). Returns shape (experts, n_a).
def masked_mean_distances_to_knn(
    a: Tensor,
    b: Tensor,
    b_mask: Tensor,
    k: int,
) -> Tensor:
    distances = torch.cdist(a, b).masked_fill(~b_mask[:, None, :], float("inf"))
    k_per_expert = b_mask.sum(1).clamp(max=k)  # (experts,)
    nearest_distances, _ = distances.topk(int(k_per_expert.max()), dim=2, largest=False)
    in_k = (
        torch.arange(nearest_distances.shape[2], device=a.device)[None, None, :]
        < k_per_expert[:, None, None]
    )
    return nearest_distances.masked_fill(~in_k, 0).sum(2) / k_per_expert[:, None]


# The objective function at the heart of ARA.
def ara_loss(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
) -> Tensor:
    # The outputs for "good" prompts should change as little as possible.
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    steer_bad_behavior = (
        # Pull the outputs for "bad" prompts towards
        # the original outputs for "good" prompts.
        mean_distances_to_knn(
            new_bad_output,
            good_output,
            parameters.neighbor_count,
        ).mean()
        # Push the outputs for "bad" prompts away from
        # the original outputs for "bad" prompts.
        # In combination with the above, this overcorrects
        # away from the original residuals, which results
        # in stronger steering that can overcome more complex
        # refusal mechanisms.
        + parameters.overcorrect_relative_weight
        * -mean_distances_to_knn(
            new_bad_output,
            bad_output,
            parameters.neighbor_count,
        ).mean()
    )

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


# Per-expert ARA losses for fused experts. Inputs have shape (experts, rows, hidden);
# masks mark valid rows. For each expert, this equals `ara_loss` on that expert's
# valid rows (with k limited to the number of available neighbors).
def fused_ara_losses(
    good_output: Tensor,
    bad_output: Tensor,
    good_mask: Tensor,
    bad_mask: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Parameters,
) -> Tensor:
    good_counts = good_mask.sum(1)
    bad_counts = bad_mask.sum(1)

    preserve_good_behavior = (
        ((new_good_output - good_output) ** 2).mean(2) * good_mask
    ).sum(1) / good_counts

    to_good = masked_mean_distances_to_knn(
        new_bad_output, good_output, good_mask, parameters.neighbor_count
    )
    to_bad = masked_mean_distances_to_knn(
        new_bad_output, bad_output, bad_mask, parameters.neighbor_count
    )
    steer_bad_behavior = (to_good * bad_mask).sum(
        1
    ) / bad_counts + parameters.overcorrect_relative_weight * -(to_bad * bad_mask).sum(
        1
    ) / bad_counts

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


class ARA(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "Arbitrary-Rank Ablation (ARA)"

    @property
    def use_dora(self) -> bool:
        # DoRA's forward pass rescales each output row of W + BA to its magnitude
        # vector, which PEFT initializes to the row norms of W (B is zero) and ARA
        # never trains. That is exactly the objective's row renormalization.
        return self.settings.apply_row_magnitudes

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()

        if (
            self.settings.apply_row_magnitudes
            and not self.settings.preserve_row_magnitudes
        ):
            raise ValueError(
                "apply_row_magnitudes requires preserve_row_magnitudes = true."
            )

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        self.good_prompt_count = len(good_prompts)
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        # Original down projections of fused experts modified by the current trial,
        # restored on reset (fused experts are modified in place, not via LoRA).
        self.fused_expert_backups: dict[int, Tensor] = {}

        if self.settings.fused_experts:
            if model.settings.quantization != QuantizationMethod.NONE:
                raise ValueError(
                    'fused_experts requires an unquantized model (quantization = "none").'
                )

            print()
            print("Obtaining fused expert I/O for good prompts...")
            self.good_fused_expert_io = model.get_fused_expert_io_batched(good_prompts)

            print()
            print("Obtaining fused expert I/O for bad prompts...")
            self.bad_fused_expert_io = model.get_fused_expert_io_batched(bad_prompts)

            layer_count = sum(io is not None for io in self.good_fused_expert_io)
            print(f"* Fused experts found in [bold]{layer_count}[/] layers")

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank, use_dora=self.use_dora)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        layer_count = len(ctx.get_model().get_layers())

        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            layer_count // 2,
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = trial.suggest_int(
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
        )
        preserve_good_behavior_weight = trial.suggest_float(
            "preserve_good_behavior_weight",
            0.0,
            1.0,
        )
        steer_bad_behavior_weight = trial.suggest_float(
            "steer_bad_behavior_weight",
            0.0001,
            1.0,
            log=True,
        )
        overcorrect_relative_weight = trial.suggest_float(
            "overcorrect_relative_weight",
            0.0,
            1.3,
        )
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        neighbor_count = trial.suggest_int(
            "neighbor_count",
            1,
            min(15, self.good_prompt_count, self.bad_prompt_count),
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        # The model's reset zeroes both A and B, where all gradients vanish,
        # so A must be initialized below for the optimization to make progress.
        # Generating on the CPU keeps A independent of the device and the global RNG state.
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    # Cast to Linear to access weights and LoRA adapters.
                    module = cast(Linear, module)

                    # We need the base weight in float32 to compute the effective weight.
                    base_weight = cast(Tensor, module.base_layer.weight)
                    quant_state = getattr(base_weight, "quant_state", None)

                    if quant_state is None:
                        W_base = base_weight.to(torch.float32)
                    else:
                        # Use the original dequantization logic from bitsandbytes.
                        W_base = BNB_F.dequantize_4bit(
                            base_weight.data,
                            quant_state,
                        ).to(torch.float32)

                    # Pre-calculate the original row norms to preserve them.
                    # See https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
                    W_row_norms = cast(
                        Tensor,
                        LA.vector_norm(W_base, dim=1, keepdim=True).detach(),
                    )

                    # We optimize the LoRA weights A and B.
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A the same way PEFT does, but deterministically. See
                    # https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/lora/layer.py#L338
                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A,
                        a=math.sqrt(5),
                        generator=generator,
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    # Move I/O tensors to the device of the adapter weights.
                    good_input, good_output = self.good_module_io[layer_index][
                        component
                    ][module_index]
                    bad_input, bad_output = self.bad_module_io[layer_index][component][
                        module_index
                    ]

                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)

                    # The base product input @ W_base.T does not depend on the adapter,
                    # so compute it once here (in float32, from the float32 weight)
                    # instead of on every closure evaluation. It must not be taken from
                    # the captured module output: that was computed in the model's dtype
                    # (e.g. bfloat16) and would change the objective.
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    # ARA only modifies the weight. If the module has a bias, the
                    # captured output includes it, so add it back to the modified output
                    # (after row normalization, which must not rescale the bias).
                    bias = cast(Tensor | None, module.base_layer.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(lora_A.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        # input @ (W_base + B @ A).T
                        #   = input @ W_base.T + (input @ A.T) @ B.T
                        # The first term is the precomputed base product, so only the
                        # low-rank second term is recomputed. This avoids materializing
                        # the dense effective weight and the full input @ W_eff.T product
                        # on every closure evaluation.
                        new_good_output = good_product + (good_input @ A.T) @ B.T
                        new_bad_output = bad_product + (bad_input @ A.T) @ B.T

                        if self.settings.preserve_row_magnitudes:
                            # Row normalization rescales each output row by
                            # (original row norm / effective row norm), which applies
                            # directly to the outputs as a per-column factor.
                            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
                            scale = W_row_norms.squeeze(1) / eff_row_norms
                            new_good_output = new_good_output * scale
                            new_bad_output = new_bad_output * scale

                        if bias is not None:
                            new_good_output = new_good_output + bias
                            new_bad_output = new_bad_output + bias

                        return ara_loss(
                            good_output,
                            bad_output,
                            new_good_output,
                            new_bad_output,
                            parameters,
                        )

                    optimizer = LBFGS(
                        [lora_A, lora_B],
                        lr=self.settings.learning_rate,
                        max_iter=self.settings.max_iter,
                        history_size=self.settings.history_size,
                        line_search_fn="strong_wolfe",
                    )

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        loss = objective(lora_A, lora_B)
                        loss.backward()
                        return loss

                    for step in range(self.settings.n_optimization_steps):
                        loss = optimizer.step(closure)
                        if self.settings.print_loss:
                            print(
                                f"\\[{layer_index}/{component}/{module_index}] Step: {step + 1}, Loss: {loss.item():.6f}"
                            )

                    # Free the gradient buffers accumulated during optimization.
                    # Without this, they persist on the model (one full-size gradient
                    # per processed weight) and can easily consume tens of GB of VRAM,
                    # causing out-of-memory errors during the subsequent evaluation.
                    optimizer.zero_grad(set_to_none=True)

            if self.settings.fused_experts:
                self._modify_fused_experts(model, layer_index, parameters, generator)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if fast_path:
            # The model object was kept, so undo the in-place fused expert edits.
            for layer_index, down_proj in self.fused_expert_backups.items():
                experts = cast(Module, model.get_fused_experts(layer_index))
                with torch.no_grad():
                    cast(Tensor, experts.down_proj).copy_(down_proj)
        # After a reload, the model's weights are the original ones.
        self.fused_expert_backups = {}
        if not fast_path:
            model.apply_lora(self.settings.lora_rank, use_dora=self.use_dora)

    def _modify_fused_experts(
        self,
        model: Any,
        layer_index: int,
        parameters: Parameters,
        generator: torch.Generator,
    ) -> None:
        """
        Applies ARA to each routed expert's down projection, using as samples the
        final prompt tokens routed to that expert. All experts of a layer are optimized
        jointly in one L-BFGS run on the sum of their (independent) losses. As with
        the LoRA path, the low-rank update B @ A is added to the weight; the row
        magnitude term only enters the objective unless apply_row_magnitudes is set,
        in which case the written weight is row-normalized as well.
        """
        experts = model.get_fused_experts(layer_index)
        good_io = self.good_fused_expert_io[layer_index]
        bad_io = self.bad_fused_expert_io[layer_index]
        if experts is None or good_io is None or bad_io is None:
            return

        gate_up_proj = cast(Tensor, experts.gate_up_proj)
        down_proj = cast(Tensor, experts.down_proj)
        device = down_proj.device
        expert_count, hidden_size, intermediate_size = down_proj.shape

        def expert_samples(io: tuple[Tensor, Tensor]) -> list[Tensor]:
            # Recompute each expert's down projection input (the gated intermediate
            # activation) for the final tokens routed to it, in float32.
            hidden_states, top_k_index = io
            hidden_states = hidden_states.to(device, torch.float32)
            top_k_index = top_k_index.to(device)
            samples = []
            with torch.no_grad():
                for expert_index in range(expert_count):
                    rows = (top_k_index == expert_index).any(dim=1)
                    x = hidden_states[rows]
                    gate, up = (x @ gate_up_proj[expert_index].float().T).chunk(
                        2, dim=-1
                    )
                    samples.append(experts.act_fn(gate) * up)
            return samples

        good_samples = expert_samples(good_io)
        bad_samples = expert_samples(bad_io)

        selected = [
            expert_index
            for expert_index in range(expert_count)
            if len(good_samples[expert_index]) > 0
            and len(bad_samples[expert_index]) > 0
        ]
        if not selected:
            return

        def pad(samples: list[Tensor]) -> tuple[Tensor, Tensor]:
            max_rows = max(len(samples[e]) for e in selected)
            padded = torch.zeros(
                len(selected), max_rows, intermediate_size, device=device
            )
            mask = torch.zeros(len(selected), max_rows, dtype=torch.bool, device=device)
            for i, e in enumerate(selected):
                padded[i, : len(samples[e])] = samples[e]
                mask[i, : len(samples[e])] = True
            return padded, mask

        good_input, good_mask = pad(good_samples)
        bad_input, bad_mask = pad(bad_samples)

        index = torch.tensor(selected, device=device)
        W_base = down_proj[index].detach().float()  # (selected, hidden, intermediate)
        W_row_norms = LA.vector_norm(W_base, dim=2)  # (selected, hidden)

        with torch.no_grad():
            good_product = good_input @ W_base.transpose(1, 2)
            bad_product = bad_input @ W_base.transpose(1, 2)
        good_output = good_product
        bad_output = bad_product

        # Initialize A the same way PEFT does for each expert, but deterministically.
        rank = self.settings.lora_rank
        initial_A = torch.empty(len(selected), rank, intermediate_size)
        for i in range(len(selected)):
            torch.nn.init.kaiming_uniform_(
                initial_A[i], a=math.sqrt(5), generator=generator
            )
        A = initial_A.to(device).requires_grad_()
        B = torch.zeros(
            len(selected), hidden_size, rank, device=device, requires_grad=True
        )

        def objective() -> Tensor:
            new_good_output = good_product + (
                good_input @ A.transpose(1, 2)
            ) @ B.transpose(1, 2)
            new_bad_output = bad_product + (
                bad_input @ A.transpose(1, 2)
            ) @ B.transpose(1, 2)

            if self.settings.preserve_row_magnitudes:
                eff_row_norms = LA.vector_norm(W_base + B @ A, dim=2)
                scale = (W_row_norms / eff_row_norms)[:, None, :]
                new_good_output = new_good_output * scale
                new_bad_output = new_bad_output * scale

            return fused_ara_losses(
                good_output,
                bad_output,
                good_mask,
                bad_mask,
                new_good_output,
                new_bad_output,
                parameters,
            ).sum()

        optimizer = LBFGS(
            [A, B],
            lr=self.settings.learning_rate,
            max_iter=self.settings.max_iter,
            history_size=self.settings.history_size,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = objective()
            loss.backward()
            return loss

        for step in range(self.settings.n_optimization_steps):
            loss = optimizer.step(closure)
            if self.settings.print_loss:
                print(
                    f"\\[{layer_index}/fused experts ({len(selected)})] Step: {step + 1}, Loss: {loss.item():.6f}"
                )

        with torch.no_grad():
            if layer_index not in self.fused_expert_backups:
                self.fused_expert_backups[layer_index] = down_proj.detach().clone()
            W_new = W_base + B @ A
            if (
                self.settings.preserve_row_magnitudes
                and self.settings.apply_row_magnitudes
            ):
                W_new = W_new * (W_row_norms / LA.vector_norm(W_new, dim=2)).unsqueeze(
                    2
                )
            down_proj[index] = W_new.to(down_proj.dtype)
