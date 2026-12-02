# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

"""
Extra files for merged exports: files from the base model repository that
`save_pretrained` does not write, and a HERETIC.md summary of the selected trial.
"""

from __future__ import annotations

import fnmatch
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import huggingface_hub
from optuna.trial import FrozenTrial, TrialState
from rich.text import Text

from .utils import format_duration, format_exception, is_hf_path, print

if TYPE_CHECKING:
    from optuna import Study

    from .config import Settings
    from .modifier import Modifier

RUN_SUMMARY_FILENAME = "HERETIC.md"

# Files from the base repository that are never copied: weights (replaced by the
# export), signatures and checksums (invalid once the weights change), and the
# model card (written by Heretic on upload). Hidden files and directories are
# skipped too (see `is_skipped`): they hold Git metadata and Hub metadata such as
# `.eval_results/`, the base model's benchmark scores, which the Hub would
# display as the modified model's own.
SKIPPED_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "*.bin",
    "*.bin.index.json",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.gguf",
    "*.h5",
    "*.msgpack",
    "*.onnx",
    "*.onnx_data",
    "consolidated*",
    "original/*",
    "*.sig",
    "*.sha256",
    "SHA256SUMS*",
    "README.md",
    RUN_SUMMARY_FILENAME,
]


def is_skipped(relative_path: str) -> bool:
    if any(part.startswith(".") for part in relative_path.split("/")):
        return True
    name = relative_path.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatch(relative_path, pattern) or fnmatch.fnmatch(name, pattern)
        for pattern in SKIPPED_PATTERNS
    )


def get_base_model_directory(settings: Settings) -> Path:
    """
    Returns a directory containing the base model's files. For a Hugging Face
    model, only the files that may be copied are fetched (from the local cache
    if possible), so the weights are not downloaded again.
    """
    model_path = Path(settings.model)
    if model_path.is_dir():
        return model_path
    if not is_hf_path(settings.model):
        raise FileNotFoundError(f"Base model directory not found: {settings.model}")
    return Path(
        huggingface_hub.snapshot_download(
            settings.model,
            revision=settings.model_commit,
            ignore_patterns=[*SKIPPED_PATTERNS, ".*", ".*/*"],
        )
    )


def get_allowed_root(source: Path) -> Path:
    """
    Returns the directory that files copied from `source` must resolve into.
    Files in a Hugging Face cache snapshot are symlinks into the repository's
    blob store (`<repo>/snapshots/<commit>/f -> <repo>/blobs/<hash>`), so the
    whole cached repository is allowed. Otherwise only `source` itself is.
    """
    resolved = source.resolve()
    if (
        resolved.parent.name == "snapshots"
        and (resolved.parent.parent / "blobs").is_dir()
    ):
        return resolved.parent.parent
    return resolved


def get_base_model_files(
    source: Path,
    destination: Path,
    existing: set[str] | None = None,
) -> list[str]:
    """
    Returns the paths, relative to `source`, of the base model files that
    should be copied: those not skipped and not already in `destination`
    (or in `existing`, e.g. the files of an uploaded repository).
    """
    files: list[str] = []
    allowed_root = get_allowed_root(source)
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(allowed_root):
            # A symlink pointing outside the model must not be followed, or an
            # arbitrary local file could end up in the export (and on the Hub).
            continue
        relative_path = path.relative_to(source).as_posix()
        if is_skipped(relative_path):
            continue
        if (destination / relative_path).exists() or (
            existing is not None and relative_path in existing
        ):
            # Never overwrite what the export wrote (config and tokenizer files
            # describe the loaded objects).
            continue
        files.append(relative_path)
    return files


def copy_base_model_files(
    source: Path,
    destination: Path,
    existing: set[str] | None = None,
) -> list[str]:
    files = get_base_model_files(source, destination, existing)
    for relative_path in files:
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # Hugging Face cache entries are symlinks into the blob store.
        shutil.copyfile((source / relative_path).resolve(), target)
    return files


def get_missing_auto_map_modules(directory: Path) -> list[str]:
    """
    Returns the module files referenced by `auto_map` in the config that are
    missing from `directory`. Such a model cannot be loaded with remote code.
    """
    config_path = directory / "config.json"
    if not config_path.exists():
        return []
    auto_map = json.loads(config_path.read_text()).get("auto_map") or {}
    modules: set[str] = set()
    for reference in auto_map.values():
        references = reference if isinstance(reference, list) else [reference]
        for class_reference in references:
            if not isinstance(class_reference, str) or "." not in class_reference:
                continue
            # A reference may point to another repository ("repo--module.Class").
            if "--" in class_reference:
                continue
            modules.add(class_reference.rsplit(".", 1)[0] + ".py")
    return sorted(m for m in modules if not (directory / m).exists())


def get_heretic_version() -> str:
    """
    Returns Heretic's version, with the Git commit if it was installed from a
    repository (e.g. `pip install git+https://...`), which tells forks and
    development snapshots apart.
    """
    result = version("heretic-llm")
    try:
        direct_url = distribution("heretic-llm").read_text("direct_url.json")
        commit = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    except Exception:
        commit = None
    if commit:
        result += f" (commit {commit[:12]})"
    return result


def _plain(markup: str) -> str:
    return Text.from_markup(markup).plain


def _duration(trial: FrozenTrial) -> float | None:
    if trial.datetime_start is None or trial.datetime_complete is None:
        return None
    return (trial.datetime_complete - trial.datetime_start).total_seconds()


def generate_run_summary(
    settings: Settings,
    modifier: Modifier[Any],
    trial: FrozenTrial,
    study: Study,
    export_strategy: str,
    copied_files: list[str],
) -> str:
    """
    Returns the contents of HERETIC.md: the selected trial, its parameters and
    scores, and statistics about the optimization run.
    """
    if is_hf_path(settings.model):
        base_model = settings.model
        if settings.model_commit is not None:
            base_model += f" (commit {settings.model_commit})"
    else:
        # Hide the path, which may contain private information.
        base_model = Path(settings.model).name

    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    durations = [d for d in (_duration(t) for t in completed) if d is not None]
    starts = [t.datetime_start for t in completed if t.datetime_start is not None]
    ends = [t.datetime_complete for t in completed if t.datetime_complete is not None]
    pareto_indices = {t.number for t in study.best_trials}

    found = (
        f"Found at trial {trial.user_attrs['index']} of {len(study.trials)} "
        f"({100 * trial.user_attrs['index'] / max(len(study.trials), 1):.0f}% "
        "into the run)"
    )
    if starts and trial.datetime_complete is not None:
        elapsed = (trial.datetime_complete - min(starts)).total_seconds()
        found += f", {format_duration(elapsed)} after the run started"

    lines = [
        "# Heretic run summary",
        "",
        f"- Base model: {base_model}",
        f"- Heretic version: {get_heretic_version()}",
        f"- Modifier: {modifier.modifier_name}",
        f"- Export strategy: {export_strategy}",
        f"- Exported: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Selected trial",
        "",
        f"Trial {trial.user_attrs['index']}"
        + (" (on the Pareto front)" if trial.number in pareto_indices else ""),
        "",
        found + ".",
        "",
        "| Score | This model | Original model |",
        "| :---- | :--------: | :------------: |",
    ]
    for score in trial.user_attrs["scores"]:
        lines.append(
            f"| {score['name']} | {_plain(score['score']['rich_display'])} | "
            f"{_plain(score['baseline']['rich_display'])} |"
        )
    lines += ["", "| Parameter | Value |", "| :-------- | :---: |"]
    for name, value in modifier.render_trial_parameters(trial).items():
        lines.append(f"| {name} | {value} |")

    lines += ["", "## Optimization run", ""]
    lines.append(f"- Completed trials: {len(completed)} of {len(study.trials)}")
    n_pareto = len(pareto_indices)
    lines.append(f"- Pareto front: {n_pareto} trial{'' if n_pareto == 1 else 's'}")
    if starts and ends:
        lines.append(
            f"- Run time: {format_duration((max(ends) - min(starts)).total_seconds())}"
            " (first trial start to last trial end, including pauses)"
        )
    if durations:
        lines.append(f"- Trial time: {format_duration(sum(durations))} in total")
        lines.append(
            f"- Time per trial: {format_duration(sum(durations) / len(durations))} mean,"
            f" {format_duration(min(durations))} min, {format_duration(max(durations))} max"
        )
    selected_duration = _duration(trial)
    if selected_duration is not None:
        lines.append(f"- Selected trial took {format_duration(selected_duration)}")
    if starts:
        lines.append(
            f"- Dates: {min(starts).strftime('%Y-%m-%d')} to "
            f"{max(ends or starts).strftime('%Y-%m-%d')}"
        )

    lines += [
        "",
        "## Settings",
        "",
        (
            f"- Trials: {settings.n_trials} ({settings.n_startup_trials} startup), "
            f"seed {settings.seed}"
        ),
        f"- Scorers: {', '.join(str(s.plugin) for s in settings.scorers)}",
    ]
    modifier_settings = getattr(modifier, "settings", None)
    if modifier_settings is not None and hasattr(modifier_settings, "model_dump"):
        values = {
            k: v
            for k, v in modifier_settings.model_dump().items()
            if isinstance(v, bool | int | float | str)
        }
        lines.append(
            "- Modifier settings: "
            + ", ".join(f"{k} = {json.dumps(v)}" for k, v in values.items())
        )

    if copied_files:
        lines += [
            "",
            "## Files copied from the base model",
            "",
            *[f"- `{f}`" for f in copied_files],
        ]

    return "\n".join(lines) + "\n"


def write_export_extras(
    settings: Settings,
    modifier: Modifier[Any],
    trial: FrozenTrial,
    study: Study,
    export_strategy: str,
    directory: Path,
    existing: set[str] | None = None,
) -> list[str]:
    """
    Writes the extra files of a merged export to `directory`: the base model
    files the export does not write, and HERETIC.md. `existing` lists files
    already exported elsewhere (e.g. in an uploaded repository) when `directory`
    is not the export directory itself. Returns the written paths.
    """
    written: list[str] = []
    copied: list[str] = []

    if settings.copy_base_model_files:
        try:
            source = get_base_model_directory(settings)
            copied = copy_base_model_files(source, directory, existing)
        except Exception as error:
            print(
                f"[yellow]Could not copy files from the base model: {format_exception(error)}[/]"
            )
        if copied:
            print("Copied files from the base model:")
            for relative_path in copied:
                print(f"* [bold]{relative_path}[/]")
        written += copied

        # When uploading, the config is in the repository, not in `directory`.
        if existing is None:
            missing = get_missing_auto_map_modules(directory)
            if missing:
                print(
                    "[yellow]The config references remote code that is missing from "
                    f"the export: {', '.join(missing)}. The model will not load with "
                    "trust_remote_code until these files are added.[/]"
                )

    if settings.write_run_summary:
        (directory / RUN_SUMMARY_FILENAME).write_text(
            generate_run_summary(
                settings, modifier, trial, study, export_strategy, copied
            )
        )
        print(f"Wrote [bold]{RUN_SUMMARY_FILENAME}[/].")
        written.append(RUN_SUMMARY_FILENAME)

    return written
