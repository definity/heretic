# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import optuna
from optuna.distributions import FloatDistribution
from optuna.trial import create_trial

from heretic.export_files import (
    copy_base_model_files,
    generate_run_summary,
    get_missing_auto_map_modules,
    write_export_extras,
)

BASE_FILES = {
    "config.json": json.dumps(
        {
            "auto_map": {
                "AutoConfig": "configuration_x.XConfig",
                "AutoModelForCausalLM": "modeling_x.XForCausalLM",
            }
        }
    ),
    "configuration_x.py": "# config code",
    "modeling_x.py": "# model code",
    "x_reasoning_parser.py": "# parser",
    "LICENSE.md": "license",
    "merges.txt": "merges",
    "tokenizer.json": "{}",
    "README.md": "base card",
    "model.sig": "signature",
    ".gitattributes": "*.safetensors filter=lfs",
    "model-00001-of-00002.safetensors": "w",
    "model.safetensors.index.json": "{}",
    "pytorch_model.bin": "w",
    "original/consolidated.00.pth": "w",
    "original/params.json": "{}",
    "assets/notes.txt": "nested",
    ".eval_results/bench.yaml": "base model scores",
}


def make_dir(root: Path, files: dict[str, str]) -> Path:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


class CopyBaseModelFilesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.base = make_dir(root / "base", BASE_FILES)
        # What save_pretrained wrote: weights, config and tokenizer.
        self.out = make_dir(
            root / "out",
            {
                "config.json": json.dumps(
                    {"auto_map": {"AutoConfig": "configuration_x.XConfig"}, "new": 1}
                ),
                "tokenizer.json": '{"exported": true}',
                "model.safetensors": "new weights",
            },
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_copies_only_missing_non_weight_files(self) -> None:
        copied = copy_base_model_files(self.base, self.out)
        self.assertEqual(
            copied,
            [
                "LICENSE.md",
                "assets/notes.txt",
                "configuration_x.py",
                "merges.txt",
                "modeling_x.py",
                "x_reasoning_parser.py",
            ],
        )
        self.assertEqual((self.out / "modeling_x.py").read_text(), "# model code")
        self.assertEqual((self.out / "assets/notes.txt").read_text(), "nested")

    def test_never_overwrites_exported_files(self) -> None:
        copy_base_model_files(self.base, self.out)
        self.assertIn('"new": 1', (self.out / "config.json").read_text())
        self.assertEqual(
            (self.out / "tokenizer.json").read_text(), '{"exported": true}'
        )
        for skipped in [
            "README.md",
            "model.sig",
            ".gitattributes",
            "pytorch_model.bin",
            "model-00001-of-00002.safetensors",
            "model.safetensors.index.json",
            "original/params.json",
            ".eval_results/bench.yaml",
        ]:
            self.assertFalse((self.out / skipped).exists(), skipped)

    def test_existing_files_are_not_copied(self) -> None:
        # Upload case: the destination is empty, the repository holds the export.
        empty = Path(self.tmp.name) / "empty"
        empty.mkdir()
        copied = copy_base_model_files(
            self.base, empty, existing={"config.json", "tokenizer.json", "LICENSE.md"}
        )
        self.assertNotIn("config.json", copied)
        self.assertNotIn("LICENSE.md", copied)
        self.assertIn("modeling_x.py", copied)

    def test_symlinks_outside_the_model_are_not_followed(self) -> None:
        secret = Path(self.tmp.name) / "secret.txt"
        secret.write_text("private key")
        (self.base / "leak.txt").symlink_to(secret)
        (self.base / "inside.txt").symlink_to(self.base / "LICENSE.md")
        copied = copy_base_model_files(self.base, self.out)
        self.assertNotIn("leak.txt", copied)
        self.assertFalse((self.out / "leak.txt").exists())
        self.assertIn("inside.txt", copied)

    def test_hf_cache_snapshot_symlinks_into_blobs_are_followed(self) -> None:
        repo = Path(self.tmp.name) / "models--org--x"
        (repo / "blobs").mkdir(parents=True)
        snapshot = repo / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (repo / "blobs" / "h1").write_text("# model code")
        (snapshot / "modeling_x.py").symlink_to(repo / "blobs" / "h1")
        outside = Path(self.tmp.name) / "outside.txt"
        outside.write_text("private")
        (snapshot / "leak.txt").symlink_to(outside)
        empty = Path(self.tmp.name) / "dst"
        empty.mkdir()
        self.assertEqual(copy_base_model_files(snapshot, empty), ["modeling_x.py"])
        self.assertEqual((empty / "modeling_x.py").read_text(), "# model code")

    def test_missing_auto_map_modules(self) -> None:
        self.assertEqual(get_missing_auto_map_modules(self.out), ["configuration_x.py"])
        copy_base_model_files(self.base, self.out)
        self.assertEqual(get_missing_auto_map_modules(self.out), [])


def make_study() -> Any:
    study = optuna.create_study(directions=["minimize", "minimize"])
    scores = [(12, 0.05), (5, 0.08), (30, 0.01)]
    for i, (refusals, kl) in enumerate(scores):
        study.add_trial(
            create_trial(
                values=[refusals, kl],
                params={"x": 0.5},
                distributions={"x": FloatDistribution(0, 1)},
                user_attrs={
                    "index": i + 1,
                    "parameters": {"x": 0.5},
                    "scores": [
                        {
                            "name": "Refusals",
                            "score": {"rich_display": f"[bold]{refusals}[/]/100"},
                            "baseline": {"rich_display": "97/100"},
                        },
                        {
                            "name": "KL divergence",
                            "score": {"rich_display": f"{kl:.4f}"},
                            "baseline": {"rich_display": "0"},
                        },
                    ],
                },
            )
        )
    return study


class RunSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = cast(
            Any,
            SimpleNamespace(
                model="org/base-model",
                model_commit=None,
                n_trials=3,
                n_startup_trials=1,
                seed=7,
                scorers=[SimpleNamespace(plugin="heretic.scorers.a.A")],
                copy_base_model_files=False,
                write_run_summary=True,
            ),
        )
        self.modifier = cast(
            Any,
            SimpleNamespace(
                modifier_name="Arbitrary-Rank Ablation (ARA)",
                render_trial_parameters=lambda trial: {"x": "0.50"},
                settings=SimpleNamespace(
                    model_dump=lambda: {"lora_rank": 50, "fused_experts": True}
                ),
            ),
        )

    def test_summary_contents(self) -> None:
        study = make_study()
        trials = study.trials
        for frozen in trials:
            frozen.datetime_start = datetime(
                2026, 11, 29, 10, tzinfo=timezone.utc
            ) + timedelta(minutes=20 * frozen.number)
            frozen.datetime_complete = frozen.datetime_start + timedelta(minutes=18)
        study_view = cast(
            Any, SimpleNamespace(trials=trials, best_trials=study.best_trials)
        )
        text = generate_run_summary(
            self.settings,
            self.modifier,
            trials[0],
            study_view,
            "merge",
            ["modeling_x.py"],
        )
        self.assertIn("Base model: org/base-model", text)
        self.assertIn("Trial 1 (on the Pareto front)", text)
        self.assertIn(
            "Found at trial 1 of 3 (33% into the run), 18m 0s after the run started.",
            text,
        )
        self.assertIn("| Refusals | 12/100 | 97/100 |", text)
        self.assertIn("| x | 0.50 |", text)
        self.assertIn("Completed trials: 3 of 3", text)
        self.assertIn("Pareto front: 3 trials", text)
        self.assertIn("Selected trial took 18m", text)
        self.assertIn("Time per trial: 18m", text)
        self.assertIn("lora_rank = 50", text)
        self.assertIn("- `modeling_x.py`", text)

    def test_local_model_path_is_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            model_dir = Path(root) / "private" / "my-model"
            model_dir.mkdir(parents=True)
            self.settings.model = str(model_dir)
            study = make_study()
            text = generate_run_summary(
                self.settings, self.modifier, study.trials[0], study, "merge", []
            )
        self.assertIn("Base model: my-model", text)
        self.assertNotIn("private", text)

    def test_write_export_extras_writes_summary(self) -> None:
        study = make_study()
        with tempfile.TemporaryDirectory() as directory:
            written = write_export_extras(
                self.settings,
                self.modifier,
                study.trials[1],
                study,
                "merge",
                Path(directory),
            )
            self.assertEqual(written, ["HERETIC.md"])
            self.assertIn("Trial 2", (Path(directory) / "HERETIC.md").read_text())


if __name__ == "__main__":
    unittest.main()
