"""Record how each checkpoint was trained, and refuse to reuse it otherwise.

Every ``name.pt`` has a ``name.json`` next to it holding the training settings,
seed, training time and git commit.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

# Settings that only affect printing, plotting or file handling, not training.
NON_TRAINING_SETTINGS = {
    "print_every",
    "n_plot",
    "freq_probe_points",
    "show_plots",
    "make_plots",
    "checkpoint_path",
    "force_retrain",
}


class CheckpointMismatchError(RuntimeError):
    """The checkpoint on disk was not trained with the requested settings."""


def training_settings(cfg: Any, ignore: tuple[str, ...] = ()) -> dict[str, Any]:
    skipped = NON_TRAINING_SETTINGS | set(ignore)
    settings = {key: value for key, value in asdict(cfg).items() if key not in skipped}
    return json.loads(json.dumps(settings))  # tuples become lists, as in the file


def git_state() -> dict[str, Any]:
    """Return the current commit and whether any Python file differs from it."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "uncommitted_code_changes": bool(git("status", "--porcelain", "--", "*.py")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_code_changes": None}


def save_checkpoint(
    path: Path,
    contents: dict[str, Any],
    cfg: Any,
    training_time_s: float,
    ignore: tuple[str, ...] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.with_suffix(".json")
    # Remove the old record first, so an interrupted save cannot leave new
    # weights described by old settings.
    metadata_path.unlink(missing_ok=True)
    torch.save(contents, path)
    metadata = {
        "settings": training_settings(cfg, ignore),
        "torch_seed": torch.initial_seed(),
        "training_time_s": training_time_s,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        **git_state(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def check_checkpoint(path: Path, cfg: Any, ignore: tuple[str, ...] = ()) -> float:
    """Raise unless ``path`` was trained with ``cfg``; return its training time.

    The training time is NaN when it was never recorded.
    """
    advice = (
        "Set force_retrain=True to retrain and overwrite it, "
        "or set checkpoint_path to a new file."
    )
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        raise CheckpointMismatchError(
            f"{path} has no settings record ({metadata_path.name}), "
            f"so it cannot be checked. {advice}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    saved = metadata["settings"]
    requested = training_settings(cfg, ignore)
    missing = "<not recorded>"
    differences = [
        f"  {key}: checkpoint={saved.get(key, missing)}, requested={requested.get(key, missing)}"
        for key in sorted(saved.keys() | requested.keys())
        if saved.get(key, missing) != requested.get(key, missing)
    ]
    if differences:
        raise CheckpointMismatchError(
            f"{path} was trained with different settings:\n"
            + "\n".join(differences)
            + f"\n{advice}"
        )

    training_time_s = metadata["training_time_s"]
    return float("nan") if training_time_s is None else float(training_time_s)
