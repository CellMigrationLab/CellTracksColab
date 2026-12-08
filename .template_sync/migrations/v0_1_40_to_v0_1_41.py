"""Template 0.1.40 -> 0.1.41: PyTorch apps install the CPU build of torch on computers without an NVIDIA GPU, and their GPU lock takes
every package at its best version.

Design note: https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_41.md

1. requirements.txt of an app that requires torch, torchvision or torchaudio now names the PyTorch CPU index
   (merge_requirements.py): Linux and Windows lock torch's `+cpu` build, without the ~2.5 GB of nvidia-* wheels of PyPI's Linux torch;
   macOS keeps PyPI's build. requirements_gpu.txt keeps the CUDA index.
2. lock_requirements.py resolves with `--index-strategy unsafe-best-match`: with an extra index, uv took a package from the first index
   that had it, so the GPU lock had the PyTorch index's older copies of torchmetrics, lightning-utilities, idna... (and a pin of a newer
   version made the lock fail). LOCK_FORMAT 2 writes every lock file again at the next run of the requirements workflow.

What this changes in an app repository: each file in FILES (the two scripts and the requirements guide) is replaced by the 0.1.41 file when it is still the template file last
shipped (the 0.1.40 copy; compared with LF line endings; the file keeps its own line endings). A file the app changed itself stays as it is
(SKIPPED, with a note of what to change by hand). A missing file is not created, and nothing is deleted. requirements.txt itself changes
the next time the requirements workflow runs (a notebook change, or Actions > Updates on notebook change > Run workflow).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

DOCS_URL = "https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_41.md"
TAG = "[migration 0.1.41]"
RESOURCE_ROOT = Path(__file__).resolve().parents[1] / "resources" / "v0_1_40_to_v0_1_41"
PREVIOUS_ROOT = RESOURCE_ROOT / "previous"

MERGE = Path(".tools/python/merge_requirements.py")
LOCK = Path(".tools/python/lock_requirements.py")
GUIDE = Path(".tools/docs/notebook_requirements.md")
FILES = (MERGE, LOCK, GUIDE)

BY_HAND = {
    MERGE: (
        "write `--extra-index-url https://download.pytorch.org/whl/cpu` into requirements.txt (not into requirements_gpu.txt) when torch, "
        "torchvision or torchaudio is required, as build_cpu_lines of the template's script does"
    ),
    LOCK: "add `\"--index-strategy\", \"unsafe-best-match\"` to the `uv pip compile` command of run_uv and set LOCK_FORMAT to \"2\"",
    GUIDE: "nothing is required: the template's page has a new paragraph on the PyTorch indexes",
}


def log(message: str) -> None:
    print(f"{TAG} {message}")


def lf_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def replaced_file(relative: Path, text_lf: str) -> tuple[str, str]:
    """The 0.1.41 text of `relative` for the app's `text_lf`, and what was done. Unchanged when it is not the 0.1.40 template file."""
    new = lf_text(RESOURCE_ROOT / relative)
    if text_lf == new:
        return text_lf, "already up to date"
    if text_lf == lf_text(PREVIOUS_ROOT / relative):
        return new, "replaced by the 0.1.41 file"
    return text_lf, (
        "SKIPPED: customised (not the 0.1.40 template file), so it was left unchanged; compare it with the template's file. "
        f"By hand: {BY_HAND[relative]}. See {DOCS_URL}"
    )


def update(path: Path, relative: Path) -> str:
    data = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in data else "\n"
    original = data.replace("\r\n", "\n")
    text, note = replaced_file(relative, original)
    if text == original:
        return note if note.startswith("SKIPPED") else f"unchanged: {note}"
    path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return f"updated: {note}"


def migrate(repo_root: Path, context: dict[str, Any]) -> None:
    """Apply the 0.1.41 changes (idempotent, never raises for a customised file, creates and deletes nothing)."""
    _ = context
    changed = 0
    for relative in FILES:
        path = repo_root / relative
        if not path.is_file():
            log(f"{relative}: not present in this repository (nothing was created)")
            continue
        try:
            status = update(path, relative)
        except (OSError, UnicodeDecodeError) as exc:
            status = f"SKIPPED: {exc}; left unchanged. See {DOCS_URL}"
        changed += status.startswith("updated")
        log(f"{relative}: {status}")
    if changed:
        log(
            f"done: {changed} file(s) changed. requirements.txt and the lock files change at the next run of the workflow "
            "Updates on notebook change (a notebook change, or run it by hand); the changes reach users with the app's next release."
        )
    else:
        log("done: no repository changes were required.")
