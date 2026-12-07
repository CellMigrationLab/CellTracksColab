"""Template 0.1.43 -> 0.1.44: a lock file keeps the git references the requirements write (tags), so pip can install apps that depend on
MorphoBricks bricks.

Design note: https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_44.md

lock_requirements.py wrote uv's resolution, in which `name @ git+URL@v1.2.0` becomes `name @ git+URL@<commit>`. pip compares git URLs as
text: when another git package requires the same package with the tag (morphobricks-preprocessing requires morphobricks-normalization
`@v0.10.0`), pip refused the lock file (ResolutionImpossible), the conda check of the workflow "Updates on notebook change" failed and the
app's commit was reverted. Now a git package the requirements name directly keeps the reference as written, with the resolved commit as a
comment. LOCK_FORMAT 3 writes every lock file again at the next run of the requirements workflow.

What this changes in an app repository: lock_requirements.py is replaced by the 0.1.44 file when it is still the template file last shipped
(the 0.1.43 copy; compared with LF line endings; the file keeps its own line endings). A file the app changed itself stays as it is
(SKIPPED, with a note of what to change by hand). A missing file is not created, and nothing is deleted. The lock files change the next
time the requirements workflow runs (a notebook change, or Actions > Updates on notebook change > Run workflow).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

DOCS_URL = "https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_44.md"
TAG = "[migration 0.1.44]"
RESOURCE_ROOT = Path(__file__).resolve().parents[1] / "resources" / "v0_1_43_to_v0_1_44"
PREVIOUS_ROOT = RESOURCE_ROOT / "previous"

LOCK = Path(".tools/python/lock_requirements.py")
FILES = (LOCK,)

BY_HAND = {
    LOCK: (
        "after uv's resolution, write each git package that the requirements file names directly with the URL it writes (the tag), as "
        "keep_requested_git_references of the template's script does, and set LOCK_FORMAT to \"3\""
    ),
}


def log(message: str) -> None:
    print(f"{TAG} {message}")


def lf_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def replaced_file(relative: Path, text_lf: str) -> tuple[str, str]:
    """The 0.1.44 text of `relative` for the app's `text_lf`, and what was done. Unchanged when it is not the 0.1.43 template file."""
    new = lf_text(RESOURCE_ROOT / relative)
    if text_lf == new:
        return text_lf, "already up to date"
    if text_lf == lf_text(PREVIOUS_ROOT / relative):
        return new, "replaced by the 0.1.44 file"
    return text_lf, (
        "SKIPPED: customised (not the 0.1.43 template file), so it was left unchanged; compare it with the template's file. "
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
    """Apply the 0.1.44 change (idempotent, never raises for a customised file, creates and deletes nothing)."""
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
            f"done: {changed} file(s) changed. The lock files change at the next run of the workflow "
            "Updates on notebook change (a notebook change, or run it by hand); the changes reach users with the app's next release."
        )
    else:
        log("done: no repository changes were required.")
