"""Template 0.1.47 -> 0.1.48: the installers install LabConstrictor-Tools from PyPI instead of a GitHub archive.

Design note: https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_48.md

labconstrictor-tools is on PyPI since v0.3.0-alpha.6 (package version 0.3.0a6), and each later release is published there too. The installers
now install `labconstrictor-tools==<pin>` from PyPI instead of `.../LabConstrictor-Tools/archive/refs/tags/<pin>.zip`. `LC_TOOLS_PIN` stays the
release tag (pip reads `v0.3.0-alpha.6` as the version 0.3.0a6), so an app's CI that builds the archive address from it keeps working.
What this changes in an app repository (idempotent, never deletes anything):

1. In app/bash_bat_scripts/post_install.sh and post_install.bat, the default Tools source becomes `labconstrictor-tools==<pin>`, ONLY when the
   script still has the template's archive source exactly once and pins one tag from v0.3.0-alpha.6 on. Older tags are not on PyPI: a script
   that pins one keeps the archive source, with a note. An own source, several pin lines or no Tools hook stay as they are, with a note.
2. The two comment lines above the pin that say the package is not on PyPI yet are replaced, when they are still the template's text.

`LC_TOOLS_SPEC` still replaces the default source. The change reaches users with the app's next release.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any


DOCS_URL = "https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_48.md"
TAG = "[migration 0.1.48]"
POST_INSTALL_SH = Path("app/bash_bat_scripts/post_install.sh")
POST_INSTALL_BAT = Path("app/bash_bat_scripts/post_install.bat")
SH_PIN_LINE = re.compile(r'^[ \t]*LC_TOOLS_PIN="([^"]*)"')
BAT_PIN_LINE = re.compile(r'^[ \t]*SET "LC_TOOLS_PIN=([^"]*)"', re.IGNORECASE)
OLD_SH_SOURCE = '"${LC_TOOLS_SPEC:-https://github.com/CellMigrationLab/LabConstrictor-Tools/archive/refs/tags/${LC_TOOLS_PIN}.zip}"'
NEW_SH_SOURCE = '"${LC_TOOLS_SPEC:-labconstrictor-tools==${LC_TOOLS_PIN}}"'
OLD_BAT_SOURCE = 'IF NOT DEFINED LC_TOOLS_SPEC SET "LC_TOOLS_SPEC=https://github.com/CellMigrationLab/LabConstrictor-Tools/archive/refs/tags/%LC_TOOLS_PIN%.zip"'
NEW_BAT_SOURCE = 'IF NOT DEFINED LC_TOOLS_SPEC SET "LC_TOOLS_SPEC=labconstrictor-tools==%LC_TOOLS_PIN%"'
OLD_COMMENT = (
    "Default source: the GitHub archive of the labconstrictor-tools release TAG below (a plain zip: no git needed on the user's computer),",
    'because the package is not on PyPI yet. Once it is, use "labconstrictor-tools" here. To move the pin, change only this tag.',
)
NEW_COMMENT = (
    "Default source: labconstrictor-tools from PyPI at the release TAG below (pip reads a tag such as v1.2.0-alpha.3 as the version 1.2.0a3).",
    "To move the pin, change only this tag.",
)
# The first Tools release on PyPI. Every later release is published there by LabConstrictor-Tools' publish_pypi workflow.
FIRST_ON_PYPI = (0, 3, 0, 0, 6)
TOOLS_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc)\.(\d+))?$")
PRE_ORDER = {"alpha": 0, "beta": 1, "rc": 2}


def log(message: str) -> None:
    print(f"{TAG} {message}")


def read(path: Path) -> str:
    """The file's text with its line endings as they are (bytes decoded as UTF-8)."""
    return path.read_bytes().decode("utf-8")


def write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def on_pypi(pin: str) -> bool:
    """True for a Tools release tag from v0.3.0-alpha.6 on (a final release sorts after its prereleases)."""
    match = TOOLS_TAG.match(pin)
    if not match:
        return False
    major, minor, patch, pre, number = match.groups()
    key = (int(major), int(minor), int(patch), PRE_ORDER[pre] if pre else 3, int(number) if number else 0)
    return key >= FIRST_ON_PYPI


def body(line: str) -> str:
    return line.rstrip("\r\n")


def replace_comment(lines: list[str], prefix: str) -> bool:
    """Replace the template's two comment lines (`prefix` is "#" or "REM"), keeping indentation and line endings. True if replaced."""
    hits = [
        index
        for index in range(len(lines) - 1)
        if body(lines[index]).strip() == f"{prefix} {OLD_COMMENT[0]}" and body(lines[index + 1]).strip() == f"{prefix} {OLD_COMMENT[1]}"
    ]
    if len(hits) != 1:
        return False
    for offset, new in enumerate(NEW_COMMENT):
        line = lines[hits[0] + offset]
        indent = body(line)[: len(body(line)) - len(body(line).lstrip())]
        lines[hits[0] + offset] = f"{indent}{prefix} {new}{line[len(body(line)):]}"
    return True


def switch_source(path: Path, pin_line: re.Pattern[str], old_source: str, new_source: str, prefix: str) -> str:
    text = read(path)
    if "labconstrictor_tools" not in text:
        return "has no Tools bridge hook: nothing to change"
    if text.count(new_source) == 1 and old_source not in text:
        return "already installs Tools from PyPI: unchanged"
    if text.count(old_source) != 1:
        return "has its own Tools source (not the template's GitHub archive address, exactly once): left as it is"
    lines = text.splitlines(keepends=True)
    pins = [match.group(1) for line in lines if (match := pin_line.match(body(line)))]
    if len(pins) != 1:
        return f"has {len(pins)} LC_TOOLS_PIN lines: left as it is (the GitHub archive source stays)"
    if not on_pypi(pins[0]):
        return (
            f"pins Tools {pins[0]}, which is not on PyPI (only v0.3.0-alpha.6 and later are): the GitHub archive source stays. "
            f"Move the pin to v0.3.0-alpha.6 or later and run the sync again to install Tools from PyPI"
        )
    lines = [line.replace(old_source, new_source) for line in lines]
    comment = replace_comment(lines, prefix)
    write(path, "".join(lines))
    note = "" if comment else " (the comment above the pin is not the template's text: left as it is)"
    return f"updated: Tools {pins[0]} is installed from PyPI (labconstrictor-tools=={pins[0]}) instead of the GitHub archive{note}"


def migrate(repo_root: Path, context: dict[str, Any]) -> None:
    """Install Tools from PyPI in the installer scripts (idempotent, surgical, never raises for a customised file)."""
    _ = context
    changed = 0
    steps = (
        (POST_INSTALL_SH, lambda p: switch_source(p, SH_PIN_LINE, OLD_SH_SOURCE, NEW_SH_SOURCE, "#")),
        (POST_INSTALL_BAT, lambda p: switch_source(p, BAT_PIN_LINE, OLD_BAT_SOURCE, NEW_BAT_SOURCE, "REM")),
    )
    for relative, step in steps:
        path = repo_root / relative
        if not path.is_file():
            log(f"{relative}: not present in this repository (nothing was created)")
            continue
        try:
            status = step(path)
        except (OSError, UnicodeDecodeError) as exc:
            status = f"SKIPPED: {exc}; left unchanged. See {DOCS_URL}"
        changed += status.startswith("updated")
        log(f"{relative}: {status}")
    if changed:
        log(f"done: {changed} change(s). They reach users with the next release of the app. See {DOCS_URL}")
    else:
        log("done: no repository changes were required.")
