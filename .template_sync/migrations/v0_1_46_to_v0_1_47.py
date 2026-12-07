"""Template 0.1.46 -> 0.1.47: on Windows the uninstall stops the app's running processes, so it can remove the whole app folder.

Design note: https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_47.md

Windows cannot delete a file that a running process uses. Testers who uninstalled while Jupyter was open found the app folder left behind
(python.exe, its DLLs, Lib, DLLs and Library: 0.4 to 4 GB). The uninstaller marks such files for deletion at the next restart, but Windows
does that only for an administrator, and the apps are installed for one user, so the files stayed for good.

What this changes in an app repository (idempotent, never deletes anything, never raises for a customised file):

1. app/bash_bat_scripts/pre_uninstall.bat gets six lines just before its line `echo Pre-uninstall completed!`: three REM lines, the app folder
   (the folder of the script), one PowerShell command that stops every process whose program is inside the app folder (a Jupyter server and its kernels, a Napari or
   Fiji tool worker), except the uninstaller and its helpers, and waits up to 15 s for each to end, and a line that shows its log
   (%TEMP%\\labconstrictor_pre_uninstall.log). A script without that line is left as it
   is (SKIPPED, with what to do by hand). The file keeps its own line endings.

Linux and macOS are not changed: a running process does not stop the removal of its files there. The change reaches users with the app's next
release.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

DOCS_URL = "https://github.com/CellMigrationLab/LabConstrictor/blob/main/.tools/docs/migration_0_1_47.md"
TAG = "[migration 0.1.47]"
PRE_UNINSTALL_BAT = Path("app/bash_bat_scripts/pre_uninstall.bat")
ANCHOR = "echo Pre-uninstall completed!"
STOP_LINES = (
    'REM Stop the processes of this app that still run (a Jupyter server and its kernels, a Napari or Fiji tool worker): Windows cannot delete',
    'REM a file a process uses, so the uninstall left the app folder behind (template 0.1.47). Only programs inside this app folder (the folder',
    'REM of this script) are stopped, never this uninstaller or its helpers; unsaved notebook edits since the last autosave are lost.',
    'SET "LC_APP_ROOT=%~dp0"',
    '"%SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference=\'SilentlyContinue\'; $root=[IO.Path]::GetFullPath($env:LC_APP_ROOT).TrimEnd(\'\\\')+\'\\\'; Write-Output (\'Stopping the processes started from \' + $root); $all=@(Get-CimInstance Win32_Process); $keep=@{}; $id=[int]$PID; while($id -and -not $keep.ContainsKey($id)){ $keep[$id]=1; $id=[int](($all | Where-Object { [int]$_.ProcessId -eq $id } | Select-Object -First 1).ParentProcessId) }; $own=@($all | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($root, [StringComparison]::OrdinalIgnoreCase) -and -not $keep.ContainsKey([int]$_.ProcessId) -and $_.Name -ne \'_conda.exe\' -and $_.Name -notlike \'Uninstall-*\' }); foreach($p in $own){ Write-Output (\'Stopping \' + $p.Name + \' (process \' + $p.ProcessId + \')\'); Stop-Process -Id ([int]$p.ProcessId) -Force }; foreach($p in $own){ Wait-Process -Id ([int]$p.ProcessId) -Timeout 15 }; if($own.Count -eq 0){ Write-Output \'No process of the app is running\' }" > "%TEMP%\\labconstrictor_pre_uninstall.log" 2>&1',
    'type "%TEMP%\\labconstrictor_pre_uninstall.log"',
)
BY_HAND = f"add the lines of STOP_LINES in this migration before the end of the script (see {DOCS_URL})"


def log(message: str) -> None:
    print(f"{TAG} {message}")


def add_stop_lines(path: Path) -> str:
    text = path.read_bytes().decode("utf-8")
    if STOP_LINES[0] in text:
        return "unchanged: already stops the app's running processes"
    lines = text.splitlines(keepends=True)
    hits = [index for index, line in enumerate(lines) if line.rstrip("\r\n").strip() == ANCHOR]
    if len(hits) != 1:
        return f"SKIPPED: no single line {ANCHOR!r} (changed by hand), so it was left unchanged. By hand: {BY_HAND}"
    newline = "\r\n" if "\r\n" in text else "\n"
    index = hits[0]
    lines[index:index] = [line + newline for line in STOP_LINES]
    path.write_bytes("".join(lines).encode("utf-8"))
    return "updated: the uninstall stops the app's running processes first, so it removes the whole app folder"


def migrate(repo_root: Path, context: dict[str, Any]) -> None:
    """Apply the 0.1.47 change (idempotent, never raises for a customised file, creates and deletes nothing)."""
    _ = context
    path = repo_root / PRE_UNINSTALL_BAT
    if not path.is_file():
        log(f"{PRE_UNINSTALL_BAT}: not present in this repository (nothing was created)")
        log("done: no repository changes were required.")
        return
    try:
        status = add_stop_lines(path)
    except (OSError, UnicodeDecodeError) as exc:
        status = f"SKIPPED: {exc}; left unchanged. See {DOCS_URL}"
    log(f"{PRE_UNINSTALL_BAT}: {status}")
    if status.startswith("updated"):
        log(f"done: 1 change(s). It reaches users with the next release of the app. See {DOCS_URL}")
    else:
        log("done: no repository changes were required.")
