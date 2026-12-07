@ECHO ON
echo Running pre-uninstall
"%PREFIX%\python.exe" -m labconstrictor_tools unregister --name "CellTracksColab" --prefix "%PREFIX%" >NUL 2>&1
IF ERRORLEVEL 1 IF EXIST "%USERPROFILE%\.labconstrictor\apps\CellTracksColab.json" echo WARNING: could not remove CellTracksColab from the LabConstrictor tools list; if Napari or Fiji still list it, delete the files %USERPROFILE%\.labconstrictor\apps\CellTracksColab.json and CellTracksColab.schema.json. 1>&2
"%PREFIX%\python.exe" -c "from menuinst.api import remove; import os; remove(os.path.join(r'%PREFIX%', 'CellTracksColab', 'notebook_launcher.json'))"
SET "ARP_KEY=HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\CellTracksColab"
reg delete "%ARP_KEY%" /f >NUL 2>&1
REM Stop the processes of this app that still run (a Jupyter server and its kernels, a Napari or Fiji tool worker): Windows cannot delete
REM a file a process uses, so the uninstall left the app folder behind (template 0.1.47). Only programs inside this app folder (the folder
REM of this script) are stopped, never this uninstaller or its helpers; unsaved notebook edits since the last autosave are lost.
SET "LC_APP_ROOT=%~dp0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='SilentlyContinue'; $root=[IO.Path]::GetFullPath($env:LC_APP_ROOT).TrimEnd('\')+'\'; Write-Output ('Stopping the processes started from ' + $root); $all=@(Get-CimInstance Win32_Process); $keep=@{}; $id=[int]$PID; while($id -and -not $keep.ContainsKey($id)){ $keep[$id]=1; $id=[int](($all | Where-Object { [int]$_.ProcessId -eq $id } | Select-Object -First 1).ParentProcessId) }; $own=@($all | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($root, [StringComparison]::OrdinalIgnoreCase) -and -not $keep.ContainsKey([int]$_.ProcessId) -and $_.Name -ne '_conda.exe' -and $_.Name -notlike 'Uninstall-*' }); foreach($p in $own){ Write-Output ('Stopping ' + $p.Name + ' (process ' + $p.ProcessId + ')'); Stop-Process -Id ([int]$p.ProcessId) -Force }; foreach($p in $own){ Wait-Process -Id ([int]$p.ProcessId) -Timeout 15 }; if($own.Count -eq 0){ Write-Output 'No process of the app is running' }" > "%TEMP%\labconstrictor_pre_uninstall.log" 2>&1
type "%TEMP%\labconstrictor_pre_uninstall.log"
echo Pre-uninstall completed!
SetLocal EnableDelayedExpansion
