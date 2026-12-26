# Create Desktop shortcut for VoxFlow UA
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ExePath = Join-Path $ProjectDir "dist\VoxFlowUA\VoxFlowUA.exe"
$LaunchVbs = Join-Path $ProjectDir "Launch_VoxFlowUA.vbs"

$Target = if (Test-Path $ExePath) { $ExePath } else { Join-Path $ProjectDir ".venv\Scripts\pythonw.exe" }
$Args = if (Test-Path $ExePath) { "" } else { "`"$ProjectDir\run.py`"" }
$WorkDir = if (Test-Path $ExePath) { Split-Path -Parent $ExePath } else { $ProjectDir }

$WshShell = New-Object -ComObject WScript.Shell
$Desktop = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $Desktop "VoxFlow UA.lnk"
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Target
$Shortcut.Arguments = $Args
$Shortcut.WorkingDirectory = $WorkDir
$Shortcut.Description = "VoxFlow UA — автономний AI-перекладач системного звуку Windows"
$Shortcut.Save()

Write-Host "Shortcut created: $ShortcutPath -> $Target" -ForegroundColor Green
