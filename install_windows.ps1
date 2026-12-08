$ErrorActionPreference = "Stop"

$SourceDirectory = [IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\')
$ProgramsDirectory = Join-Path $env:LOCALAPPDATA "Programs"
$InstallDirectory = [IO.Path]::GetFullPath((Join-Path $ProgramsDirectory "3d-globe"))
$Executable = Join-Path $InstallDirectory "3d-globe.exe"
$ShortcutDirectory = Join-Path ([Environment]::GetFolderPath("Programs")) "3D Globe"
$ShortcutPath = Join-Path $ShortcutDirectory "3D Globe.lnk"

if (-not (Test-Path -LiteralPath (Join-Path $SourceDirectory "3d-globe.exe"))) {
    throw "Run this installer from the extracted 3d-globe package folder."
}
if ([string]::Equals($SourceDirectory, $InstallDirectory,
        [StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "3D Globe is already installed at $InstallDirectory"
} else {
    New-Item -ItemType Directory -Path $InstallDirectory -Force | Out-Null
    Get-ChildItem -LiteralPath $SourceDirectory -Force |
        Copy-Item -Destination $InstallDirectory -Recurse -Force
}

New-Item -ItemType Directory -Path $ShortcutDirectory -Force | Out-Null
$Shell = New-Object -ComObject WScript.Shell
$Shortcut = $Shell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $Executable
$Shortcut.WorkingDirectory = $InstallDirectory
$Shortcut.Description = "Hand-controlled 3D Earth globe"
$Shortcut.Save()

Write-Host "Installed 3D Globe for this Windows user."
Write-Host "Start Menu shortcut: $ShortcutPath"
Write-Host "To remove it later, run uninstall_windows.ps1 from the installed folder."
