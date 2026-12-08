$ErrorActionPreference = "Stop"

$ProgramsDirectory = [IO.Path]::GetFullPath(
    (Join-Path $env:LOCALAPPDATA "Programs")
).TrimEnd('\')
$InstallDirectory = [IO.Path]::GetFullPath(
    (Join-Path $ProgramsDirectory "3d-globe")
).TrimEnd('\')
$ExpectedDirectory = Join-Path $ProgramsDirectory "3d-globe"
$ShortcutDirectory = Join-Path ([Environment]::GetFolderPath("Programs")) "3D Globe"

if (-not [string]::Equals($InstallDirectory, $ExpectedDirectory,
        [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to remove an unexpected installation path: $InstallDirectory"
}
if (Test-Path -LiteralPath $ShortcutDirectory) {
    Remove-Item -LiteralPath $ShortcutDirectory -Recurse -Force
}
if (Test-Path -LiteralPath $InstallDirectory) {
    Remove-Item -LiteralPath $InstallDirectory -Recurse -Force
}
Write-Host "3D Globe has been removed. User settings and tracking data were kept."
