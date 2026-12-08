$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Model = Join-Path $ProjectRoot "models\hand_landmarker.task"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Create the project environment first: py -3.12 -m venv .venv"
}
if (-not (Test-Path -LiteralPath $Model)) {
    throw "The MediaPipe model is missing. Run .\.venv\Scripts\python.exe earth.py --self-test once to download it."
}

Push-Location $ProjectRoot
try {
    $WorkPath = Join-Path $ProjectRoot "build\windows"
    $DistPath = Join-Path $ProjectRoot "dist"
    & $Python -m PyInstaller --noconfirm --workpath $WorkPath `
        --distpath $DistPath (Join-Path $ProjectRoot "3d-globe.spec")
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.md") `
        -Destination (Join-Path $ProjectRoot "dist\3d-globe\README.md") -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "install_windows.ps1") `
        -Destination (Join-Path $ProjectRoot "dist\3d-globe\install_windows.ps1") -Force
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "uninstall_windows.ps1") `
        -Destination (Join-Path $ProjectRoot "dist\3d-globe\uninstall_windows.ps1") -Force
    $Archive = Join-Path $ProjectRoot "dist\3d-globe-windows.zip"
    Compress-Archive -Path (Join-Path $ProjectRoot "dist\3d-globe") `
        -DestinationPath $Archive -CompressionLevel NoCompression -Force
    Write-Host "Build ready: $ProjectRoot\dist\3d-globe\3d-globe.exe"
    Write-Host "Install package ready: $Archive"
}
finally {
    Pop-Location
}
