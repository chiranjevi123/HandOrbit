# PyInstaller onedir build for Windows 10/11 and Python 3.12.
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

project = Path(SPECPATH)
mediapipe_datas, mediapipe_binaries, mediapipe_hidden = collect_all("mediapipe")
tzdata_datas, tzdata_binaries, tzdata_hidden = collect_all("tzdata")

a = Analysis(
    [str(project / "earth.py")],
    pathex=[str(project)],
    binaries=mediapipe_binaries + tzdata_binaries,
    datas=mediapipe_datas + tzdata_datas + [
        (str(project / "assets"), "assets"),
        (str(project / "models" / "hand_landmarker.task"), "models"),
    ],
    hiddenimports=mediapipe_hidden + tzdata_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="3d-globe",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
dist = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="3d-globe",
)
