# 3D Globe

A hand-controlled Earth visualization built with Python, OpenCV, NumPy, and MediaPipe. The webcam tracks hand landmarks while an antialiased, lit Earth, geographic overlays, animated routes, and an OpenCV control panel are drawn in real time.

## Features

- Gesture controls for summoning, positioning, zooming, rotating, pausing, and dismissing the Earth.
- Smooth two-way horizontal rotation with swipe-driven speed, inertia, and friction; independent vertical pitch control.
- 8K NASA Blue Marble surface imagery and 8K satellite-derived cloud detail, rendered with size-adaptive sampling, shaded day/night lighting, cloud shadows, a cyan atmospheric rim, and edge-safe antialiasing.
- Natural cloud cover drifts subtly over the globe; the original Earth texture remains available as a fallback.
- Optional OpenCL acceleration for texture remapping and lighting, with a CPU fallback. The 8K source remains available while 4K working maps and a size-adaptive sphere grid keep per-frame rendering practical.
- Natural Earth country borders, selectable city/country details, airport locations, and animated great-circle flight routes.
- Click a city marker to fly smoothly to it, or press Enter to fly to the selected city.
- Three guided offline exploration missions fly between selected cities, narrate each stop, and highlight relevant flight routes.
- Real-time solar terminator and day/night shading, plus accurate IANA city-local clocks with daylight-saving time.
- The solar position uses NOAA's fractional-year equation-of-time and declination model; bundled `tzdata` keeps city clocks correct on Windows. [NOAA solar equations](https://www.gml.noaa.gov/grad/solcalc/solareqns.PDF)
- Optional live temperature, conditions, humidity, precipitation, wind, and cloud-cover overlays for mapped cities.
- A city-linked tourist slideshow with three landmarks for every mapped city. City photos are bundled for offline viewing, auto-advance every seven seconds, and show a dotted leader from the live projected city marker to a card outside the globe.
- Photo credits, license labels, and source-file links are included in the gallery and [city photo source list](assets/city_galleries/SOURCES.md). The gallery assets use Wikimedia Commons photos with attribution-friendly licenses.
- Clickable on-screen switches and keyboard shortcuts for display options.
- Deterministic cached star field when Space background is enabled.
- Persistent user settings for camera, window size, fullscreen, display layers, and selected city.
- Optional Windows portable-folder build through PyInstaller; preferences and the writable tracking model live under the current user's Local AppData.

## Windows installation

Use Python 3.12 and Windows PowerShell from the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Persistent settings

The application saves preferences automatically. On Windows they are stored in `%LOCALAPPDATA%\3d-globe\settings.json`; the bundled tracking model is copied there on first launch so the packaged application does not need to write inside its install folder. Remove that settings file to restore defaults.

## Build a Windows portable folder

Install the optional build dependency and create the distributable `onedir` package:

```powershell
python -m pip install -r requirements-build.txt
python earth.py --self-test
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The result is `dist\3d-globe\3d-globe.exe`. Distribute the entire `dist\3d-globe` folder; the executable depends on the adjacent runtime files. The package includes the Earth/cloud/geography assets and the MediaPipe model and is built on the target Windows/Python architecture. This is a portable folder build, not an installer.

## Automated Windows builds

GitHub Actions runs the full test suite, initializes the app without a webcam, builds and installs the user-level package on Python 3.12, smoke-tests the installed executable, and uninstalls it. A successful run uploads `3d-globe-windows-installer-python312` as a workflow artifact for 14 days. The workflow runs on pushes to `main` or `master`, pull requests, version tags, and manual dispatch. It validates and packages builds; it does not publish a public GitHub Release.

## Install and uninstall on Windows

The build creates `dist\3d-globe-windows.zip`. Extract it, then run the installer script from the extracted `3d-globe` folder:

```powershell
Expand-Archive .\dist\3d-globe-windows.zip -DestinationPath .\3d-globe-package
powershell -ExecutionPolicy Bypass -File .\3d-globe-package\3d-globe\install_windows.ps1
```

The per-user install goes to `%LOCALAPPDATA%\Programs\3d-globe` and adds a Start Menu shortcut; it does not require administrator access. To uninstall, run `powershell -ExecutionPolicy Bypass -File "$env:LOCALAPPDATA\Programs\3d-globe\uninstall_windows.ps1"`. User settings and the tracking model remain in `%LOCALAPPDATA%\3d-globe` after uninstall.

## Run

```powershell
python earth.py
```

The Hand Landmarker model downloads into `models/` the first time the application runs. Select another webcam with `python earth.py --camera 1`.

## Gestures

- Pinch with both hands, bring them together, then pull them apart to summon Earth.
- Keep both pinches and move your hands to reposition and resize the globe.
- Hold one pinch and raise the other hand's index and middle fingers. Swipe left or right to set rotation direction and speed; hold the pose to keep spinning.
- Swipe the raised fingers upward or downward to adjust pitch.
- Hold both open palms for about a second to pause or resume.
- Hold one closed fist to dismiss the visible globe.
- Brief one-hand tracking dropouts are bridged to reduce gesture flicker. Either hand can pinch or rotate.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| `R` | Reset globe and orientation |
| `Q` or `Escape` | Quit |
| `F` | Toggle fullscreen |
| `Space` | Pause or resume |
| `M` | Toggle city markers |
| `T` | Toggle flight routes |
| `G` | Toggle atmospheric glow |
| `C` | Toggle cloud layer |
| `O` | Toggle country borders |
| `W` | Toggle live weather overlay |
| `H` | Hide or show the webcam hand landmark overlay |
| `P` | Open or close the selected city's photo slideshow |
| `B` | Toggle the space background |
| Arrow keys | Rotate yaw and pitch |
| `+` / `-` | Zoom in or out |
| `E` | Start the next mission or advance to its next stop |
| `1` / `2` / `3` | Start Daylight, Atlantic, or Pacific Rim mission |
| `N` | Advance to the next mission stop |
| `X` | End the active mission |
| `Enter` | Fly to the selected city |

The top panel also has clickable Places, Cities, Routes, Glow, Clouds, Space, Borders, Weather, Explore, Hide Hands, and Reset controls. Hide Hands hides only the drawn landmark skeletons and pinch rings; webcam tracking remains active so gestures keep controlling the globe. Click a city marker to fly there and open its slideshow. Use the card's larger previous/next buttons, pause/play control, or close button; the buttons highlight when hovered and briefly press in when clicked. The dotted leader is calculated from the same spherical projection as the geographic layers, so it tracks the selected city during rotation; it hides when that city rotates to the far side of Earth.

Weather is fetched in the background when the overlay is enabled and refreshes every 15 minutes. It requires an internet connection; the rest of the globe works offline. Weather values are current model conditions for the listed cities, not a live radar feed. The in-app weather card credits Open-Meteo; its free API is for non-commercial use and requires attribution. See the [API terms](https://open-meteo.com/en/terms) and [data licence](https://open-meteo.com/en/license) before distributing or using it commercially.

## Renderer status

OpenCV OpenCL is used for base texture mapping and lighting only when the runtime reports an available OpenCL GPU and the GPU operations succeed. A first-frame timing check disables OpenCL if transfers make it slower than CPU rendering. The panel reports `OpenCL GPU (mapping + lighting)` only when that GPU path runs; otherwise it reports CPU mode. Cloud and border mapping, final compositing, the panel, and camera tracking run on the CPU.

## Webcam troubleshooting

Close other applications using the camera, then try `--camera 1`. In Windows, open **Settings → Privacy & security → Camera**, enable **Camera access** and **Let desktop apps access your camera**, then restart the terminal or IDE running Python. The application tries DirectShow, Media Foundation, and OpenCV's default backend on Windows.

## Checks

Run both copies of the control suite and the camera-free integration self-test:

```powershell
python -m unittest test_controls.py -v
python -m unittest discover -s tests -v
python earth.py --self-test
```

The self-test initializes MediaPipe and rendering without opening a webcam. The pretrained model must be present in `models/` or downloadable on the first run.

## Project structure

```text
3d-globe/
├── assets/earth_8k.jpg    NASA Blue Marble surface texture (8,192 × 4,096)
├── assets/earth.jpg       Legacy fallback Earth texture
├── assets/earth_clouds_8192.png High-resolution cloud opacity map
├── assets/ne_110m_admin_0_countries.shp Country boundary geometry
├── assets/GEOGRAPHY_DATA.txt Data source attribution
├── assets/city_galleries/     Offline landmark photos and licensed source catalog
├── tools/download_city_galleries.py   Reproducible Commons photo downloader
├── models/                 Downloaded MediaPipe model (ignored by Git)
├── controls.py             Gesture recognition and globe interaction state
├── tracking.py             Webcam, MediaPipe model, and hand overlays
├── geography.py            Editable cities, airports, and route data
├── missions.py             Offline guided exploration mission data and state
├── solar.py                NOAA-based Sun position and timezone helpers
├── renderer.py             Sphere, atmosphere, OpenCL/CPU render paths
├── earth.py                Application loop and OpenCV control panel
├── settings.py             Persistent validated preferences
├── app_paths.py            Resource and user-data locations
├── weather.py              Optional asynchronous current-weather client
├── 3d-globe.spec           PyInstaller Windows bundle recipe
├── build_windows.ps1       Windows portable-folder build script
├── install_windows.ps1     Per-user installer copied into the build
├── uninstall_windows.ps1   Per-user uninstall script
├── .github/workflows/      Windows CI and build artifact workflow
├── test_controls.py        Direct control and rendering test suite
└── tests/test_controls.py  Discovery-compatible regression suite
```

Texture and geography provenance is documented in [assets/GEOGRAPHY_DATA.txt](assets/GEOGRAPHY_DATA.txt). The primary surface is NASA Blue Marble; the detailed cloud-opacity map is from the CC0 daily-cloud-maps archive. Legacy fallback textures are from [Three.js planet textures](https://github.com/mrdoob/three.js/tree/dev/examples/textures/planets). Country boundaries: [Natural Earth 1:110m Admin 0 Countries](https://www.naturalearthdata.com/downloads/110m-cultural-vectors/110m-admin-0-countries/) (public domain). Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0 data). Hand Landmarker: [MediaPipe Hand Landmarker model](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).
