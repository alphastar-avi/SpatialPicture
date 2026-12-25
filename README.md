# SpatialPicture

Minimal native macOS app that turns any local 2D photo into an interactive 3D Gaussian-splat or point-cloud preview and live accelerometer-driven desktop wallpaper, using macOS's built-in `SpatialPhotosRelive` assets read-only and in memory. No extra model weights are downloaded and nothing is cached to disk.

## Requirements

- Apple Silicon Mac running macOS 27
- macOS Photos spatial assets present at `/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Photos_SpatialPhotosRelive` (open Photos once if missing)
- Xcode 27 (only required when building from source)
- Motion parallax: Apple Silicon MacBook accelerometer (internal SPU) or AirPods with spatial head tracking

## Install from Releases

Download the zip from the [Releases](https://github.com/alphastar-avi/SpatialPicture/releases) page, unzip it, move `SpatialPicture.app` to `/Applications`, and remove Gatekeeper quarantine (the app is ad-hoc signed, not notarized):

```sh
xattr -cr /Applications/SpatialPicture.app
chmod +x /Applications/SpatialPicture.app/Contents/MacOS/SpatialPicture
open /Applications/SpatialPicture.app
```

## Build from Source

```sh
git clone https://github.com/alphastar-avi/SpatialPicture.git
cd SpatialPicture
chmod +x build.sh
./build.sh
open build/SpatialPicture.app
```

## Usage

Open any photo by dragging it into the window, pressing `Cmd+O`, or passing a path:

```sh
open /Applications/SpatialPicture.app --args /path/to/photo.jpg
```

Headless smoke tests:

```sh
./build/SpatialPicture.app/Contents/MacOS/SpatialPicture --smoke-test /path/to/photo.jpg
./build/SpatialPicture.app/Contents/MacOS/SpatialPicture --smoke-test /path/to/photo.jpg out.png --points
./build/SpatialPicture.app/Contents/MacOS/SpatialPicture --smoke-test /path/to/photo.jpg out.png --depth-points
./build/SpatialPicture.app/Contents/MacOS/SpatialPicture --smoke-test /path/to/photo.jpg --test-clone
```

## Controls

- Toolbar `Splats` / `Point Cloud` picker or `P`: switch render mode
- `Set Wallpaper` button: apply the current view (Splats, Point Cloud, or Depth Map) as a live desktop wallpaper; a menu bar extra appears while active so you can pause, toggle motion, calibrate, or stop even after closing the main window
- Right panel (`Opt+Cmd+I`): framing (`Fit` / `Fill`), point cloud controls (`True Color` / `Depth Map`, point size, density, opacity cutoff), desktop wallpaper controls, accelerometer/motion settings (`Enable Motion` master toggle, `Mac` / `AirPods`, `Use in Preview`, sensitivity, smoothing, deadzone, sample rate, invert X/Y, calibrate), camera controls (auto-drift, depth strength, drift speed, zoom, presets), snapshot export, and scene info
- Drag / `WASD` / Arrow keys (`Q`/`E` for vertical): move camera
- Scroll / Pinch: zoom in/out
- `Space`: toggle auto-drift (turn off for 0% idle GPU)
- `R`: reset camera
- `Cmd+S`: save current view as PNG
- `Cmd+O` or drag-and-drop: open another photo

## Motion & Performance Defaults

- Sample rate: `30 Hz` (`15-20 Hz` for lower power, `60 Hz` for AirPods head tracking)
- Smoothing: `55%-70%`
- Deadzone: `250-600` on a steady desk (`600-1200` if typing on the laptop)
- GPU usage comes from sorting and rasterizing ~1.18M Gaussian splats, not the accelerometer (`<1%` CPU). Point Cloud skips sorting and is lighter; both preview and wallpaper pause rendering when resting or covered.

## Notes

- See [ARCHITECTURE.md](ARCHITECTURE.md) for the high-level design and key invariants.
- Reads system assets strictly read-only; never modifies SIP, system files, or your Photos library.
- Depends on private macOS frameworks (`AlchemistBase` and `CoreRE3DGSFoundation`). Future macOS updates may change their ABI.
- Declaration/link stubs in `Stubs/` are from the MIT-licensed [elliotttate/SpatialSlideshow](https://github.com/elliotttate/SpatialSlideshow) project and contain no Apple binaries or model weights.
