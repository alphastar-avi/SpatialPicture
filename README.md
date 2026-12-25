# SpatialPicture

Minimal native macOS app that turns any local 2D photo into an interactive 3D Gaussian-splat preview using macOS's built-in `SpatialPhotosRelive` assets read-only and in memory. No extra model weights are downloaded and nothing is cached to disk.

## Requirements

- Apple Silicon Mac running macOS 27
- macOS Photos spatial assets present at `/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Photos_SpatialPhotosRelive` (open Photos once if missing)
- Xcode 27 (only required when building from source)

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
open build/SpatialPicture.app --args /path/to/photo.jpg
```

Headless smoke test:

```sh
./build/SpatialPicture.app/Contents/MacOS/SpatialPicture --smoke-test /path/to/photo.jpg
```

## Controls

- `P` or Splats/Points toggle: switch between full Gaussian splats and point cloud
- Settings button: point size, density, opacity cutoff, True Color / Depth palette, depth strength, drift speed, fit/fill
- Drag: move camera X/Y
- Scroll / Pinch: zoom in/out
- `W`/`A`/`S`/`D` or Arrow keys: move camera (`Q`/`E` for vertical)
- `Space`: toggle auto-drift
- `R`: reset camera
- `Cmd+O` or drag-and-drop: open another photo

## Notes

- Reads system assets strictly read-only; never modifies SIP, system files, or your Photos library.
- Depends on private macOS frameworks (`AlchemistBase` and `CoreRE3DGSFoundation`). Future macOS updates may change their ABI.
- Declaration/link stubs in `Stubs/` are from the MIT-licensed [elliotttate/SpatialSlideshow](https://github.com/elliotttate/SpatialSlideshow) project and contain no Apple binaries or model weights.
