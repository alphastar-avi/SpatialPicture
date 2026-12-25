# Architecture

High-level overview of how `SpatialPicture` works, intended for contributors and agents picking up the codebase.

## Overview

`SpatialPicture` is a minimal, zero-dependency native macOS app built directly with `clang++` and `swiftc` via `build.sh` (no Xcode project, no Swift packages, no bundled weights, no disk cache). It runs macOS's installed `SpatialPhotosRelive` Core ML models in place via `AlchemistBase`, keeps the returned Gaussian buffers in GPU memory, and renders them in two modes (`Splats` and `Point Cloud`) for both the interactive preview window and an optional motion-driven desktop wallpaper.

## File Map

- `build.sh`: Compiles `Sources/GaussianRenderer.mm` and the Swift sources into `build/SpatialPicture.app` targeting `arm64-apple-macos27.0`, writes `Info.plist` (including `NSMotionUsageDescription`), and ad-hoc signs the bundle.
- `Stubs/`: Declaration/link-time stubs (`AlchemistBase.swiftinterface`, `libAlchemistBase.tbd`) used to link `/System/Library/PrivateFrameworks/AlchemistBase.framework` in place.
- `Sources/SpatialPipeline.swift`: Locates the `joint_predictor` and `fov` `.mlmodelc` bundles under `/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Photos_SpatialPhotosRelive/purpose_auto`, converts input images into orientation-corrected, SDR tone-mapped sRGB `CVPixelBuffer`s, caches the loaded `ALCBasePipeline`, and returns a `SpatialGaussianScene`.
- `Sources/GaussianRenderer.h` / `Sources/GaussianRenderer.mm`: Objective-C++ adapter over `CoreRE3DGSFoundation` (loaded via `dlopen`) for `Splats` mode, plus a runtime-compiled MSL shader for `Point Cloud` mode (`True Color` and `Depth Map`).
- `Sources/MotionSensor.swift`: Dual-source motion tracker supporting the internal Apple Silicon SPU accelerometer (`IOKit` / `AppleSPUHIDDevice`) and AirPods spatial head tracking (`CoreMotion` / `CMHeadphoneMotionManager`). Applies baseline calibration, continuous deadband filtering, and low-pass smoothing, and shuts down hardware/timers when disabled, idle, or occluded.
- `Sources/WallpaperHost.swift`: Hosts a borderless desktop-level `NSWindow` (`CGWindowLevelForKey(.desktopWindow)`) driven by a cloned `SpatialGaussianScene`. Renders into double-buffered `IOSurface`-backed Metal textures and displays completed `CGImage` frames on a layer-hosted `CALayer`.
- `Sources/SpatialPictureApp.swift`: SwiftUI shell, toolbar, non-overlapping right-hand inspector, `MTKView` preview viewport, PNG snapshot export, `MenuBarExtra` (shown only while wallpaper is active), and `--smoke-test` CLI runner.
- `.github/workflows/release.yml`: Builds on GitHub's `xcode-27` runner, packages a zip with `ditto` and SHA-256 checksum, and publishes a GitHub Release with `xattr -cr` / `chmod +x` install steps on every `v*` tag.

## Data Flow

```text
Image file (drop / Cmd+O / CLI arg)
  -> SpatialPipeline (tone-mapped sRGB CVPixelBuffer)
  -> ALCBasePipeline (SpatialPhotosRelive, read-only)
  -> SpatialGaussianScene (packed MTLBuffers, in memory)
       |-- Preview MTKView (single shared MTLCommandQueue; also handles Cmd+S PNG snapshot)
       +-- WallpaperHost (cloneWithError: shares immutable MTLBuffers on its own MTLCommandQueue)
             <- MotionSensor (normalized offsetPublisher; pauses when resting/occluded)
```

## Key Invariants

1. **Single `MTLCommandQueue` per `SpatialGaussianScene`.** Each scene instance binds to one command queue to avoid racing internal renderer state, matrices, and render targets. Preview rendering and `Cmd+S` snapshot export share one `MTLCommandQueue` (snapshots capture on the next `draw(in:)` call). Desktop wallpaper rendering calls `cloneWithError:`, which allocates a brand-new `SpatialGaussianScene` instance sharing the immutable packed `MTLBuffer`s with its own `GSAsset`, `GSRenderer`, `GSSorter`, and command queue.
2. **Buffer and shader formats.** `AlchemistBase` outputs `L00h` half-float `CVPixelBuffer`s whose total byte size (`width * height * 2`) equals `gaussianCount * elementBytes` (`alphas: 2`, `positions/scales/colors: 6`, `rotations: 8`). The `colors` buffer stores degree-0 spherical harmonics (`rgb = clamp(0.5 + 0.28209479 * sh, 0, 1)`). Metal `half3` is 8-byte aligned, so the point-cloud shader reads tightly packed buffers via `const device half *` with manual `* 3` indexing. Depth coloring uses the 5th-95th depth percentiles so even shallow scenes span the palette.
3. **Desktop wallpaper layer model.** `WallpaperHost` uses a **layer-hosted** `NSView` (`host.layer = rootLayer` before `host.wantsLayer = true`) and assigns completed `CGImage` bitmaps to `rootLayer.contents`. Avoid switching back to a layer-backed `NSView` or paused `CAMetalLayer` swapchain at desktop window level.
4. **Preview layout and GPU discipline.** `ContentView` places `SpatialMetalView` and `InspectorView` side-by-side in an `HStack` rather than a floating overlay/inspector so hit-testing never conflicts with `MTKView`, and uses an opaque card background to avoid live blur over Metal during scrolling. Both preview and wallpaper pause Metal drawing when stationary/occluded.
5. **No runtime logging.** Keep normal GUI launches silent (only `--smoke-test` writes to stdout/stderr).

## Verification

Always run `./build.sh` plus the headless smoke tests after changing renderer, pipeline, or cloning code. Always include `--test-clone`, which renders the original scene on queue A before cloning and rendering on queue B (asserting distinct scene instances).
