import AppKit
import MetalKit
import CoreImage
import Combine
import simd

struct WallpaperSnapshot {
    let photoName: String
    let renderMode: SpatialRenderMode
    let pointSize: Float
    let pointDensity: Float
    let pointMinOpacity: Float
    let pointColorMode: SpatialPointColorMode
    let depthStrength: Float
    let fitToWindow: Bool
    let baseOffset: SIMD3<Float>
    let zoom: Float

    var modeLabel: String {
        switch renderMode {
        case .splats: return "Splats"
        case .pointCloud:
            return pointColorMode == .depth ? "Point Cloud (Depth)" : "Point Cloud"
        @unknown default: return "3D"
        }
    }
}

private final class DesktopWallpaperWindow: NSWindow {
    init(screen: NSScreen) {
        super.init(
            contentRect: screen.frame,
            styleMask: [.borderless, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.desktopWindow)))
        backgroundColor = .black
        ignoresMouseEvents = true
        collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle]
        isOpaque = true
        hasShadow = false
        isReleasedWhenClosed = false
    }
}

/// Renders a cloned SpatialGaussianScene on the macOS desktop layer.
/// Pauses GPU rendering completely when resting or occluded (0% GPU/CPU at rest).
@MainActor
final class WallpaperHost: NSObject, ObservableObject, MTKViewDelegate {
    @Published private(set) var isActive = false
    @Published var isPaused = false {
        didSet {
            if isPaused {
                mtkView?.isPaused = true
                mtkView?.enableSetNeedsDisplay = false
            } else {
                mtkView?.enableSetNeedsDisplay = true
                requestFrame()
            }
            onDemandChange?()
        }
    }
    @Published private(set) var isOccluded = false {
        didSet { onDemandChange?() }
    }
    @Published private(set) var summary: String = "Not active"

    var onDemandChange: (() -> Void)?

    private var window: DesktopWallpaperWindow?
    private var mtkView: MTKView?
    private var device: MTLDevice?
    private var queue: MTLCommandQueue?
    private var ciContext: CIContext?
    private var scene: SpatialGaussianScene?
    private var snapshot: WallpaperSnapshot?
    private var motionOffset = SIMD2<Float>(0, 0)
    private let inFlight = DispatchSemaphore(value: 2)
    private let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
    private var cancellables = Set<AnyCancellable>()
    private var observers: [NSObjectProtocol] = []

    func activate(sourceScene: SpatialGaussianScene,
                  device: MTLDevice,
                  snapshot: WallpaperSnapshot,
                  sensor: MotionSensor) throws {
        // Clone shares the exact packed Metal buffers (0 extra model inference or VRAM copies)
        // while keeping an isolated command queue/sorter/renderer for the desktop window.
        let cloned = try sourceScene.clone()
        stop()

        self.device = device
        self.queue = device.makeCommandQueue()
        self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        self.scene = cloned
        self.snapshot = snapshot
        self.motionOffset = sensor.offset
        self.isPaused = false

        guard let screen = NSScreen.main ?? NSScreen.screens.first else {
            throw NSError(domain: "SpatialPicture.Wallpaper", code: 1, userInfo: [NSLocalizedDescriptionKey: "No display available."])
        }

        let win = DesktopWallpaperWindow(screen: screen)
        let view = MTKView(frame: CGRect(origin: .zero, size: screen.frame.size), device: device)
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.clearColor = MTLClearColor(red: 0.01, green: 0.01, blue: 0.015, alpha: 1.0)
        view.preferredFramesPerSecond = 60
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.delegate = self
        win.contentView = view
        win.orderBack(nil)

        self.window = win
        self.mtkView = view
        self.isActive = true
        self.summary = "\(snapshot.photoName) · \(snapshot.modeLabel)"
        self.isOccluded = !win.occlusionState.contains(.visible)

        sensor.offsetPublisher
            .receive(on: DispatchQueue.main)
            .sink { [weak self] next in
                guard let self, self.isActive, !self.isPaused, !self.isOccluded else { return }
                self.motionOffset = next
                self.requestFrame()
            }
            .store(in: &cancellables)

        let occObs = NotificationCenter.default.addObserver(
            forName: NSWindow.didChangeOcclusionStateNotification,
            object: win,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, let win = self.window else { return }
                let occluded = !win.occlusionState.contains(.visible)
                if self.isOccluded != occluded {
                    self.isOccluded = occluded
                    if !occluded && !self.isPaused {
                        self.requestFrame()
                    }
                }
            }
        }

        let screenObs = NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, let win = self.window, let view = self.mtkView,
                      let screen = NSScreen.main ?? NSScreen.screens.first else { return }
                win.setFrame(screen.frame, display: true)
                view.frame = CGRect(origin: .zero, size: screen.frame.size)
                self.requestFrame()
            }
        }

        observers = [occObs, screenObs]
        requestFrame()
        onDemandChange?()
    }

    func stop() {
        for obs in observers {
            NotificationCenter.default.removeObserver(obs)
        }
        observers.removeAll()
        cancellables.removeAll()
        mtkView?.delegate = nil
        mtkView = nil
        window?.close()
        window = nil
        scene = nil
        snapshot = nil
        queue = nil
        ciContext = nil
        isActive = false
        isPaused = false
        isOccluded = false
        summary = "Not active"
        onDemandChange?()
    }

    private func requestFrame() {
        mtkView?.setNeedsDisplay(mtkView?.bounds ?? .zero)
    }

    // MARK: - MTKViewDelegate

    nonisolated func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    nonisolated func draw(in view: MTKView) {
        MainActor.assumeIsolated {
            renderFrame(in: view)
        }
    }

    private func renderFrame(in view: MTKView) {
        guard let scene, let snapshot, let queue, let ciContext,
              let drawable = view.currentDrawable,
              inFlight.wait(timeout: .now()) == .success,
              let cmd = queue.makeCommandBuffer() else {
            return
        }
        cmd.addCompletedHandler { [inFlight] _ in inFlight.signal() }

        let w = Int(view.drawableSize.width)
        let h = Int(view.drawableSize.height)
        guard w > 0, h > 0 else {
            inFlight.signal()
            return
        }

        let s = snapshot.depthStrength
        let ox = (snapshot.baseOffset.x + motionOffset.x) * s
        let oy = (snapshot.baseOffset.y + motionOffset.y) * s
        let oz = snapshot.baseOffset.z * s

        do {
            let image = try scene.encodeFrame(
                with: cmd,
                width: UInt(w),
                height: UInt(h),
                fit: snapshot.fitToWindow,
                offsetX: ox,
                offsetY: oy,
                offsetZ: oz,
                zoom: snapshot.zoom,
                mode: snapshot.renderMode,
                pointSize: snapshot.pointSize,
                pointDensity: snapshot.pointDensity,
                pointMinOpacity: snapshot.pointMinOpacity,
                pointColorMode: snapshot.pointColorMode
            )
            let dest = CIRenderDestination(
                width: w,
                height: h,
                pixelFormat: view.colorPixelFormat,
                commandBuffer: cmd,
                mtlTextureProvider: { drawable.texture }
            )
            dest.colorSpace = srgb
            try ciContext.startTask(toRender: image, to: dest)
            cmd.present(drawable)
            cmd.commit()
        } catch {
            cmd.commit()
        }
    }
}
