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
        backgroundColor = NSColor(calibratedRed: 0.01, green: 0.01, blue: 0.015, alpha: 1.0)
        ignoresMouseEvents = true
        collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle]
        isOpaque = true
        hasShadow = false
        isReleasedWhenClosed = false
    }
}

/// Renders a cloned SpatialGaussianScene on the macOS desktop layer.
/// Uses display-synced 60 fps only while actively moving, and pauses completely at rest.
@MainActor
final class WallpaperHost: NSObject, ObservableObject, MTKViewDelegate {
    @Published private(set) var isActive = false
    @Published var isPaused = false {
        didSet {
            updateLoopState()
            onDemandChange?()
        }
    }
    @Published private(set) var isOccluded = false {
        didSet {
            updateLoopState()
            onDemandChange?()
        }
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
    private var isSensorActive = false
    private var forceNextWait = false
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
        self.motionOffset = sensor.isEnabled ? sensor.offset : .zero
        self.isSensorActive = (sensor.engineState == .active)
        self.isPaused = false
        self.isOccluded = false

        guard let screen = NSScreen.main ?? NSScreen.screens.first else {
            throw NSError(domain: "SpatialPicture.Wallpaper", code: 1, userInfo: [NSLocalizedDescriptionKey: "No display available."])
        }

        let win = DesktopWallpaperWindow(screen: screen)
        let scale = screen.backingScaleFactor > 0 ? screen.backingScaleFactor : 2.0
        let view = MTKView(frame: CGRect(origin: .zero, size: screen.frame.size), device: device)
        view.autoresizingMask = [.width, .height]
        view.wantsLayer = true
        view.layerContentsRedrawPolicy = .onSetNeedsDisplay
        view.autoResizeDrawable = true
        view.drawableSize = CGSize(width: screen.frame.width * scale, height: screen.frame.height * scale)
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.clearColor = MTLClearColor(red: 0.01, green: 0.01, blue: 0.015, alpha: 1.0)
        view.preferredFramesPerSecond = 60
        view.enableSetNeedsDisplay = false
        view.isPaused = true
        view.delegate = self
        win.contentView = view
        win.setFrame(screen.frame, display: true)
        win.orderBack(nil)
        win.displayIfNeeded()

        self.window = win
        self.mtkView = view
        self.isActive = true
        self.summary = "\(snapshot.photoName) · \(snapshot.modeLabel)"

        // Draw the first frame synchronously so the desktop shows the 3D scene immediately.
        self.forceNextWait = true
        view.draw()
        self.forceNextWait = false

        // Safety retry on next turn in case WindowServer hadn't finished backing store setup.
        DispatchQueue.main.async { [weak self] in
            guard let self, self.isActive else { return }
            self.renderImmediate()
        }

        sensor.offsetPublisher
            .receive(on: DispatchQueue.main)
            .sink { [weak self] next in
                guard let self, self.isActive, !self.isPaused, !self.isOccluded else { return }
                self.motionOffset = next
                if self.mtkView?.isPaused == true {
                    self.renderImmediate()
                }
            }
            .store(in: &cancellables)

        sensor.$engineState
            .receive(on: DispatchQueue.main)
            .sink { [weak self] state in
                guard let self else { return }
                let moving = (state == .active)
                if self.isSensorActive != moving {
                    self.isSensorActive = moving
                    self.updateLoopState()
                    if !moving && self.isActive && !self.isPaused && !self.isOccluded {
                        self.renderImmediate()
                    }
                }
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
                        self.renderImmediate()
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
                let s = screen.backingScaleFactor > 0 ? screen.backingScaleFactor : 2.0
                win.setFrame(screen.frame, display: true)
                view.frame = CGRect(origin: .zero, size: screen.frame.size)
                view.drawableSize = CGSize(width: screen.frame.width * s, height: screen.frame.height * s)
                if !self.isPaused && !self.isOccluded {
                    self.renderImmediate()
                }
            }
        }

        observers = [occObs, screenObs]
        updateLoopState()
        onDemandChange?()
    }

    func stop() {
        for obs in observers {
            NotificationCenter.default.removeObserver(obs)
        }
        observers.removeAll()
        cancellables.removeAll()
        mtkView?.isPaused = true
        mtkView?.delegate = nil
        mtkView = nil
        window?.close()
        window = nil
        scene = nil
        snapshot = nil
        queue = nil
        ciContext = nil
        isSensorActive = false
        isActive = false
        isPaused = false
        isOccluded = false
        summary = "Not active"
        onDemandChange?()
    }

    private func updateLoopState() {
        guard let view = mtkView else { return }
        let shouldRunLive = isActive && !isPaused && !isOccluded && isSensorActive
        view.isPaused = !shouldRunLive
    }

    private func renderImmediate() {
        guard isActive, !isPaused, !isOccluded, let view = mtkView else { return }
        view.draw()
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
              let window else { return }

        if view.drawableSize.width < 1 || view.drawableSize.height < 1 {
            let scale = window.backingScaleFactor > 0 ? window.backingScaleFactor : 2.0
            view.drawableSize = CGSize(width: window.frame.width * scale, height: window.frame.height * scale)
        }
        let w = Int(view.drawableSize.width)
        let h = Int(view.drawableSize.height)
        guard w > 0, h > 0, let drawable = view.currentDrawable else { return }

        let timeout: DispatchTime = forceNextWait ? .now() + 2.0 : .now()
        guard inFlight.wait(timeout: timeout) == .success,
              let cmd = queue.makeCommandBuffer() else {
            return
        }
        cmd.addCompletedHandler { [inFlight] _ in inFlight.signal() }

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
            if forceNextWait {
                cmd.waitUntilCompleted()
            }
        } catch {
            cmd.commit()
        }
    }
}
