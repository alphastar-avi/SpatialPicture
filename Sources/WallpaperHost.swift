import AppKit
import Metal
import CoreImage
import IOSurface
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

/// Renders a cloned SpatialGaussianScene onto a desktop-level NSWindow using a
/// layer-hosted CALayer updated with completed CGImages (rendered via IOSurface-backed
/// Metal textures). Works reliably on macOS 27 + Stage Manager behind icons and widgets,
/// and uses 0% GPU/CPU when resting or occluded.
@MainActor
final class WallpaperHost: NSObject, ObservableObject {
    @Published private(set) var isActive = false
    @Published var isPaused = false {
        didSet {
            if !isPaused && isActive && !isOccluded {
                scheduleRender()
            }
            onDemandChange?()
        }
    }
    @Published private(set) var isOccluded = false {
        didSet { onDemandChange?() }
    }
    @Published private(set) var summary: String = "Not active"

    var onDemandChange: (() -> Void)?
    var onError: ((String) -> Void)?

    private var window: DesktopWallpaperWindow?
    private var canvasView: NSView?
    private var rootLayer: CALayer?
    private var device: MTLDevice?
    private var queue: MTLCommandQueue?
    private var ciContext: CIContext?
    private var scene: SpatialGaussianScene?
    private var snapshot: WallpaperSnapshot?
    private var motionOffset = SIMD2<Float>(0, 0)

    private var surfaces: [IOSurface] = []
    private var textures: [MTLTexture] = []
    private var pixelWidth = 0
    private var pixelHeight = 0
    private var bytesPerRow = 0
    private var slotIndex = 0
    private var isRendering = false
    private var needsAnotherRender = false

    private let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
    private var cancellables = Set<AnyCancellable>()
    private var observers: [NSObjectProtocol] = []

    func activate(sourceScene: SpatialGaussianScene,
                  device: MTLDevice,
                  snapshot: WallpaperSnapshot,
                  sensor: MotionSensor) throws {
        let cloned = try sourceScene.clone()
        stop()

        self.device = device
        self.queue = device.makeCommandQueue()
        self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        self.scene = cloned
        self.snapshot = snapshot
        self.motionOffset = sensor.isEnabled ? sensor.offset : .zero
        self.isPaused = false
        self.isOccluded = false

        guard let screen = NSScreen.main ?? NSScreen.screens.first else {
            throw NSError(domain: "SpatialPicture.Wallpaper", code: 1, userInfo: [NSLocalizedDescriptionKey: "No display available."])
        }

        let backing = screen.backingScaleFactor > 0 ? screen.backingScaleFactor : 2.0
        let win = DesktopWallpaperWindow(screen: screen)
        let host = NSView(frame: CGRect(origin: .zero, size: screen.frame.size))
        host.autoresizingMask = [.width, .height]

        // Layer-hosted CALayer (assign layer BEFORE wantsLayer = true) so AppKit
        // never overwrites or clears layer.contents during layout/display passes.
        let layer = CALayer()
        layer.frame = CGRect(origin: .zero, size: screen.frame.size)
        layer.backgroundColor = CGColor(red: 0.01, green: 0.01, blue: 0.015, alpha: 1.0)
        layer.contentsGravity = snapshot.fitToWindow ? .resizeAspect : .resizeAspectFill
        layer.contentsScale = backing
        layer.isOpaque = true
        host.layer = layer
        host.wantsLayer = true

        win.contentView = host
        win.setFrame(screen.frame, display: true)
        win.orderBack(nil)

        self.window = win
        self.canvasView = host
        self.rootLayer = layer
        self.isActive = true
        self.summary = "\(snapshot.photoName) · \(snapshot.modeLabel)"

        try ensureSurfaces(for: screen, snapshot: snapshot)
        renderNow(waitSync: true)

        sensor.offsetPublisher
            .receive(on: DispatchQueue.main)
            .sink { [weak self] next in
                guard let self, self.isActive, !self.isPaused, !self.isOccluded else { return }
                self.motionOffset = next
                self.scheduleRender()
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
                        self.scheduleRender()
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
                guard let self, let win = self.window, let host = self.canvasView,
                      let layer = self.rootLayer, let snap = self.snapshot,
                      let screen = NSScreen.main ?? NSScreen.screens.first else { return }
                let scale = screen.backingScaleFactor > 0 ? screen.backingScaleFactor : 2.0
                win.setFrame(screen.frame, display: true)
                host.frame = CGRect(origin: .zero, size: screen.frame.size)
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                layer.frame = host.bounds
                layer.contentsScale = scale
                CATransaction.commit()
                try? self.ensureSurfaces(for: screen, snapshot: snap)
                if !self.isPaused && !self.isOccluded {
                    self.scheduleRender()
                }
            }
        }

        observers = [occObs, screenObs]
        onDemandChange?()
    }

    func stop() {
        for obs in observers {
            NotificationCenter.default.removeObserver(obs)
        }
        observers.removeAll()
        cancellables.removeAll()
        rootLayer?.contents = nil
        rootLayer = nil
        canvasView = nil
        window?.close()
        window = nil
        surfaces.removeAll()
        textures.removeAll()
        pixelWidth = 0
        pixelHeight = 0
        bytesPerRow = 0
        scene = nil
        snapshot = nil
        queue = nil
        ciContext = nil
        isRendering = false
        needsAnotherRender = false
        isActive = false
        isPaused = false
        isOccluded = false
        summary = "Not active"
        onDemandChange?()
    }

    private func ensureSurfaces(for screen: NSScreen, snapshot: WallpaperSnapshot) throws {
        guard let device else { return }
        // Splats sort/rasterize ~1.18M Gaussians; 1x points keeps tilt smooth on base Apple Silicon.
        let backing = screen.backingScaleFactor > 0 ? screen.backingScaleFactor : 2.0
        let scale: CGFloat = (snapshot.renderMode == .pointCloud) ? min(backing, 2.0) : 1.0
        let w = max(1, Int((screen.frame.width * scale).rounded()))
        let h = max(1, Int((screen.frame.height * scale).rounded()))
        if w == pixelWidth && h == pixelHeight && surfaces.count == 2 && textures.count == 2 {
            return
        }

        var newSurfaces: [IOSurface] = []
        var newTextures: [MTLTexture] = []
        let bpr = ((w * 4) + 63) & ~63
        let props: [IOSurfacePropertyKey: Any] = [
            .width: w,
            .height: h,
            .bytesPerElement: 4,
            .bytesPerRow: bpr,
            .allocSize: bpr * h,
            .pixelFormat: kCVPixelFormatType_32BGRA
        ]
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: w,
            height: h,
            mipmapped: false
        )
        texDesc.usage = [.renderTarget, .shaderRead]
        texDesc.storageMode = .shared

        for _ in 0..<2 {
            guard let surface = IOSurface(properties: props),
                  let tex = device.makeTexture(descriptor: texDesc, iosurface: surface, plane: 0) else {
                throw NSError(domain: "SpatialPicture.Wallpaper", code: 2, userInfo: [NSLocalizedDescriptionKey: "Could not allocate wallpaper buffer."])
            }
            newSurfaces.append(surface)
            newTextures.append(tex)
        }
        surfaces = newSurfaces
        textures = newTextures
        pixelWidth = w
        pixelHeight = h
        bytesPerRow = bpr
        slotIndex = 0
    }

    private func scheduleRender() {
        guard isActive, !isPaused, !isOccluded else { return }
        if isRendering {
            needsAnotherRender = true
            return
        }
        renderNow(waitSync: false)
    }

    private func renderNow(waitSync: Bool) {
        guard let scene, let snapshot, let queue, let ciContext,
              surfaces.count == 2, textures.count == 2 else { return }

        let slot = slotIndex % 2
        slotIndex += 1
        let surface = surfaces[slot]
        let tex = textures[slot]
        let w = pixelWidth
        let h = pixelHeight
        let bpr = bytesPerRow

        guard let cmd = queue.makeCommandBuffer() else { return }
        isRendering = true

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
                pixelFormat: .bgra8Unorm,
                commandBuffer: cmd,
                mtlTextureProvider: { tex }
            )
            dest.colorSpace = srgb
            try ciContext.startTask(toRender: image, to: dest)

            if waitSync {
                cmd.commit()
                cmd.waitUntilCompleted()
                isRendering = false
                if cmd.status == .completed {
                    if let cg = makeCGImage(from: surface, width: w, height: h, bytesPerRow: bpr) {
                        applyImage(cg)
                    } else {
                        onError?("Could not build wallpaper bitmap.")
                    }
                } else {
                    onError?(cmd.error?.localizedDescription ?? "Metal render failed (status \(cmd.status.rawValue)).")
                }
            } else {
                let srgbSpace = srgb
                nonisolated(unsafe) let surf = surface
                cmd.addCompletedHandler { [weak self] completed in
                    let cg: CGImage?
                    if completed.status == .completed {
                        cg = Self.buildCGImage(from: surf, width: w, height: h, bytesPerRow: bpr, colorSpace: srgbSpace)
                    } else {
                        cg = nil
                    }
                    let errMsg = completed.error?.localizedDescription
                    DispatchQueue.main.async {
                        guard let self else { return }
                        self.isRendering = false
                        if let cg, self.isActive {
                            self.applyImage(cg)
                        } else if let errMsg, self.isActive {
                            self.onError?(errMsg)
                        }
                        if self.needsAnotherRender && self.isActive && !self.isPaused && !self.isOccluded {
                            self.needsAnotherRender = false
                            self.renderNow(waitSync: false)
                        }
                    }
                }
                cmd.commit()
            }
        } catch {
            isRendering = false
            cmd.commit()
            onError?(error.localizedDescription)
        }
    }

    private func makeCGImage(from surface: IOSurface, width: Int, height: Int, bytesPerRow: Int) -> CGImage? {
        Self.buildCGImage(from: surface, width: width, height: height, bytesPerRow: bytesPerRow, colorSpace: srgb)
    }

    private nonisolated static func buildCGImage(from surface: IOSurface, width: Int, height: Int, bytesPerRow: Int, colorSpace: CGColorSpace) -> CGImage? {
        IOSurfaceLock(surface, .readOnly, nil)
        let data = Data(bytes: IOSurfaceGetBaseAddress(surface), count: bytesPerRow * height)
        IOSurfaceUnlock(surface, .readOnly, nil)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        let bitmapInfo = CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue)
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    private func applyImage(_ image: CGImage) {
        guard let layer = rootLayer else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        layer.contents = image
        CATransaction.commit()
    }
}
