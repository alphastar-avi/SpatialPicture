import SwiftUI
import AppKit
import MetalKit
import CoreImage
import UniformTypeIdentifiers

// MARK: - View Model

@MainActor
final class SpatialState: ObservableObject {
    @Published var scene: SpatialGaussianScene?
    @Published var status: String = "Drop any photo here or press ⌘O"
    @Published var isLoading = false
    @Published var errorText: String?
    @Published var photoName: String = ""
    @Published var infoLine: String = ""

    @Published var autoDrift = true
    @Published var fitToWindow = true
    @Published var depthStrength: Float = 1.0

    // Normalized interactive camera state
    var manualOffset = SIMD3<Float>(0, 0, 0)
    var zoom: Float = 1.06

    let device: MTLDevice? = MTLCreateSystemDefaultDevice()
    private let worker = DispatchQueue(label: "spatial.picture.worker", qos: .userInitiated)

    func resetCamera() {
        manualOffset = .zero
        zoom = 1.06
    }

    func pickPhoto() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            load(url: url)
        }
    }

    func load(url: URL) {
        guard !isLoading, let device else { return }
        isLoading = true
        errorText = nil
        status = "Starting…"
        let accessing = url.startAccessingSecurityScopedResource()
        nonisolated(unsafe) let mtlDevice = device
        worker.async {
            defer { if accessing { url.stopAccessingSecurityScopedResource() } }
            do {
                let loaded = try SpatialPipeline.generate(from: url, device: mtlDevice) { msg in
                    DispatchQueue.main.async { self.status = msg }
                }
                let formattedCount = NumberFormatter.localizedString(from: NSNumber(value: loaded.scene.gaussianCount), number: .decimal)
                let info = String(
                    format: "%dx%d  ·  %@ splats  ·  %.2fs",
                    Int(loaded.imageSize.width),
                    Int(loaded.imageSize.height),
                    formattedCount,
                    loaded.inferenceSeconds
                )
                DispatchQueue.main.async {
                    self.scene = loaded.scene
                    self.photoName = loaded.photoName
                    self.infoLine = info
                    self.resetCamera()
                    self.isLoading = false
                    self.status = ""
                }
            } catch {
                DispatchQueue.main.async {
                    self.errorText = error.localizedDescription
                    self.isLoading = false
                    self.status = ""
                }
            }
        }
    }
}

// MARK: - Interactive Metal Viewport

final class InteractiveMTKView: MTKView {
    weak var state: SpatialState?
    private var lastDrag: NSPoint?
    private var heldKeys = Set<UInt16>()

    override var acceptsFirstResponder: Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        window?.makeFirstResponder(self)
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDrag = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let state, let prev = lastDrag else { return }
        let pt = convert(event.locationInWindow, from: nil)
        let dx = Float(pt.x - prev.x) / max(Float(bounds.width), 1)
        let dy = Float(pt.y - prev.y) / max(Float(bounds.height), 1)
        state.manualOffset.x = clamp(state.manualOffset.x - dx * 2.8, -1.2, 1.2)
        state.manualOffset.y = clamp(state.manualOffset.y + dy * 2.8, -1.2, 1.2)
        lastDrag = pt
    }

    override func mouseUp(with event: NSEvent) {
        lastDrag = nil
    }

    override func scrollWheel(with event: NSEvent) {
        guard let state else { return }
        let delta = Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.004 : 0.05)
        state.zoom = clamp(state.zoom + delta, 0.75, 2.8)
    }

    override func magnify(with event: NSEvent) {
        guard let state else { return }
        state.zoom = clamp(state.zoom * (1.0 + Float(event.magnification)), 0.75, 2.8)
    }

    override func keyDown(with event: NSEvent) {
        heldKeys.insert(event.keyCode)
        if event.keyCode == 15 { // R
            state?.resetCamera()
        } else if event.keyCode == 49 { // Space
            state?.autoDrift.toggle()
        }
    }

    override func keyUp(with event: NSEvent) {
        heldKeys.remove(event.keyCode)
    }

    func stepKeyboard(dt: Float) {
        guard let state, !heldKeys.isEmpty else { return }
        let speed: Float = 1.1 * dt
        if heldKeys.contains(0) || heldKeys.contains(123) { state.manualOffset.x = clamp(state.manualOffset.x - speed, -1.2, 1.2) } // A / Left
        if heldKeys.contains(2) || heldKeys.contains(124) { state.manualOffset.x = clamp(state.manualOffset.x + speed, -1.2, 1.2) } // D / Right
        if heldKeys.contains(13) || heldKeys.contains(126) { state.manualOffset.z = clamp(state.manualOffset.z + speed, -1.2, 1.2) } // W / Up
        if heldKeys.contains(1) || heldKeys.contains(125) { state.manualOffset.z = clamp(state.manualOffset.z - speed, -1.2, 1.2) } // S / Down
        if heldKeys.contains(12) { state.manualOffset.y = clamp(state.manualOffset.y - speed, -1.2, 1.2) } // Q
        if heldKeys.contains(14) { state.manualOffset.y = clamp(state.manualOffset.y + speed, -1.2, 1.2) } // E
    }
}

private func clamp(_ v: Float, _ lo: Float, _ hi: Float) -> Float { min(max(v, lo), hi) }

struct SpatialMetalView: NSViewRepresentable {
    @ObservedObject var state: SpatialState

    func makeCoordinator() -> Coordinator { Coordinator(state: state) }

    func makeNSView(context: Context) -> InteractiveMTKView {
        let view = InteractiveMTKView(frame: .zero, device: state.device)
        view.state = state
        view.colorPixelFormat = .bgra8Unorm
        view.framebufferOnly = false
        view.clearColor = MTLClearColor(red: 0.03, green: 0.03, blue: 0.04, alpha: 1.0)
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = context.coordinator
        return view
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
        nsView.state = state
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        let state: SpatialState
        private let queue: MTLCommandQueue?
        private let ciContext: CIContext?
        private let inFlight = DispatchSemaphore(value: 2)
        private let startTime = CACurrentMediaTime()
        private var lastFrameTime = CACurrentMediaTime()
        private let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

        @MainActor
        init(state: SpatialState) {
            self.state = state
            self.queue = state.device?.makeCommandQueue()
            if let device = state.device {
                self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
            } else {
                self.ciContext = nil
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            guard let mtkView = view as? InteractiveMTKView else { return }
            let now = CACurrentMediaTime()
            let dt = Float(min(now - lastFrameTime, 0.05))
            lastFrameTime = now
            mtkView.stepKeyboard(dt: dt)

            guard let scene = state.scene,
                  let queue,
                  let ciContext,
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

            let t = Float(now - startTime)
            let driftX: Float = state.autoDrift ? sin(t * 0.65) * 0.48 : 0
            let driftY: Float = state.autoDrift ? sin(t * 0.42 + 1.1) * 0.22 : 0
            let driftZ: Float = state.autoDrift ? cos(t * 0.50) * 0.12 : 0
            let s = state.depthStrength

            do {
                let image = try scene.encodeFrame(
                    with: cmd,
                    width: UInt(w),
                    height: UInt(h),
                    fit: state.fitToWindow,
                    offsetX: (state.manualOffset.x + driftX) * s,
                    offsetY: (state.manualOffset.y + driftY) * s,
                    offsetZ: (state.manualOffset.z + driftZ) * s,
                    zoom: state.zoom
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
}

// MARK: - Minimal SwiftUI Shell

struct ContentView: View {
    @ObservedObject var state: SpatialState
    @State private var isDropTargeted = false

    var body: some View {
        ZStack {
            Color(red: 0.03, green: 0.03, blue: 0.04).ignoresSafeArea()

            if state.scene != nil {
                SpatialMetalView(state: state)
                    .ignoresSafeArea()
            }

            if state.scene == nil && !state.isLoading && state.errorText == nil {
                VStack(spacing: 14) {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 44, weight: .light))
                        .foregroundStyle(.secondary)
                    Text("Drop any photo here")
                        .font(.title2.weight(.medium))
                    Text("Uses macOS SpatialPhotosRelive in-place · no extra downloads")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Button("Open Photo…") { state.pickPhoto() }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .keyboardShortcut("o", modifiers: .command)
                }
                .padding(32)
            }

            if state.isLoading {
                VStack(spacing: 12) {
                    ProgressView().controlSize(.regular)
                    Text(state.status)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                .padding(.horizontal, 22)
                .padding(.vertical, 16)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            }

            if let errorText = state.errorText {
                VStack(spacing: 10) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.yellow)
                        .font(.title2)
                    Text(errorText)
                        .font(.callout)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 460)
                    Button("Open Another Photo…") { state.pickPhoto() }
                        .buttonStyle(.bordered)
                }
                .padding(22)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14))
            }

            if state.scene != nil {
                VStack {
                    Spacer()
                    controlBar
                        .padding(.horizontal, 16)
                        .padding(.bottom, 14)
                }
            }

            if isDropTargeted {
                RoundedRectangle(cornerRadius: 18)
                    .strokeBorder(.blue.opacity(0.85), lineWidth: 3)
                    .padding(12)
                    .allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard let item = providers.first else { return false }
            _ = item.loadObject(ofClass: URL.self) { url, _ in
                if let url {
                    DispatchQueue.main.async { state.load(url: url) }
                }
            }
            return true
        }
    }

    private var controlBar: some View {
        HStack(spacing: 14) {
            Button("Open…") { state.pickPhoto() }
                .keyboardShortcut("o", modifiers: .command)

            Toggle("Drift", isOn: $state.autoDrift)
                .toggleStyle(.button)
                .help("Toggle gentle parallax motion (Space)")

            Toggle(state.fitToWindow ? "Fit" : "Fill", isOn: $state.fitToWindow)
                .toggleStyle(.button)

            HStack(spacing: 6) {
                Text("Depth").font(.caption).foregroundStyle(.secondary)
                Slider(value: $state.depthStrength, in: 0...2.5)
                    .frame(width: 90)
                Text(String(format: "%.1f×", state.depthStrength))
                    .font(.caption.monospacedDigit())
                    .frame(width: 30, alignment: .trailing)
            }

            Button("Reset") { state.resetCamera() }
                .help("Reset view (R)")

            Spacer(minLength: 10)

            VStack(alignment: .trailing, spacing: 1) {
                Text(state.photoName)
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
                Text(state.infoLine)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.ultraThinMaterial, in: Capsule())
    }
}

// MARK: - App Entry Point (supports optional CLI photo path or --smoke-test <photo>)

@main
struct SpatialPictureApp: App {
    @StateObject private var state = SpatialState()

    init() {
        let args = CommandLine.arguments
        if args.count >= 3 && args[1] == "--smoke-test" {
            let url = URL(fileURLWithPath: args[2])
            let outURL = args.count >= 4 ? URL(fileURLWithPath: args[3]) : nil
            Self.runSmokeTest(url: url, outputURL: outURL)
            exit(0)
        }
    }

    var body: some Scene {
        WindowGroup("SpatialPicture") {
            ContentView(state: state)
                .frame(minWidth: 760, minHeight: 500)
                .onAppear {
                    let args = CommandLine.arguments
                    if args.count >= 2 && !args[1].hasPrefix("-") {
                        let url = URL(fileURLWithPath: args[1])
                        if FileManager.default.fileExists(atPath: url.path) {
                            state.load(url: url)
                        }
                    }
                }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 1120, height: 740)
    }

    private static func runSmokeTest(url: URL, outputURL: URL?) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            fputs("ERROR: No Metal device\n", stderr)
            exit(1)
        }
        do {
            let loaded = try SpatialPipeline.generate(from: url, device: device) { msg in
                print("[smoke] \(msg)")
            }
            guard let cmd = queue.makeCommandBuffer() else {
                throw NSError(domain: "Smoke", code: 1)
            }
            let image = try loaded.scene.encodeFrame(
                with: cmd,
                width: 960,
                height: 640,
                fit: true,
                offsetX: 0.45,
                offsetY: 0.0,
                offsetZ: 0.0,
                zoom: 1.06
            )
            let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
            var pngData: Data?
            if outputURL != nil {
                let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 960, height: 640, mipmapped: false)
                texDesc.usage = [.renderTarget, .shaderRead]
                texDesc.storageMode = .shared
                if let tex = device.makeTexture(descriptor: texDesc) {
                    let ctx = CIContext(mtlDevice: device)
                    let dest = CIRenderDestination(width: 960, height: 640, pixelFormat: .bgra8Unorm, commandBuffer: cmd, mtlTextureProvider: { tex })
                    dest.colorSpace = srgb
                    try ctx.startTask(toRender: image, to: dest)
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    if let err = cmd.error { throw err }
                    let ciOut = CIImage(mtlTexture: tex, options: [.colorSpace: srgb])!.transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -640))
                    pngData = ctx.pngRepresentation(of: ciOut, format: .RGBA8, colorSpace: srgb)
                }
            } else {
                cmd.commit()
                cmd.waitUntilCompleted()
                if let err = cmd.error { throw err }
            }
            if let out = outputURL, let data = pngData {
                try data.write(to: out)
                print("[smoke] saved \(out.path) (\(data.count) bytes)")
            }
            print(String(
                format: "OK: %@ (%dx%d), %lu splats, focal=%.1fpx, inference=%.2fs, frame=%dx%d",
                loaded.photoName,
                Int(loaded.imageSize.width),
                Int(loaded.imageSize.height),
                loaded.scene.gaussianCount,
                loaded.focalLengthPx,
                loaded.inferenceSeconds,
                Int(image.extent.width),
                Int(image.extent.height)
            ))
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }
}
