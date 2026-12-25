import SwiftUI
import AppKit
import MetalKit
import CoreImage
import Combine
import UniformTypeIdentifiers

// MARK: - View Model

@MainActor
final class SpatialState: ObservableObject {
    @Published var scene: SpatialGaussianScene?
    @Published var status: String = ""
    @Published var toast: String?
    @Published var isLoading = false
    @Published var errorTitle: String = "Unable to Process Photo"
    @Published var errorText: String?
    @Published var photoName: String = ""
    @Published var imageSizeText: String = "—"
    @Published var splatCountText: String = "—"
    @Published var focalLengthText: String = "—"
    @Published var inferenceTimeText: String = "—"
    @Published var modelsReady: Bool? = nil
    @Published var modelsMessage: String = "Checking macOS spatial models…"

    @Published var showInspector = true
    @Published var renderMode: SpatialRenderMode = .splats { didSet { requestPreviewRedraw() } }
    @Published var autoDrift = true { didSet { updatePreviewLoop() } }
    @Published var fitToWindow = true { didSet { requestPreviewRedraw() } }
    @Published var depthStrength: Float = 1.0 { didSet { requestPreviewRedraw() } }
    @Published var driftSpeed: Float = 1.0
    @Published var zoom: Float = 1.06 { didSet { requestPreviewRedraw() } }

    // Point cloud settings
    @Published var pointSize: Float = 2.5 { didSet { requestPreviewRedraw() } }
    @Published var pointDensity: Float = 0.5 { didSet { requestPreviewRedraw() } }
    @Published var pointMinOpacity: Float = 0.15 { didSet { requestPreviewRedraw() } }
    @Published var pointColorMode: SpatialPointColorMode = .trueColor { didSet { requestPreviewRedraw() } }

    // Accelerometer / head-tracking preview toggle
    @Published var motionInPreview: Bool = false {
        didSet {
            syncMotionDemand()
            updatePreviewLoop()
            requestPreviewRedraw()
        }
    }

    let sensor = MotionSensor()
    let wallpaper = WallpaperHost()

    // Normalized interactive camera offset (X, Y, Z)
    var manualOffset = SIMD3<Float>(0, 0, 0)
    var isDragging = false { didSet { updatePreviewLoop() } }
    var isHoldingKeys = false { didSet { updatePreviewLoop() } }
    var pendingSnapshotURL: URL?

    weak var previewView: MTKView?

    let device: MTLDevice? = MTLCreateSystemDefaultDevice()
    lazy var commandQueue: MTLCommandQueue? = device?.makeCommandQueue()
    private let worker = DispatchQueue(label: "spatial.picture.worker", qos: .userInitiated)
    private var cancellables = Set<AnyCancellable>()

    init() {
        wallpaper.onDemandChange = { [weak self] in
            self?.syncMotionDemand()
        }
        wallpaper.onError = { [weak self] message in
            self?.reportError(title: "Wallpaper Render Failed", message: message)
        }
        sensor.$engineState
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in
                guard let self else { return }
                self.updatePreviewLoop()
                if self.motionInPreview && self.sensor.isEnabled {
                    self.requestPreviewRedraw()
                }
            }
            .store(in: &cancellables)
        checkModels()
    }

    func syncMotionDemand() {
        sensor.setDemand(
            preview: motionInPreview && scene != nil,
            wallpaper: wallpaper.isActive && !wallpaper.isPaused,
            wallpaperOccluded: wallpaper.isOccluded
        )
    }

    var shouldRunPreviewLoop: Bool {
        guard scene != nil else { return false }
        if autoDrift || isDragging || isHoldingKeys { return true }
        if motionInPreview && sensor.isEnabled && sensor.engineState == .active { return true }
        return false
    }

    func updatePreviewLoop() {
        guard let view = previewView else { return }
        let run = shouldRunPreviewLoop
        // Run gently at 30 fps for passive auto-drift; full 60 fps during active interaction.
        view.preferredFramesPerSecond = (isDragging || isHoldingKeys || (motionInPreview && sensor.engineState == .active)) ? 60 : 30
        view.isPaused = !run
    }

    func requestPreviewRedraw() {
        guard let view = previewView else { return }
        if view.isPaused {
            view.setNeedsDisplay(view.bounds)
        }
    }

    func checkModels() {
        worker.async {
            do {
                _ = try SpatialPipeline.locateModels()
                DispatchQueue.main.async {
                    self.modelsReady = true
                    self.modelsMessage = "SpatialPhotosRelive ready (read-only)"
                }
            } catch {
                DispatchQueue.main.async {
                    self.modelsReady = false
                    self.modelsMessage = error.localizedDescription
                }
            }
        }
    }

    func resetCamera() {
        manualOffset = .zero
        zoom = 1.06
        requestPreviewRedraw()
    }

    func applyCameraPreset(x: Float, y: Float, z: Float, zoom: Float = 1.06) {
        autoDrift = false
        manualOffset = SIMD3<Float>(x, y, z)
        self.zoom = zoom
        requestPreviewRedraw()
    }

    func resetSettings() {
        depthStrength = 1.0
        driftSpeed = 1.0
        autoDrift = true
        fitToWindow = true
        pointSize = 2.5
        pointDensity = 0.5
        pointMinOpacity = 0.15
        pointColorMode = .trueColor
        requestPreviewRedraw()
    }

    func toggleRenderMode() {
        renderMode = (renderMode == .splats) ? .pointCloud : .splats
    }

    func setAsWallpaper() {
        guard let scene, let device else { return }
        let snap = WallpaperSnapshot(
            photoName: photoName.isEmpty ? "Scene" : photoName,
            renderMode: renderMode,
            pointSize: pointSize,
            pointDensity: pointDensity,
            pointMinOpacity: pointMinOpacity,
            pointColorMode: pointColorMode,
            depthStrength: depthStrength,
            fitToWindow: fitToWindow,
            baseOffset: manualOffset,
            zoom: zoom
        )
        do {
            try wallpaper.activate(sourceScene: scene, device: device, snapshot: snap, sensor: sensor)
            if sensor.isEnabled {
                showToast("Wallpaper set: \(snap.modeLabel)")
            } else {
                showToast("Wallpaper set (static — motion is off)")
            }
        } catch {
            reportError(title: "Wallpaper Failed", message: error.localizedDescription)
        }
    }

    func stopWallpaper() {
        wallpaper.stop()
        showToast("Wallpaper stopped")
    }

    func pickPhoto() {
        let panel = NSOpenPanel()
        panel.title = "Open Photo"
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            load(url: url)
        }
    }

    func saveSnapshot() {
        guard scene != nil, device != nil, commandQueue != nil else { return }
        let baseName = photoName.isEmpty ? "SpatialPicture" : (photoName as NSString).deletingPathExtension
        let suffix = renderMode == .pointCloud ? (pointColorMode == .depth ? "depth-points" : "points") : "splats"
        let panel = NSSavePanel()
        panel.title = "Save Snapshot"
        panel.nameFieldStringValue = "\(baseName)-\(suffix).png"
        panel.allowedContentTypes = [.png]
        guard panel.runModal() == .OK, let outURL = panel.url else { return }
        pendingSnapshotURL = outURL
        requestPreviewRedraw()
    }

    func showToast(_ message: String) {
        toast = message
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.4) {
            if self.toast == message {
                self.toast = nil
            }
        }
    }

    func reportError(title: String, message: String) {
        errorTitle = title
        errorText = message
    }

    func load(url: URL) {
        guard !isLoading, let device else { return }
        isLoading = true
        errorText = nil
        status = "Opening \(url.lastPathComponent)…"
        let accessing = url.startAccessingSecurityScopedResource()
        nonisolated(unsafe) let mtlDevice = device
        worker.async {
            defer { if accessing { url.stopAccessingSecurityScopedResource() } }
            do {
                let loaded = try SpatialPipeline.generate(from: url, device: mtlDevice) { msg in
                    DispatchQueue.main.async { self.status = msg }
                }
                let formattedCount = NumberFormatter.localizedString(from: NSNumber(value: loaded.scene.gaussianCount), number: .decimal)
                let sizeText = "\(Int(loaded.imageSize.width)) × \(Int(loaded.imageSize.height))"
                let focalText = String(format: "%.1f px", loaded.focalLengthPx)
                let timeText = String(format: "%.2f s", loaded.inferenceSeconds)
                DispatchQueue.main.async {
                    self.scene = loaded.scene
                    self.photoName = loaded.photoName
                    self.imageSizeText = sizeText
                    self.splatCountText = formattedCount
                    self.focalLengthText = focalText
                    self.inferenceTimeText = timeText
                    self.modelsReady = true
                    self.modelsMessage = "SpatialPhotosRelive ready (read-only)"
                    self.resetCamera()
                    self.syncMotionDemand()
                    self.updatePreviewLoop()
                    self.requestPreviewRedraw()
                    self.isLoading = false
                    self.status = ""
                }
            } catch {
                DispatchQueue.main.async {
                    self.reportError(title: "Unable to Process Photo", message: error.localizedDescription)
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

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        lastDrag = convert(event.locationInWindow, from: nil)
        state?.isDragging = true
    }

    override func mouseDragged(with event: NSEvent) {
        guard let state, let prev = lastDrag else { return }
        let pt = convert(event.locationInWindow, from: nil)
        let dx = Float(pt.x - prev.x) / max(Float(bounds.width), 1)
        let dy = Float(pt.y - prev.y) / max(Float(bounds.height), 1)
        state.manualOffset.x = clamp(state.manualOffset.x - dx * 2.8, -1.2, 1.2)
        state.manualOffset.y = clamp(state.manualOffset.y + dy * 2.8, -1.2, 1.2)
        lastDrag = pt
        state.requestPreviewRedraw()
    }

    override func mouseUp(with event: NSEvent) {
        lastDrag = nil
        state?.isDragging = false
    }

    override func scrollWheel(with event: NSEvent) {
        guard let state else { return }
        let delta = Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.004 : 0.05)
        let updated = clamp(state.zoom + delta, 0.75, 2.8)
        if abs(updated - state.zoom) > 0.001 {
            state.zoom = updated
        }
    }

    override func magnify(with event: NSEvent) {
        guard let state else { return }
        let updated = clamp(state.zoom * (1.0 + Float(event.magnification)), 0.75, 2.8)
        if abs(updated - state.zoom) > 0.001 {
            state.zoom = updated
        }
    }

    override func keyDown(with event: NSEvent) {
        guard event.modifierFlags.intersection([.command, .control, .option]).isEmpty else {
            super.keyDown(with: event)
            return
        }
        switch event.keyCode {
        case 0, 1, 2, 12, 13, 14, 123, 124, 125, 126:
            heldKeys.insert(event.keyCode)
            state?.isHoldingKeys = true
        default:
            super.keyDown(with: event)
        }
    }

    override func keyUp(with event: NSEvent) {
        heldKeys.remove(event.keyCode)
        if heldKeys.isEmpty {
            state?.isHoldingKeys = false
        }
    }

    func stepKeyboard(dt: Float) {
        guard let state, !heldKeys.isEmpty else { return }
        let speed: Float = 1.1 * dt
        if heldKeys.contains(0) || heldKeys.contains(123) { state.manualOffset.x = clamp(state.manualOffset.x - speed, -1.2, 1.2) }
        if heldKeys.contains(2) || heldKeys.contains(124) { state.manualOffset.x = clamp(state.manualOffset.x + speed, -1.2, 1.2) }
        if heldKeys.contains(13) || heldKeys.contains(126) { state.manualOffset.z = clamp(state.manualOffset.z + speed, -1.2, 1.2) }
        if heldKeys.contains(1) || heldKeys.contains(125) { state.manualOffset.z = clamp(state.manualOffset.z - speed, -1.2, 1.2) }
        if heldKeys.contains(12) { state.manualOffset.y = clamp(state.manualOffset.y - speed, -1.2, 1.2) }
        if heldKeys.contains(14) { state.manualOffset.y = clamp(state.manualOffset.y + speed, -1.2, 1.2) }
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
        view.clearColor = MTLClearColor(red: 0.01, green: 0.01, blue: 0.015, alpha: 1.0)
        view.preferredFramesPerSecond = 30
        view.enableSetNeedsDisplay = true
        view.isPaused = !state.shouldRunPreviewLoop
        view.delegate = context.coordinator
        state.previewView = view
        return view
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
        nsView.state = state
        state.previewView = nsView
        state.updatePreviewLoop()
    }

    final class Coordinator: NSObject, MTKViewDelegate {
        let state: SpatialState
        private let queue: MTLCommandQueue?
        private let ciContext: CIContext?
        private let inFlight = DispatchSemaphore(value: 2)
        private var driftPhase: Float = 0
        private var lastFrameTime = CACurrentMediaTime()
        private let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

        @MainActor
        init(state: SpatialState) {
            self.state = state
            self.queue = state.commandQueue
            if let device = state.device {
                self.ciContext = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
            } else {
                self.ciContext = nil
            }
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            state.requestPreviewRedraw()
        }

        func draw(in view: MTKView) {
            guard let mtkView = view as? InteractiveMTKView else { return }
            let now = CACurrentMediaTime()
            let dt = Float(min(now - lastFrameTime, 0.05))
            lastFrameTime = now
            mtkView.stepKeyboard(dt: dt)
            if state.autoDrift && state.scene != nil {
                driftPhase += dt * state.driftSpeed
            }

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

            let driftX: Float = state.autoDrift ? sin(driftPhase * 0.65) * 0.48 : 0
            let driftY: Float = state.autoDrift ? sin(driftPhase * 0.42 + 1.1) * 0.22 : 0
            let driftZ: Float = state.autoDrift ? cos(driftPhase * 0.50) * 0.12 : 0
            let motion = (state.motionInPreview && state.sensor.isEnabled) ? state.sensor.offset : .zero
            let s = state.depthStrength

            do {
                let image = try scene.encodeFrame(
                    with: cmd,
                    width: UInt(w),
                    height: UInt(h),
                    fit: state.fitToWindow,
                    offsetX: (state.manualOffset.x + driftX + motion.x) * s,
                    offsetY: (state.manualOffset.y + driftY + motion.y) * s,
                    offsetZ: (state.manualOffset.z + driftZ) * s,
                    zoom: state.zoom,
                    mode: state.renderMode,
                    pointSize: state.pointSize,
                    pointDensity: state.pointDensity,
                    pointMinOpacity: state.pointMinOpacity,
                    pointColorMode: state.pointColorMode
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

                if let snapshotURL = state.pendingSnapshotURL, let device = state.device {
                    state.pendingSnapshotURL = nil
                    let texDesc = MTLTextureDescriptor.texture2DDescriptor(
                        pixelFormat: .bgra8Unorm,
                        width: w,
                        height: h,
                        mipmapped: false
                    )
                    texDesc.usage = [.renderTarget, .shaderRead]
                    texDesc.storageMode = .shared
                    if let snapTex = device.makeTexture(descriptor: texDesc) {
                        let snapDest = CIRenderDestination(
                            width: w,
                            height: h,
                            pixelFormat: .bgra8Unorm,
                            commandBuffer: cmd,
                            mtlTextureProvider: { snapTex }
                        )
                        snapDest.colorSpace = srgb
                        try ciContext.startTask(toRender: image, to: snapDest)
                        let srgbSpace = srgb
                        let heightFloat = CGFloat(h)
                        nonisolated(unsafe) let exportTex = snapTex
                        cmd.addCompletedHandler { completed in
                            if let err = completed.error {
                                DispatchQueue.main.async {
                                    self.state.reportError(title: "Snapshot Failed", message: err.localizedDescription)
                                }
                                return
                            }
                            DispatchQueue.global(qos: .userInitiated).async {
                                do {
                                    let pngCtx = CIContext(options: [.cacheIntermediates: false])
                                    guard let ciOut = CIImage(mtlTexture: exportTex, options: [.colorSpace: srgbSpace])?
                                        .transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -heightFloat)),
                                          let png = pngCtx.pngRepresentation(of: ciOut, format: .RGBA8, colorSpace: srgbSpace) else {
                                        throw NSError(domain: "SpatialPicture", code: 22, userInfo: [NSLocalizedDescriptionKey: "Could not encode PNG snapshot."])
                                    }
                                    try png.write(to: snapshotURL, options: .atomic)
                                    DispatchQueue.main.async {
                                        self.state.showToast("Saved \(snapshotURL.lastPathComponent)")
                                    }
                                } catch {
                                    DispatchQueue.main.async {
                                        self.state.reportError(title: "Snapshot Failed", message: error.localizedDescription)
                                    }
                                }
                            }
                        }
                    } else {
                        state.reportError(title: "Snapshot Failed", message: "Could not allocate export texture.")
                    }
                }

                cmd.present(drawable)
                cmd.commit()
            } catch {
                cmd.commit()
            }
        }
    }
}

// MARK: - Smooth Opaque Native Inspector

struct InspectorCard<Content: View>: View {
    let title: String
    var footer: String? = nil
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 4)

            VStack(alignment: .leading, spacing: 10) {
                content
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(Color.white.opacity(0.045))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.white.opacity(0.08))
                            .allowsHitTesting(false)
                    )
                    .allowsHitTesting(false)
            )

            if let footer {
                Text(footer)
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                    .padding(.horizontal, 4)
            }
        }
    }
}

struct InspectorView: View {
    @ObservedObject var state: SpatialState
    @ObservedObject var sensor: MotionSensor
    @ObservedObject var wallpaper: WallpaperHost

    var body: some View {
        // Solid opaque background avoids expensive live backdrop-blur over the 3D Metal canvas,
        // keeping inertial trackpad scrolling silky smooth.
        ScrollView(.vertical, showsIndicators: true) {
            VStack(alignment: .leading, spacing: 14) {
                InspectorCard(title: "VIEW") {
                    Picker("Mode", selection: $state.renderMode) {
                        Text("Splats").tag(SpatialRenderMode.splats)
                        Text("Point Cloud").tag(SpatialRenderMode.pointCloud)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    Picker("Framing", selection: $state.fitToWindow) {
                        Text("Fit").tag(true)
                        Text("Fill").tag(false)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }

                InspectorCard(title: "POINT CLOUD") {
                    Picker("Color", selection: $state.pointColorMode) {
                        Text("True Color").tag(SpatialPointColorMode.trueColor)
                        Text("Depth Map").tag(SpatialPointColorMode.depth)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    sliderRow("Point Size", value: $state.pointSize, range: 1...8, format: "%.1f px")
                    sliderRow("Density", value: $state.pointDensity, range: 0.05...1.0, format: "%.0f%%", scale: 100)
                    sliderRow("Opacity Cutoff", value: $state.pointMinOpacity, range: 0...0.9, format: "%.2f")

                    if state.renderMode == .splats {
                        Button("Switch to Point Cloud") {
                            state.renderMode = .pointCloud
                        }
                        .controlSize(.small)
                        .frame(maxWidth: .infinity, alignment: .trailing)
                    }
                }

                InspectorCard(
                    title: "DESKTOP WALLPAPER",
                    footer: "Captures current mode (Splats, Point Cloud, or Depth Map). Pauses when covered or resting."
                ) {
                    HStack {
                        Text("Status").font(.caption).foregroundStyle(.secondary)
                        Spacer()
                        Text(wallpaper.summary)
                            .font(.caption)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }

                    Button {
                        state.setAsWallpaper()
                    } label: {
                        Label(wallpaper.isActive ? "Update Wallpaper" : "Set as Wallpaper", systemImage: "macwindow.on.rectangle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.scene == nil)

                    if wallpaper.isActive {
                        HStack(spacing: 8) {
                            Button(wallpaper.isPaused ? "Resume" : "Pause") {
                                wallpaper.isPaused.toggle()
                            }
                            Spacer()
                            Button("Stop", role: .destructive) {
                                state.stopWallpaper()
                            }
                        }
                        .controlSize(.small)
                    }
                }

                InspectorCard(
                    title: "ACCELEROMETER & MOTION",
                    footer: "Recommended: 30 Hz, 55–70% smoothing, 250–600 deadzone. The sensor itself uses under 1% CPU."
                ) {
                    HStack {
                        Toggle("Enable Motion", isOn: $sensor.isEnabled)
                            .toggleStyle(.switch)
                            .controlSize(.small)
                            .onChange(of: sensor.isEnabled) { _, _ in
                                state.syncMotionDemand()
                                state.updatePreviewLoop()
                                state.requestPreviewRedraw()
                            }
                        Spacer()
                    }

                    HStack(spacing: 6) {
                        Circle()
                            .fill(sensorStatusColor)
                            .frame(width: 7, height: 7)
                        Text(sensor.engineState.label)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                    }

                    if sensor.isEnabled {
                        Divider()

                        Picker("Source", selection: $sensor.motionSource) {
                            Text("Mac").tag(MotionSource.mac)
                            Text("AirPods").tag(MotionSource.airpods)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()

                        Toggle("Use in Preview", isOn: $state.motionInPreview)
                            .font(.callout)

                        sliderRowD("Sensitivity", value: $sensor.sensitivity, range: 0.1...2.5, format: "%.2f×")
                        sliderRowD("Smoothing", value: $sensor.userSmoothing, range: 0.0...1.0, format: "%.0f%%", scale: 100)
                        sliderRowD("Deadzone", value: $sensor.idleDeadzone, range: 50...16000, format: "%.0f")
                        sliderRowD("Sample Rate", value: $sensor.samplingRate, range: 5...100, format: "%.0f Hz")

                        HStack {
                            Toggle("Invert X", isOn: $sensor.invertX)
                            Spacer()
                            Toggle("Invert Y", isOn: $sensor.invertY)
                        }
                        .font(.caption)

                        HStack(spacing: 8) {
                            Button("Calibrate Angle") { sensor.calibrate() }
                            Spacer()
                            Button("Defaults") { sensor.resetDefaults() }
                        }
                        .controlSize(.small)
                    }
                }

                InspectorCard(
                    title: "CAMERA & MOTION",
                    footer: "Turn off Auto-Drift for 0% GPU while resting."
                ) {
                    Toggle("Auto-Drift", isOn: $state.autoDrift)
                        .font(.callout)
                    sliderRow("Depth Strength", value: $state.depthStrength, range: 0...2.5, format: "%.1f×")
                    sliderRow("Drift Speed", value: $state.driftSpeed, range: 0.2...2.0, format: "%.1f×")
                    sliderRow("Zoom", value: $state.zoom, range: 0.75...2.8, format: "%.2f×")

                    HStack(spacing: 6) {
                        Button("Front") { state.applyCameraPreset(x: 0, y: 0, z: 0) }
                        Button("Left") { state.applyCameraPreset(x: -0.75, y: 0, z: 0) }
                        Button("Right") { state.applyCameraPreset(x: 0.75, y: 0, z: 0) }
                        Button("High") { state.applyCameraPreset(x: 0, y: -0.55, z: 0.15) }
                    }
                    .controlSize(.small)
                    .buttonStyle(.bordered)
                }

                InspectorCard(title: "ACTIONS") {
                    HStack(spacing: 8) {
                        Button("Save Snapshot…") { state.saveSnapshot() }
                            .disabled(state.scene == nil)
                        Spacer()
                        Button("Reset All") {
                            state.resetCamera()
                            state.resetSettings()
                        }
                    }
                    .controlSize(.small)
                }

                InspectorCard(title: "SCENE INFO") {
                    infoRow("Image", state.imageSizeText)
                    infoRow("Splats", state.splatCountText)
                    infoRow("Focal Length", state.focalLengthText)
                    infoRow("Generation", state.inferenceTimeText)
                    HStack(spacing: 6) {
                        Circle()
                            .fill(state.modelsReady == true ? Color.green : (state.modelsReady == false ? Color.orange : Color.secondary))
                            .frame(width: 7, height: 7)
                        Text(state.modelsMessage)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
            }
            .padding(12)
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var sensorStatusColor: Color {
        switch sensor.engineState {
        case .active: return .green
        case .resting: return .blue
        case .occluded: return .orange
        case .unavailable: return .red
        case .off: return .secondary
        }
    }

    private func infoRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Spacer()
            Text(value).font(.caption.monospacedDigit())
        }
    }

    private func sliderRow(_ title: String, value: Binding<Float>, range: ClosedRange<Float>, format: String, scale: Float = 1) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.callout)
                Spacer()
                Text(String(format: format, value.wrappedValue * scale))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
        }
    }

    private func sliderRowD(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, format: String, scale: Double = 1) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title).font(.callout)
                Spacer()
                Text(String(format: format, value.wrappedValue * scale))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
        }
    }
}

// MARK: - Main Workspace View

struct ContentView: View {
    @ObservedObject var state: SpatialState
    @ObservedObject var wallpaper: WallpaperHost
    @State private var isDropTargeted = false

    var body: some View {
        HStack(spacing: 0) {
            ZStack {
                Color(red: 0.01, green: 0.01, blue: 0.015)

                if state.scene != nil {
                    SpatialMetalView(state: state)
                } else if !state.isLoading && state.errorText == nil {
                    emptyState
                }

                if state.isLoading {
                    VStack(spacing: 12) {
                        ProgressView().controlSize(.regular)
                        Text(state.status)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 24)
                    .padding(.vertical, 18)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .strokeBorder(.white.opacity(0.08))
                            .allowsHitTesting(false)
                    )
                }

                if let errorText = state.errorText {
                    VStack(spacing: 12) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.yellow)
                            .font(.title2)
                        Text(state.errorTitle)
                            .font(.headline)
                        Text(errorText)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                            .frame(maxWidth: 420)
                        HStack(spacing: 10) {
                            Button("Dismiss") { state.errorText = nil }
                                .buttonStyle(.bordered)
                            Button("Open Photo…") { state.pickPhoto() }
                                .buttonStyle(.borderedProminent)
                        }
                    }
                    .padding(24)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(.white.opacity(0.08))
                            .allowsHitTesting(false)
                    )
                }

                if let toast = state.toast {
                    VStack {
                        Spacer()
                        Label(toast, systemImage: "checkmark.circle.fill")
                            .font(.callout.weight(.medium))
                            .foregroundStyle(.primary)
                            .padding(.horizontal, 16)
                            .padding(.vertical, 9)
                            .background(.ultraThinMaterial, in: Capsule())
                            .overlay(
                                Capsule()
                                    .strokeBorder(.white.opacity(0.08))
                                    .allowsHitTesting(false)
                            )
                            .padding(.bottom, 18)
                    }
                    .allowsHitTesting(false)
                    .transition(.opacity)
                }

                if isDropTargeted {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(Color.accentColor.opacity(0.9), lineWidth: 3)
                        .background(Color.accentColor.opacity(0.08), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .padding(10)
                        .allowsHitTesting(false)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipped()

            if state.showInspector {
                Divider()
                InspectorView(state: state, sensor: state.sensor, wallpaper: state.wallpaper)
                    .frame(width: 295)
                    .frame(maxHeight: .infinity)
            }
        }
        .navigationTitle(state.photoName.isEmpty ? "SpatialPicture" : state.photoName)
        .navigationSubtitle(state.scene == nil ? "Local 3D viewer" : "\(state.imageSizeText) · \(state.splatCountText) splats")
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Render Mode", selection: $state.renderMode) {
                    Text("Splats").tag(SpatialRenderMode.splats)
                    Text("Point Cloud").tag(SpatialRenderMode.pointCloud)
                }
                .pickerStyle(.segmented)
                .frame(width: 190)
                .help("Switch between Full Splats and Point Cloud (P)")
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    state.pickPhoto()
                } label: {
                    Label("Open", systemImage: "photo.badge.plus")
                }
                .help("Open a photo (Cmd+O)")

                Button {
                    state.setAsWallpaper()
                } label: {
                    Label(wallpaper.isActive ? "Update Wallpaper" : "Set Wallpaper", systemImage: "macwindow.on.rectangle")
                }
                .disabled(state.scene == nil)
                .help("Set current 3D view as live accelerometer wallpaper")

                Button {
                    state.autoDrift.toggle()
                } label: {
                    Label(state.autoDrift ? "Pause Drift" : "Play Drift",
                          systemImage: state.autoDrift ? "pause.circle" : "play.circle")
                }
                .disabled(state.scene == nil)
                .help("Toggle gentle parallax drift (Space)")

                Button {
                    state.resetCamera()
                } label: {
                    Label("Reset View", systemImage: "arrow.counterclockwise")
                }
                .disabled(state.scene == nil)
                .help("Reset camera position (R)")

                Button {
                    state.saveSnapshot()
                } label: {
                    Label("Save Snapshot", systemImage: "square.and.arrow.down")
                }
                .disabled(state.scene == nil)
                .help("Save current view as PNG (Cmd+S)")

                Button {
                    state.showInspector.toggle()
                } label: {
                    Label("Inspector", systemImage: "sidebar.right")
                }
                .help("Show or hide settings inspector (Opt+Cmd+I)")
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

    private var emptyState: some View {
        VStack(spacing: 16) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 52, weight: .thin))
                .foregroundStyle(.secondary)
            VStack(spacing: 6) {
                Text("Open a Photo")
                    .font(.title2.weight(.semibold))
                Text("Drop any image here or press ⌘O to preview it in 3D, export snapshots, or set it as a live motion wallpaper.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 390)
            }
            HStack(spacing: 10) {
                Button("Open Photo…") { state.pickPhoto() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                if !state.showInspector {
                    Button("Show Settings") { state.showInspector = true }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                }
            }
            Text("Supports JPEG, PNG, HEIC, TIFF, and WebP · Runs locally using macOS SpatialPhotosRelive")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
        .padding(40)
    }
}

// MARK: - App Delegate & Entry Point

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var shouldKeepAlive: (() -> Bool)?

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return !(shouldKeepAlive?() ?? false)
    }
}

@main
struct SpatialPictureApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var state = SpatialState()

    init() {
        let args = CommandLine.arguments
        if args.count >= 3 && args[1] == "--smoke-test" {
            let url = URL(fileURLWithPath: args[2])
            let remaining = Array(args.dropFirst(3))
            var outURL: URL?
            var mode: SpatialRenderMode = .splats
            var colorMode: SpatialPointColorMode = .trueColor
            var testClone = false
            for arg in remaining {
                if arg == "--points" {
                    mode = .pointCloud
                } else if arg == "--depth-points" {
                    mode = .pointCloud
                    colorMode = .depth
                } else if arg == "--test-clone" {
                    testClone = true
                } else if !arg.hasPrefix("-") {
                    outURL = URL(fileURLWithPath: arg)
                }
            }
            Self.runSmokeTest(url: url, outputURL: outURL, mode: mode, colorMode: colorMode, testClone: testClone)
            exit(0)
        }
    }

    var body: some Scene {
        WindowGroup {
            ContentView(state: state, wallpaper: state.wallpaper)
                .frame(minWidth: 840, minHeight: 560)
                .preferredColorScheme(.dark)
                .onAppear {
                    appDelegate.shouldKeepAlive = { state.wallpaper.isActive }
                    NSApp.activate(ignoringOtherApps: true)
                    let args = CommandLine.arguments
                    if args.count >= 2 && !args[1].hasPrefix("-") {
                        let url = URL(fileURLWithPath: args[1])
                        if FileManager.default.fileExists(atPath: url.path) {
                            state.load(url: url)
                        }
                    }
                }
        }
        .defaultSize(width: 1240, height: 790)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Photo…") { state.pickPhoto() }
                    .keyboardShortcut("o", modifiers: .command)
                Button("Save Snapshot…") { state.saveSnapshot() }
                    .keyboardShortcut("s", modifiers: .command)
                    .disabled(state.scene == nil)
                Divider()
                Button(state.wallpaper.isActive ? "Update Wallpaper" : "Set as Wallpaper") {
                    state.setAsWallpaper()
                }
                .disabled(state.scene == nil)
                if state.wallpaper.isActive {
                    Button("Stop Wallpaper") { state.stopWallpaper() }
                }
            }
            CommandMenu("View Options") {
                Button(state.renderMode == .splats ? "Switch to Point Cloud" : "Switch to Splats") {
                    state.toggleRenderMode()
                }
                .keyboardShortcut("p", modifiers: [])

                Button(state.autoDrift ? "Pause Drift" : "Play Drift") {
                    state.autoDrift.toggle()
                }
                .keyboardShortcut(" ", modifiers: [])
                .disabled(state.scene == nil)

                Button("Reset Camera") {
                    state.resetCamera()
                }
                .keyboardShortcut("r", modifiers: [])
                .disabled(state.scene == nil)

                Divider()

                Button("Calibrate Resting Angle") {
                    state.sensor.calibrate()
                }
                .disabled(!state.sensor.isEnabled)

                Divider()

                Button(state.showInspector ? "Hide Inspector" : "Show Inspector") {
                    state.showInspector.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])
            }
        }

        MenuBarExtra(
            "SpatialPicture",
            systemImage: "cube.transparent",
            isInserted: Binding(
                get: { state.wallpaper.isActive },
                set: { _ in }
            )
        ) {
            Text(state.wallpaper.summary)
            Divider()
            Button(state.wallpaper.isPaused ? "Resume Wallpaper" : "Pause Wallpaper") {
                state.wallpaper.isPaused.toggle()
            }
            Button(state.sensor.isEnabled ? "Turn Off Motion" : "Turn On Motion") {
                state.sensor.isEnabled.toggle()
            }
            Button("Calibrate Resting Angle") {
                state.sensor.calibrate()
            }
            .disabled(!state.sensor.isEnabled)
            Button("Stop Wallpaper") {
                state.stopWallpaper()
            }
            Divider()
            Button("Show SpatialPicture") {
                NSApp.activate(ignoringOtherApps: true)
                for win in NSApp.windows where !(win.level.rawValue == Int(CGWindowLevelForKey(.desktopWindow))) {
                    win.makeKeyAndOrderFront(nil)
                }
            }
            Button("Quit") {
                NSApp.terminate(nil)
            }
        }
    }

    private static func runSmokeTest(url: URL, outputURL: URL?, mode: SpatialRenderMode, colorMode: SpatialPointColorMode, testClone: Bool) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            fputs("ERROR: No Metal device\n", stderr)
            exit(1)
        }
        do {
            let loaded = try SpatialPipeline.generate(from: url, device: device) { _ in }
            let targetScene: SpatialGaussianScene
            let targetQueue: MTLCommandQueue
            if testClone {
                // First render original on queue A to prove clone truly uses an independent object/queue.
                guard let preCmd = queue.makeCommandBuffer() else {
                    throw NSError(domain: "Smoke", code: 1)
                }
                _ = try loaded.scene.encodeFrame(
                    with: preCmd, width: 320, height: 240, fit: true,
                    offsetX: 0, offsetY: 0, offsetZ: 0, zoom: 1.06,
                    mode: mode, pointSize: 2.5, pointDensity: 0.5, pointMinOpacity: 0.15, pointColorMode: colorMode
                )
                preCmd.commit()
                preCmd.waitUntilCompleted()
                targetScene = try loaded.scene.clone()
                guard let secondQueue = device.makeCommandQueue() else {
                    throw NSError(domain: "Smoke", code: 1)
                }
                targetQueue = secondQueue
                guard targetScene !== loaded.scene else {
                    throw NSError(domain: "Smoke", code: 2, userInfo: [NSLocalizedDescriptionKey: "clone() returned self!"])
                }
            } else {
                targetScene = loaded.scene
                targetQueue = queue
            }
            guard let cmd = targetQueue.makeCommandBuffer() else {
                throw NSError(domain: "Smoke", code: 1)
            }
            let image = try targetScene.encodeFrame(
                with: cmd,
                width: 960,
                height: 640,
                fit: true,
                offsetX: 0.45,
                offsetY: 0.0,
                offsetZ: 0.0,
                zoom: 1.06,
                mode: mode,
                pointSize: 2.5,
                pointDensity: 0.5,
                pointMinOpacity: 0.15,
                pointColorMode: colorMode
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
            }
            print(String(
                format: "OK: %@ (%dx%d), %lu splats, mode=%@, clone=%@, inference=%.2fs, frame=%dx%d",
                loaded.photoName,
                Int(loaded.imageSize.width),
                Int(loaded.imageSize.height),
                targetScene.gaussianCount,
                mode == .pointCloud ? (colorMode == .depth ? "point-cloud-depth" : "point-cloud") : "splats",
                testClone ? "yes" : "no",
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
