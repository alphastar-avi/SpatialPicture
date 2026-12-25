import Foundation
import CoreImage
import CoreVideo
import Metal
import AlchemistBase

struct LoadedScene {
    let scene: SpatialGaussianScene
    let photoName: String
    let imageSize: CGSize
    let inferenceSeconds: Double
    let focalLengthPx: Float
}

private final class NoCancel: Cancellable {
    var isCancelled: Bool { false }
    func cancel() {}
    func checkCancellation() throws {}
}

enum SpatialPipeline {
    private static let assetRoot = "/System/Library/AssetsV2/com_apple_MobileAsset_UAF_Photos_SpatialPhotosRelive/purpose_auto"

    /// Locates Apple's installed SpatialPhotosRelive CoreML models in place (read-only).
    static func locateModels() throws -> (joint: URL, fov: URL) {
        let fm = FileManager.default
        guard let assets = try? fm.contentsOfDirectory(atPath: assetRoot) else {
            throw err("SpatialPhotosRelive asset folder not found at \(assetRoot). Open Photos once so macOS downloads spatial assets.")
        }
        var joints: [URL] = []
        var fovs: [URL] = []
        for entry in assets.sorted() where entry.hasSuffix(".asset") {
            let assetData = assetRoot + "/" + entry + "/.AssetData"
            guard let items = try? fm.contentsOfDirectory(atPath: assetData) else { continue }
            for item in items where item.hasSuffix(".mlmodelc") {
                let url = URL(fileURLWithPath: assetData + "/" + item)
                if item.contains("joint_predictor") { joints.append(url) }
                else if item.contains("fov") { fovs.append(url) }
            }
        }
        guard let joint = joints.last, let fov = fovs.last else {
            throw err("Could not find both joint_predictor and fov models inside SpatialPhotosRelive.")
        }
        return (joint, fov)
    }

    /// Loads any photo into an orientation-corrected, SDR tone-mapped sRGB CVPixelBuffer.
    static func loadSRGBPixelBuffer(from url: URL) throws -> CVPixelBuffer {
        guard let mapped = CIImage(contentsOf: url, options: [.applyOrientationProperty: true, .expandToHDR: false, .toneMapHDRtoSDR: true]),
              let srgb = CGColorSpace(name: CGColorSpace.sRGB),
              let working = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else {
            throw err("Could not decode image: \(url.lastPathComponent)")
        }
        let extent = mapped.extent.integral
        let width = Int(extent.width), height = Int(extent.height)
        guard width > 0, height > 0 else {
            throw err("Image has invalid dimensions.")
        }
        var pixelBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:],
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pixelBuffer) == kCVReturnSuccess,
              let buffer = pixelBuffer else {
            throw err("Could not allocate pixel buffer.")
        }
        let shifted = mapped.transformed(by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        let ctx = CIContext(options: [.workingColorSpace: working, .workingFormat: CIFormat.RGBAh])
        ctx.render(shifted, to: buffer, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: srgb)
        CVBufferSetAttachment(buffer, kCVImageBufferCGColorSpaceKey, srgb, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB, .shouldPropagate)
        return buffer
    }

    private static var cachedPipeline: ALCBasePipeline?

    /// Runs Apple's SpatialPhotosRelive models in-memory and builds the live GPU Gaussian scene.
    static func generate(from url: URL, device: id_MTLDevice, progress: @escaping (String) -> Void) throws -> LoadedScene {
        let pipeline: ALCBasePipeline
        if let existing = cachedPipeline {
            pipeline = existing
        } else {
            progress("Locating macOS SpatialPhotosRelive models…")
            let models = try locateModels()
            progress("Loading joint & FOV models (first time only)…")
            let p = ALCBasePipeline()
            try p.createAndLoadJointPredictor(models.joint)
            try p.createAndLoadFoVPredictor(models.fov)
            cachedPipeline = p
            pipeline = p
        }

        progress("Decoding \(url.lastPathComponent)…")
        let inputBuffer = try loadSRGBPixelBuffer(from: url)
        let size = CGSize(width: CVPixelBufferGetWidth(inputBuffer), height: CVPixelBufferGetHeight(inputBuffer))

        progress("Generating 3D Gaussian scene…")
        let start = Date()
        let (buffers, aux) = try pipeline.generateSplats(inputBuffer, focalLengthPx: nil, canceller: NoCancel()) { pct in
            let percent = Int((pct * 100.0).rounded())
            progress("Generating 3D scene… \(percent)%")
        }
        let elapsed = Date().timeIntervalSince(start)

        progress("Preparing Metal renderer…")
        let scene = try SpatialGaussianScene(
            device: device,
            sourceSize: size,
            positions: buffers.positions,
            rotations: buffers.rotations,
            scales: buffers.scales,
            colors: buffers.colors,
            alphas: buffers.alphas
        )
        return LoadedScene(
            scene: scene,
            photoName: url.lastPathComponent,
            imageSize: size,
            inferenceSeconds: elapsed,
            focalLengthPx: aux.outputFocalLengthPx
        )
    }

    private static func err(_ message: String) -> NSError {
        NSError(domain: "SpatialPicture.Pipeline", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }
}

typealias id_MTLDevice = MTLDevice
