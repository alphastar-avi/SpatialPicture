import Foundation
import IOKit
import IOKit.hid
import CoreMotion
import Combine
import simd

enum MotionSource: String, CaseIterable, Identifiable {
    case mac = "Mac"
    case airpods = "AirPods"
    var id: String { rawValue }
}

enum MotionEngineState: Equatable {
    case off
    case unavailable
    case resting
    case active
    case occluded

    var label: String {
        switch self {
        case .off: return "Idle"
        case .unavailable: return "Sensor unavailable"
        case .resting: return "Resting (0% CPU)"
        case .active: return "Tracking"
        case .occluded: return "Covered (Paused)"
        }
    }
}

/// Zero-overhead Apple Silicon SPU accelerometer and AirPods head-tracking manager,
/// adapted from parallexWall's SensorManager with continuous deadband filtering.
final class MotionSensor: NSObject, ObservableObject, CMHeadphoneMotionManagerDelegate {
    /// Emits normalized parallax offsets (x, y) only while actively moving or settling.
    let offsetPublisher = PassthroughSubject<SIMD2<Float>, Never>()
    private(set) var offset = SIMD2<Float>(0, 0)

    /// Master accelerometer / head-tracking enable toggle (persisted).
    @Published var isEnabled: Bool = {
        if UserDefaults.standard.object(forKey: "motionMasterEnabled") == nil { return true }
        return UserDefaults.standard.bool(forKey: "motionMasterEnabled")
    }() {
        didSet {
            UserDefaults.standard.set(isEnabled, forKey: "motionMasterEnabled")
            updateActiveState()
        }
    }

    @Published var engineState: MotionEngineState = .off
    @Published var isMacSensorAvailable = false
    @Published var isAirPodsAvailable = false
    @Published var isAirPodsConnected = false

    @Published var motionSource: MotionSource = .mac {
        didSet {
            guard motionSource != oldValue else { return }
            UserDefaults.standard.set(motionSource.rawValue, forKey: "motionSource")
            hasBaseline = false
            updateActiveState()
        }
    }

    /// Sensitivity multiplier (0.1x – 2.5x).
    @Published var sensitivity: Double = MotionSensor.loadDouble("motionSensitivity", fallback: 1.0, min: 0.1, max: 2.5) {
        didSet { UserDefaults.standard.set(sensitivity, forKey: "motionSensitivity") }
    }

    /// User-facing smoothing (0.0 = Direct, 1.0 = Ultra Smooth).
    @Published var userSmoothing: Double = MotionSensor.loadDouble("motionSmoothing", fallback: 0.55, min: 0.0, max: 1.0) {
        didSet { UserDefaults.standard.set(userSmoothing, forKey: "motionSmoothing") }
    }

    /// Continuous deadband threshold in raw sensor units (50 – 16000).
    @Published var idleDeadzone: Double = MotionSensor.loadDouble("motionDeadzone", fallback: 250.0, min: 50.0, max: 16000.0) {
        didSet { UserDefaults.standard.set(idleDeadzone, forKey: "motionDeadzone") }
    }

    /// Sampling frequency in Hz (5 – 100).
    @Published var samplingRate: Double = MotionSensor.loadDouble("motionSamplingRate", fallback: 30.0, min: 5.0, max: 100.0) {
        didSet {
            UserDefaults.standard.set(samplingRate, forKey: "motionSamplingRate")
            restartTimerIfNeeded()
        }
    }

    @Published var invertX: Bool = UserDefaults.standard.bool(forKey: "motionInvertX") {
        didSet { UserDefaults.standard.set(invertX, forKey: "motionInvertX") }
    }

    @Published var invertY: Bool = UserDefaults.standard.bool(forKey: "motionInvertY") {
        didSet { UserDefaults.standard.set(invertY, forKey: "motionInvertY") }
    }

    private var previewEnabled = false
    private var wallpaperEnabled = false
    private var wallpaperOccluded = false

    private var baselineX: Double = 0
    private var baselineY: Double = 0
    private var hasBaseline = false
    private var latestRawX: Double = 0
    private var latestRawY: Double = 0
    private var filteredX: Double = 0
    private var filteredY: Double = 0

    private var sampleTimer: Timer?
    private var hidDevice: IOHIDDevice?
    private var hidScheduled = false
    private let reportBuffer = UnsafeMutablePointer<UInt8>.allocate(capacity: 64)
    private let headphoneManager = CMHeadphoneMotionManager()

    private static let rawUnitsPerFullTilt: Double = 12000.0

    private var smoothingAlpha: Double {
        let clamped = max(0.0, min(1.0, userSmoothing))
        return 0.25 - (clamped * 0.24)
    }

    private var wantsTracking: Bool {
        isEnabled && (previewEnabled || (wallpaperEnabled && !wallpaperOccluded))
    }

    override init() {
        super.init()
        if let saved = UserDefaults.standard.string(forKey: "motionSource"),
           let parsed = MotionSource(rawValue: saved) {
            motionSource = parsed
        }
        headphoneManager.delegate = self
        isAirPodsAvailable = headphoneManager.isDeviceMotionAvailable
        prepareHIDDevice()
    }

    deinit {
        sampleTimer?.invalidate()
        stopHID()
        headphoneManager.stopDeviceMotionUpdates()
        reportBuffer.deallocate()
    }

    func setDemand(preview: Bool, wallpaper: Bool, wallpaperOccluded: Bool) {
        self.previewEnabled = preview
        self.wallpaperEnabled = wallpaper
        self.wallpaperOccluded = wallpaperOccluded
        updateActiveState()
    }

    func calibrate() {
        baselineX = latestRawX
        baselineY = latestRawY
        filteredX = latestRawX
        filteredY = latestRawY
        hasBaseline = (latestRawX != 0 || latestRawY != 0)
        offset = .zero
        offsetPublisher.send(.zero)
        if wantsTracking {
            engineState = .resting
        }
    }

    func resetDefaults() {
        sensitivity = 1.0
        userSmoothing = 0.55
        idleDeadzone = 250.0
        samplingRate = 30.0
        invertX = false
        invertY = false
    }

    // MARK: - Lifecycle

    private func updateActiveState() {
        guard wantsTracking else {
            sampleTimer?.invalidate()
            sampleTimer = nil
            stopAirPods()
            stopHID()
            if !isEnabled {
                engineState = .off
            } else if wallpaperEnabled && wallpaperOccluded && !previewEnabled {
                engineState = .occluded
            } else {
                engineState = .off
            }
            if offset != .zero {
                offset = .zero
                offsetPublisher.send(.zero)
            }
            return
        }

        if motionSource == .airpods {
            stopHID()
            if headphoneManager.isDeviceMotionAvailable {
                startAirPods()
                engineState = .resting
            } else {
                engineState = .unavailable
            }
        } else {
            stopAirPods()
            if startHID() {
                engineState = .resting
            } else {
                engineState = .unavailable
            }
        }
        restartTimerIfNeeded()
    }

    private func restartTimerIfNeeded() {
        sampleTimer?.invalidate()
        sampleTimer = nil
        guard wantsTracking, engineState != .unavailable else { return }
        let interval = 1.0 / max(5.0, min(100.0, samplingRate))
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in
            self?.tick()
        }
        RunLoop.main.add(timer, forMode: .common)
        sampleTimer = timer
    }

    private func tick() {
        guard wantsTracking else { return }
        if !hasBaseline {
            if latestRawX != 0 || latestRawY != 0 {
                baselineX = latestRawX
                baselineY = latestRawY
                filteredX = latestRawX
                filteredY = latestRawY
                hasBaseline = true
                engineState = .resting
            }
            return
        }

        let dx = latestRawX - baselineX
        let dy = latestRawY - baselineY
        let dist = hypot(dx, dy)
        let alpha = smoothingAlpha

        if dist <= idleDeadzone {
            if engineState == .resting {
                return
            }
            let diffX = baselineX - filteredX
            let diffY = baselineY - filteredY
            if abs(diffX) < 2.0 && abs(diffY) < 2.0 {
                filteredX = baselineX
                filteredY = baselineY
                emit(0, 0)
                engineState = .resting
                return
            }
            filteredX += diffX * alpha
            filteredY += diffY * alpha
            emitNormalized()
            return
        }

        if engineState != .active {
            engineState = .active
        }

        // Continuous deadband: ramp smoothly from 0 outside the deadzone.
        let excess = dist - idleDeadzone
        let targetX = baselineX + (dx / dist) * excess
        let targetY = baselineY + (dy / dist) * excess
        filteredX += (targetX - filteredX) * alpha
        filteredY += (targetY - filteredY) * alpha
        emitNormalized()
    }

    private func emitNormalized() {
        let sx = invertX ? 1.0 : -1.0
        let sy = invertY ? -1.0 : 1.0
        let scale = sensitivity / Self.rawUnitsPerFullTilt
        let nx = Float(max(-1.2, min(1.2, (filteredX - baselineX) * scale * sx)))
        let ny = Float(max(-1.2, min(1.2, (filteredY - baselineY) * scale * sy)))
        emit(nx, ny)
    }

    private func emit(_ x: Float, _ y: Float) {
        let next = SIMD2<Float>(x, y)
        offset = next
        offsetPublisher.send(next)
    }

    // MARK: - Apple Silicon SPU Accelerometer (IOKit)

    private func prepareHIDDevice() {
        wakeSPUDrivers()
        hidDevice = findAccelerometerDevice()
        isMacSensorAvailable = (hidDevice != nil)
    }

    private func startHID() -> Bool {
        if hidDevice == nil {
            prepareHIDDevice()
        }
        guard let device = hidDevice else { return false }
        if hidScheduled { return true }
        wakeSPUDrivers()
        let kr = IOHIDDeviceOpen(device, IOOptionBits(kIOHIDOptionsTypeNone))
        guard kr == kIOReturnSuccess else { return false }
        let callback: IOHIDReportCallback = { context, _, _, _, _, report, length in
            guard let context else { return }
            let mgr = Unmanaged<MotionSensor>.fromOpaque(context).takeUnretainedValue()
            mgr.handleReport(report: report, length: length)
        }
        let ctx = Unmanaged.passUnretained(self).toOpaque()
        IOHIDDeviceRegisterInputReportCallback(device, reportBuffer, 64, callback, ctx)
        IOHIDDeviceScheduleWithRunLoop(device, CFRunLoopGetMain(), CFRunLoopMode.commonModes.rawValue)
        hidScheduled = true
        return true
    }

    private func stopHID() {
        guard let device = hidDevice, hidScheduled else { return }
        IOHIDDeviceUnscheduleFromRunLoop(device, CFRunLoopGetMain(), CFRunLoopMode.commonModes.rawValue)
        IOHIDDeviceClose(device, IOOptionBits(kIOHIDOptionsTypeNone))
        hidScheduled = false
    }

    private func wakeSPUDrivers() {
        let matching = IOServiceMatching("AppleSPUHIDDriver")
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == kIOReturnSuccess else { return }
        defer { IOObjectRelease(iterator) }
        var service = IOIteratorNext(iterator)
        while service != 0 {
            let props: [(String, Int32)] = [
                ("SensorPropertyReportingState", 1),
                ("SensorPropertyPowerState", 1),
                ("ReportInterval", 10000)
            ]
            for (key, val) in props {
                var mutableVal = val
                if let cfNum = CFNumberCreate(kCFAllocatorDefault, .sInt32Type, &mutableVal) {
                    IORegistryEntrySetCFProperty(service, key as CFString, cfNum)
                }
            }
            IOObjectRelease(service)
            service = IOIteratorNext(iterator)
        }
    }

    private func findAccelerometerDevice() -> IOHIDDevice? {
        let matching = IOServiceMatching("AppleSPUHIDDevice")
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == kIOReturnSuccess else { return nil }
        defer { IOObjectRelease(iterator) }
        var service = IOIteratorNext(iterator)
        while service != 0 {
            let page = intProp(service, "PrimaryUsagePage")
            let usage = intProp(service, "PrimaryUsage")
            if page == 0xFF00 && usage == 3 {
                let dev = IOHIDDeviceCreate(kCFAllocatorDefault, service)
                IOObjectRelease(service)
                return dev
            }
            IOObjectRelease(service)
            service = IOIteratorNext(iterator)
        }
        return nil
    }

    private func intProp(_ service: io_service_t, _ key: String) -> Int32 {
        guard let prop = IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0) else { return 0 }
        let obj = prop.takeRetainedValue()
        guard CFGetTypeID(obj) == CFNumberGetTypeID() else { return 0 }
        var value: Int32 = 0
        CFNumberGetValue((obj as! CFNumber), .sInt32Type, &value)
        return value
    }

    private func handleReport(report: UnsafeMutablePointer<UInt8>, length: Int) {
        guard motionSource == .mac, length >= 18 else { return }
        var x: Int32 = 0
        var y: Int32 = 0
        memcpy(&x, report.advanced(by: 6), 4)
        memcpy(&y, report.advanced(by: 10), 4)
        latestRawX = Double(x)
        latestRawY = Double(y)
    }

    // MARK: - AirPods Spatial Head Tracking

    private func startAirPods() {
        guard headphoneManager.isDeviceMotionAvailable else {
            isAirPodsConnected = false
            return
        }
        headphoneManager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let self else { return }
            guard let motion else {
                self.isAirPodsConnected = false
                return
            }
            self.isAirPodsConnected = true
            guard self.motionSource == .airpods else { return }
            let scale = 30000.0
            self.latestRawX = motion.attitude.roll * scale
            self.latestRawY = motion.attitude.pitch * scale
        }
    }

    private func stopAirPods() {
        headphoneManager.stopDeviceMotionUpdates()
        isAirPodsConnected = false
    }

    func headphoneMotionManagerDidConnect(_ manager: CMHeadphoneMotionManager) {
        DispatchQueue.main.async { self.isAirPodsConnected = true }
    }

    func headphoneMotionManagerDidDisconnect(_ manager: CMHeadphoneMotionManager) {
        DispatchQueue.main.async { self.isAirPodsConnected = false }
    }

    private static func loadDouble(_ key: String, fallback: Double, min lo: Double, max hi: Double) -> Double {
        guard UserDefaults.standard.object(forKey: key) != nil else { return fallback }
        let v = UserDefaults.standard.double(forKey: key)
        return v.isFinite ? Swift.min(Swift.max(v, lo), hi) : fallback
    }
}
