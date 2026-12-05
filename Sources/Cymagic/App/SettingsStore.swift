import Foundation
import Combine
import AppKit

/// Everything worth keeping between launches. All fields optional so old
/// settings files keep loading as knobs come and go.
struct SettingsSnapshot: Codable {
    var roiCenterX: Double?
    var roiCenterY: Double?
    var roiRadius: Double?
    var showOverlay: Bool?
    var loopEnabled: Bool?
    var loopFloor: Double?
    var nodeMode: Bool?
    var showMesh: Bool?
    var composeEnabled: Bool?
    var composeChannel: UInt8?
    var composeMode: Int?
    var composeTonic: Int?
    var composeStepMs: Double?
    var composeRespond: Double?
    var loopVoicing: Bool?
    var loopMaxVoices: Int?
    var loopChannel: UInt8?
    var loopOctaves: Double?
    var loopGrace: Int?
    var cameraID: String?

    var motionGain: Float?
    var motionSmoothing: Float?
    var dishDiameterCm: Double?

    var harmonicsEnabled: Bool?
    var channel: UInt8?
    var root: Int?
    var scaleName: String?
    var basePeriodMs: Double?
    var polyrhythm: Bool?
    var maxVoices: Int?
    var voiceThreshold: Float?
    var confidenceGate: Float?
    var quantiseToScale: Bool?
    var octaveSpan: Double?
    var motionToTempo: Double?
    var motionTrigger: Bool?
    var motionTriggerLevel: Float?
    var motionToVelocity: Double?

    var wholeDish: Bool?
    var trueTuning: Bool?
    var bendRangeSemitones: Double?
    var geometryMode: Bool?
    var microtimeDepth: Double?
    var bendDepth: Double?
    var ringsToOctave: Bool?

    var morphEnabled: Bool?
    var morphCrawlSeconds: Double?
    var morphBeadCount: Int?
    var morphSense: Double?
}

enum SettingsStore {
    static var url: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory,
                                           in: .userDomainMask)[0]
            .appendingPathComponent("Cymagic", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("settings.json")
    }

    static func load() -> SettingsSnapshot? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(SettingsSnapshot.self, from: data)
    }

    static func save(_ s: SettingsSnapshot) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? enc.encode(s) {
            try? data.write(to: url, options: .atomic)
        }
    }
}

/// Applies the saved snapshot on launch, then watches every setting and writes
/// the file after changes go quiet. "Send MIDI" is deliberately not persisted —
/// the app should never start already spraying notes at a DAW.
final class SettingsSaver: ObservableObject {
    private var bag = Set<AnyCancellable>()
    private let state: AppState
    private let camera: CameraController
    private let analyzer: Analyzer
    private let mapper: PolyMapper
    private let morph: MorphMapper
    private let loopVoicer: LoopVoicer
    private let composer: HypergraphComposer

    init(state: AppState, camera: CameraController, analyzer: Analyzer,
         mapper: PolyMapper, morph: MorphMapper, loopVoicer: LoopVoicer,
         composer: HypergraphComposer) {
        self.state = state
        self.camera = camera
        self.analyzer = analyzer
        self.mapper = mapper
        self.morph = morph
        self.loopVoicer = loopVoicer
        self.composer = composer

        if let s = SettingsStore.load() { apply(s) }
        observe()
    }

    private func apply(_ s: SettingsSnapshot) {
        if let x = s.roiCenterX, let y = s.roiCenterY {
            state.roiCenter = CGPoint(x: x, y: y)
        }
        if let r = s.roiRadius { state.roiRadius = r }
        if let v = s.showOverlay { state.showOverlay = v }
        if let v = s.loopEnabled { state.loopEnabled = v }
        if let v = s.loopFloor { state.loopFloor = v }
        if let v = s.nodeMode { state.nodeMode = v }
        if let v = s.showMesh { state.showMesh = v }
        if let v = s.composeEnabled { composer.enabled = v }
        if let v = s.composeChannel { composer.channel = v }
        if let v = s.composeMode { composer.modeIndex = v }
        if let v = s.composeTonic { composer.tonic = v }
        if let v = s.composeStepMs { composer.stepMs = v }
        if let v = s.composeRespond { composer.responsiveness = v }
        if let v = s.loopVoicing { loopVoicer.enabled = v }
        if let v = s.loopMaxVoices { loopVoicer.maxVoices = v }
        if let v = s.loopChannel { loopVoicer.channel = v }
        if let v = s.loopOctaves { loopVoicer.radiusOctaves = v }
        if let v = s.loopGrace { loopVoicer.graceFrames = v }
        if let id = s.cameraID, camera.devices.contains(where: { $0.id == id }) {
            camera.selectedDeviceID = id
        }

        if let v = s.motionGain { analyzer.motionGain = v }
        if let v = s.motionSmoothing { analyzer.motionSmoothing = v }
        if let v = s.dishDiameterCm { analyzer.dishDiameterCm = v }

        if let v = s.harmonicsEnabled { mapper.harmonicsEnabled = v }
        if let v = s.channel { mapper.channel = v }
        if let v = s.root { mapper.root = v }
        if let name = s.scaleName, let sc = Scale.all.first(where: { $0.name == name }) {
            mapper.scale = sc
        }
        if let v = s.basePeriodMs { mapper.basePeriodMs = v }
        if let v = s.polyrhythm { mapper.polyrhythm = v }
        if let v = s.maxVoices { mapper.maxVoices = v }
        if let v = s.voiceThreshold { mapper.voiceThreshold = v }
        if let v = s.confidenceGate { mapper.confidenceGate = v }
        if let v = s.quantiseToScale { mapper.quantiseToScale = v }
        if let v = s.octaveSpan { mapper.octaveSpan = v }
        if let v = s.motionToTempo { mapper.motionToTempo = v }
        if let v = s.motionTrigger { mapper.motionTrigger = v }
        if let v = s.motionTriggerLevel { mapper.motionTriggerLevel = v }
        if let v = s.motionToVelocity { mapper.motionToVelocity = v }
        if let v = s.wholeDish { mapper.wholeDish = v }
        if let v = s.trueTuning { mapper.trueTuning = v }
        if let v = s.bendRangeSemitones { mapper.bendRangeSemitones = v }
        if let v = s.geometryMode { mapper.geometryMode = v }
        if let v = s.microtimeDepth { mapper.microtimeDepth = v }
        if let v = s.bendDepth { mapper.bendDepth = v }
        if let v = s.ringsToOctave { mapper.ringsToOctave = v }
        if let v = s.morphEnabled { morph.enabled = v }
        if let v = s.morphCrawlSeconds { morph.crawlSeconds = v }
        if let v = s.morphBeadCount { morph.beadCount = v }
        if let v = s.morphSense { morph.sense = v }
    }

    private func snapshot() -> SettingsSnapshot {
        SettingsSnapshot(
            roiCenterX: state.roiCenter.x,
            roiCenterY: state.roiCenter.y,
            roiRadius: state.roiRadius,
            showOverlay: state.showOverlay,
            loopEnabled: state.loopEnabled,
            loopFloor: state.loopFloor,
            nodeMode: state.nodeMode,
            showMesh: state.showMesh,
            composeEnabled: composer.enabled,
            composeChannel: composer.channel,
            composeMode: composer.modeIndex,
            composeTonic: composer.tonic,
            composeStepMs: composer.stepMs,
            composeRespond: composer.responsiveness,
            loopVoicing: loopVoicer.enabled,
            loopMaxVoices: loopVoicer.maxVoices,
            loopChannel: loopVoicer.channel,
            loopOctaves: loopVoicer.radiusOctaves,
            loopGrace: loopVoicer.graceFrames,
            cameraID: camera.selectedDeviceID,
            motionGain: analyzer.motionGain,
            motionSmoothing: analyzer.motionSmoothing,
            dishDiameterCm: analyzer.dishDiameterCm,
            harmonicsEnabled: mapper.harmonicsEnabled,
            channel: mapper.channel,
            root: mapper.root,
            scaleName: mapper.scale.name,
            basePeriodMs: mapper.basePeriodMs,
            polyrhythm: mapper.polyrhythm,
            maxVoices: mapper.maxVoices,
            voiceThreshold: mapper.voiceThreshold,
            confidenceGate: mapper.confidenceGate,
            quantiseToScale: mapper.quantiseToScale,
            octaveSpan: mapper.octaveSpan,
            motionToTempo: mapper.motionToTempo,
            motionTrigger: mapper.motionTrigger,
            motionTriggerLevel: mapper.motionTriggerLevel,
            motionToVelocity: mapper.motionToVelocity,
            wholeDish: mapper.wholeDish,
            trueTuning: mapper.trueTuning,
            bendRangeSemitones: mapper.bendRangeSemitones,
            geometryMode: mapper.geometryMode,
            microtimeDepth: mapper.microtimeDepth,
            bendDepth: mapper.bendDepth,
            ringsToOctave: mapper.ringsToOctave,
            morphEnabled: morph.enabled,
            morphCrawlSeconds: morph.crawlSeconds,
            morphBeadCount: morph.beadCount,
            morphSense: morph.sense
        )
    }

    /// Only the settings publishers — never the per-frame ones (features,
    /// voices), which fire at 30Hz and would keep a debounce open forever.
    private func observe() {
        func v<T>(_ p: Published<T>.Publisher) -> AnyPublisher<Void, Never> {
            p.map { _ in () }.eraseToAnyPublisher()
        }
        let pubs: [AnyPublisher<Void, Never>] = [
            v(state.$roiCenter), v(state.$roiRadius), v(state.$showOverlay),
            v(state.$loopEnabled), v(state.$loopFloor), v(state.$nodeMode), v(state.$showMesh),
            v(composer.$enabled), v(composer.$channel), v(composer.$modeIndex),
            v(composer.$tonic), v(composer.$stepMs), v(composer.$responsiveness),
            v(loopVoicer.$enabled), v(loopVoicer.$maxVoices), v(loopVoicer.$channel),
            v(loopVoicer.$radiusOctaves), v(loopVoicer.$graceFrames),
            v(camera.$selectedDeviceID),
            v(analyzer.$motionGain), v(analyzer.$motionSmoothing), v(analyzer.$dishDiameterCm),
            v(mapper.$harmonicsEnabled),
            v(mapper.$channel), v(mapper.$root), v(mapper.$scale),
            v(mapper.$basePeriodMs), v(mapper.$polyrhythm), v(mapper.$maxVoices),
            v(mapper.$voiceThreshold), v(mapper.$confidenceGate),
            v(mapper.$quantiseToScale), v(mapper.$octaveSpan),
            v(mapper.$motionToTempo), v(mapper.$motionTrigger),
            v(mapper.$motionTriggerLevel), v(mapper.$motionToVelocity),
            v(mapper.$wholeDish), v(mapper.$trueTuning), v(mapper.$bendRangeSemitones),
            v(mapper.$geometryMode), v(mapper.$microtimeDepth),
            v(mapper.$bendDepth), v(mapper.$ringsToOctave),
            v(morph.$enabled), v(morph.$crawlSeconds), v(morph.$beadCount),
            v(morph.$sense),
        ]
        Publishers.MergeMany(pubs)
            .debounce(for: .seconds(0.75), scheduler: RunLoop.main)
            .sink { [weak self] in
                guard let self else { return }
                SettingsStore.save(self.snapshot())
            }
            .store(in: &bag)

        // Catch a quit that lands inside the debounce window.
        NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)
            .sink { [weak self] _ in
                guard let self else { return }
                SettingsStore.save(self.snapshot())
            }
            .store(in: &bag)
    }
}
