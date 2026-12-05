import SwiftUI

@main
struct CymagicApp: App {
    @StateObject private var state: AppState
    @StateObject private var camera: CameraController
    @StateObject private var analyzer: Analyzer
    @StateObject private var midi = MIDIOut()
    @StateObject private var mapper: PolyMapper
    @StateObject private var morph: MorphMapper
    @StateObject private var loopVoicer: LoopVoicer
    @StateObject private var composer: HypergraphComposer
    @StateObject private var saver: SettingsSaver

    init() {
        let state = AppState()
        let cam = CameraController(metal: GPU.shared.device)
        let analyzer = Analyzer(frames: cam.frames)
        let mapper = PolyMapper()
        let morph = MorphMapper()
        let loopVoicer = LoopVoicer()
        let composer = HypergraphComposer()
        // Restores saved settings before the first frame, then persists changes.
        let saver = SettingsSaver(state: state, camera: cam, analyzer: analyzer,
                                  mapper: mapper, morph: morph, loopVoicer: loopVoicer,
                                  composer: composer)

        _state = StateObject(wrappedValue: state)
        _camera = StateObject(wrappedValue: cam)
        _analyzer = StateObject(wrappedValue: analyzer)
        _mapper = StateObject(wrappedValue: mapper)
        _morph = StateObject(wrappedValue: morph)
        _loopVoicer = StateObject(wrappedValue: loopVoicer)
        _composer = StateObject(wrappedValue: composer)
        _saver = StateObject(wrappedValue: saver)
    }

    var body: some Scene {
        WindowGroup("Cymagic") {
            ContentView(camera: camera, analyzer: analyzer, midi: midi,
                        mapper: mapper, morph: morph, loopVoicer: loopVoicer,
                        composer: composer)
                .environmentObject(state)
        }
        .windowStyle(.titleBar)
    }
}
