import SwiftUI

struct ContentView: View {
    @EnvironmentObject var state: AppState
    @ObservedObject var camera: CameraController
    @ObservedObject var analyzer: Analyzer
    @ObservedObject var midi: MIDIOut
    @ObservedObject var mapper: PolyMapper
    @ObservedObject var morph: MorphMapper
    @ObservedObject var loopVoicer: LoopVoicer
    @ObservedObject var composer: HypergraphComposer

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            Divider()
            HSplitView {
                preview
                scopes
            }
            Divider()
            midiPanel
        }
        .frame(minWidth: 1120, minHeight: 760)
        .onAppear {
            camera.start()
            analyzer.configure(angularBins: state.angularBins, radialBins: state.radialBins)
            analyzer.center = state.roiCenter
            analyzer.radius = state.roiRadius
            analyzer.start()
        }
        .onChange(of: state.roiCenter) { _, new in analyzer.center = new }
        .onChange(of: state.roiRadius) { _, new in analyzer.radius = new }
        .onReceive(analyzer.$features) { f in
            analyzer.morphEnabled = morph.enabled
            analyzer.morphSense = Float(morph.sense)
            // Loop tracking runs if it's shown OR feeding the voicer.
            analyzer.loopEnabled = state.loopEnabled || loopVoicer.enabled
            analyzer.loopFloor = Float(state.loopFloor)
            analyzer.nodeMode = state.nodeMode
            analyzer.meshEnabled = composer.enabled || state.showMesh
            mapper.update(spectrum: analyzer.spectrum, features: f, midi: midi,
                          geometry: .init(placements: analyzer.placements,
                                          rotations: analyzer.rotations,
                                          modeEnergies: analyzer.modeEnergies),
                          zones: analyzer.zoneSpectra)
            if mapper.enabled {
                morph.update(contour: analyzer.contour, root: mapper.root,
                             scale: mapper.scale, channel: mapper.channel, midi: midi)
                loopVoicer.update(loops: analyzer.loops, root: mapper.root,
                                  scale: mapper.scale, midi: midi)
                composer.update(mesh: analyzer.mesh, energy: f.agitation, midi: midi)
            } else {
                morph.allOff(midi, channel: mapper.channel)
                loopVoicer.allOff(midi)
                composer.allOff(midi)
            }
        }
    }

    private var toolbar: some View {
        HStack(spacing: 12) {
            Picker("Camera", selection: $camera.selectedDeviceID) {
                ForEach(camera.devices) { d in Text(d.name).tag(Optional(d.id)) }
            }
            .frame(width: 240)

            Button { camera.refreshDevices() } label: { Image(systemName: "arrow.clockwise") }
                .help("Rescan for cameras")

            Divider().frame(height: 16)
            Text(camera.status)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .frame(width: 260, alignment: .leading)
            Text(camera.resolution)
                .foregroundStyle(.tertiary)
                .monospacedDigit()
                .lineLimit(1)
                .frame(width: 150, alignment: .leading)

            Spacer()

            Circle().fill(midi.isLive ? Color.green : Color.red).frame(width: 7, height: 7)
            Text(midi.status)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .frame(width: 190, alignment: .trailing)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private var preview: some View {
        VStack(spacing: 6) {
            Text("CAMERA").font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
            ZStack {
                PreviewMetalView(frames: camera.frames)
                if state.showOverlay {
                    ROIOverlay(center: $state.roiCenter, radius: $state.roiRadius)
                }
            }
            .aspectRatio(camera.aspect, contentMode: .fit)
            .background(Color.black)

            HStack(spacing: 8) {
                Toggle("ring", isOn: $state.showOverlay)
                    .toggleStyle(.checkbox)
                    .font(.caption2)
                Text(state.showOverlay
                     ? "Drag the ring onto the dish. Drag the dot to size it."
                     : "Analysis still uses the saved ring position.")
                    .font(.caption2).foregroundStyle(.tertiary)
                Spacer()
            }

            Text("PROCESSING — where notes come from · what they played")
                .font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: 8) {
                DishNotesPanel(analyzer: analyzer, mapper: mapper, morph: morph,
                               frames: camera.frames)
                MusicTraceView(mapper: mapper, loopVoicer: loopVoicer)
                    .frame(maxHeight: .infinity)
            }
            .frame(minHeight: 100, maxHeight: .infinity)
        }
        .padding(10)
        .frame(minWidth: 380, maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private var scopes: some View {
        VStack(spacing: 10) {
            VStack(spacing: 4) {
                Text("POLAR — x: angle 0…2π (count stripes = n)   y: centre (top) → rim (bottom)")
                    .font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
                PolarMetalView(analyzer: analyzer)
                    .aspectRatio(CGFloat(state.angularBins) / CGFloat(state.radialBins),
                                 contentMode: .fit)
                    .background(Color.black)
            }

            VStack(spacing: 4) {
                Text("ANGULAR SPECTRUM — symmetry order n")
                    .font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
                HarmonicScope(spectrum: analyzer.spectrum,
                              dominant: analyzer.features.n,
                              confidence: analyzer.features.confidence)
                    .frame(height: 90)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("VOICES — one per harmonic, own clock")
                    .font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                VoiceScope(voices: mapper.voices)
            }

            if state.loopEnabled {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("β₁ BARCODE — enclosed loops (cells)")
                            .font(.caption2).foregroundStyle(.tertiary).kerning(1.2)
                        Spacer()
                        Text("β₁ = \(analyzer.b1)")
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.cyan)
                    }
                    BarcodeView(bars: analyzer.loopBars, floor: Float(state.loopFloor))
                        .frame(height: 52)
                }
            }

            readouts
            Spacer(minLength: 0)
        }
        .padding(10)
        .frame(minWidth: 460)
    }

    private var readouts: some View {
        let f = analyzer.features
        return HStack(spacing: 16) {
            metric("n", String(format: "%.2f", f.n), .green)
            metric("Δn", String(format: "%+.2f", f.deltaN), .cyan)
            metric("rest", String(format: "%.2f", f.baselineN), .secondary)
            metric("conf", String(format: "%.2f", f.confidence),
                   f.confidence >= mapper.confidenceGate ? .green : .orange)
            metric("agit", String(format: "%.2f", f.agitation), .secondary)
            metric("sent", "\(midi.sentCount)", .secondary)
            Spacer()
        }
    }

    private func metric(_ label: String, _ value: String, _ tint: Color,
                        width: CGFloat = 62) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label).font(.system(size: 9)).foregroundStyle(.tertiary)
            Text(value)
                .font(.system(.body, design: .monospaced))
                .monospacedDigit()
                .lineLimit(1)
                .foregroundStyle(tint)
        }
        .frame(width: width, alignment: .leading)
    }

    private var midiPanel: some View {
        VStack(spacing: 8) {
            HStack(spacing: 16) {
                Toggle("Send MIDI", isOn: $mapper.enabled)
                    .toggleStyle(.switch)
                    .onChange(of: mapper.enabled) { _, on in if !on { mapper.panic(midi: midi) } }

                Toggle("Harmonics", isOn: $mapper.harmonicsEnabled)
                    .toggleStyle(.switch)
                    .help("The original v1 symmetry-order voices. Turn off to hear only the other layers (MORPH, β₁) — the original sensors go silent but the app keeps running.")

                Picker("Ch", selection: $mapper.channel) {
                    ForEach(0..<16, id: \.self) { c in Text("\(c + 1)").tag(UInt8(c)) }
                }
                .frame(width: 66)

                slider("root \(Scale.name(forMIDI: mapper.root))",
                       Binding(get: { Double(mapper.root) }, set: { mapper.root = Int($0) }),
                       24...72, 96, digits: 0, typed: false)

                slider("clock ms", $mapper.basePeriodMs, 150...3000, 112, digits: 0)

                slider("voices",
                       Binding(get: { Double(mapper.maxVoices) }, set: { mapper.maxVoices = Int($0) }),
                       1...12, 94, digits: 0)

                slider("thresh",
                       Binding(get: { Double(mapper.voiceThreshold) },
                               set: { mapper.voiceThreshold = Float($0) }),
                       0...1, 96)

                slider("conf gate",
                       Binding(get: { Double(mapper.confidenceGate) },
                               set: { mapper.confidenceGate = Float($0) }),
                       0...1, 108)

                slider("oct span", $mapper.octaveSpan, 0.25...2.0, 104)

                Spacer()
                Button("Panic") { mapper.panic(midi: midi) }
            }

            HStack(spacing: 16) {
                Toggle("Whole dish", isOn: $mapper.wholeDish).toggleStyle(.switch)
                    .help("Run the engine per region — inner, middle, rim — each on its own spectrum and local vibration. Same mapping everywhere; the regions differ only by what their water contains.")
                    .onChange(of: mapper.wholeDish) { _, _ in mapper.panic(midi: midi) }

                Toggle("Polyrhythm", isOn: $mapper.polyrhythm).toggleStyle(.checkbox)
                    .help("Each voice clocks at a rate ∝ its order. Off = all voices on one clock.")

                Toggle("Quantise to scale", isOn: $mapper.quantiseToScale).toggleStyle(.checkbox)
                    .help("Off keeps the water's own ratios — that's where the just triads live.")

                Toggle("Just tuning", isOn: $mapper.trueTuning).toggleStyle(.switch)
                    .help("Sound the water's EXACT just-intonation ratios via MPE per-voice pitch bend (put the synth in MPE mode). 4:5:6 becomes a beatless just major triad. Disabled while Quantise is on.")
                    .disabled(mapper.quantiseToScale)
                    .onChange(of: mapper.trueTuning) { _, _ in mapper.panic(midi: midi) }

                Picker("Scale", selection: $mapper.scale) {
                    ForEach(Scale.all) { s in Text(s.name).tag(s) }
                }
                .frame(width: 160)
                .disabled(!mapper.quantiseToScale)

                Divider().frame(height: 22)

                Toggle("V2 geometry", isOn: $mapper.geometryMode).toggleStyle(.switch)
                    .help("Rotation → pitch bend, arm orientation → groove, rings → octave, zone vibration → CC20/21/22. Off = exact v1.")

                slider("microtime", $mapper.microtimeDepth, 0...1, 94)
                    .disabled(!mapper.geometryMode)

                slider("bend", $mapper.bendDepth, 0...1, 88)
                    .disabled(!mapper.geometryMode)

                Toggle("rings→oct", isOn: $mapper.ringsToOctave).toggleStyle(.checkbox)
                    .disabled(!mapper.geometryMode)

                Divider().frame(height: 22)

                metric("sounding", "\(midi.voiceCount)",
                       midi.voiceCount > 0 ? .green : .secondary)

                VStack(alignment: .leading, spacing: 1) {
                    Text("gate").font(.system(size: 9)).foregroundStyle(.tertiary)
                    Text(mapper.suppressed)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.tertiary)
                }
                .frame(width: 170, alignment: .leading)

                Spacer()
            }

            Divider()

            ScrollView(.horizontal, showsIndicators: false) {
              HStack(spacing: 16) {
                Text("MORPH").font(.system(size: 9)).foregroundStyle(.tertiary).kerning(1.2)

                Toggle("Ameba", isOn: $morph.enabled).toggleStyle(.switch)
                    .help("A living contour drapes over the pattern and re-molds as it morphs. Beads crawl along it and play where they stand — pitch from depth, loudness from movement.")

                slider("crawl s", $morph.crawlSeconds, 2...40, 96, digits: 1)
                    .disabled(!morph.enabled)

                slider("beads",
                       Binding(get: { Double(morph.beadCount) }, set: { morph.beadCount = Int($0) }),
                       2...12, 88, digits: 0)
                    .disabled(!morph.enabled)

                slider("sense", $morph.sense, 0.05...1.0, 90)
                    .disabled(!morph.enabled)

                Divider().frame(height: 22)

                Toggle("β₁ loops", isOn: $state.loopEnabled).toggleStyle(.switch)
                    .help("Track the pattern's structure — count and locate features. A rich still foam has a high count.")

                Toggle("edges", isOn: $state.nodeMode).toggleStyle(.checkbox)
                    .help("On: bright-ridge nodes (dots on the caustic edges, like the reference). Off: enclosed cells (β₁ loops, circles).")
                    .disabled(!state.loopEnabled && !loopVoicer.enabled)

                slider("floor", $state.loopFloor, 0.01...0.4, 90)
                    .disabled(!state.loopEnabled && !loopVoicer.enabled)

                metric("β₁", "\(analyzer.b1)",
                       (state.loopEnabled || loopVoicer.enabled) ? .cyan : .secondary)

                Toggle("Cells play", isOn: $loopVoicer.enabled).toggleStyle(.switch)
                    .help("Each enclosed cell holds a sustained note on its own MIDI channel — pitch from its radius, held while the cell lives. A still foam becomes a full chord.")
                    .onChange(of: loopVoicer.enabled) { _, on in
                        if !on { loopVoicer.allOff(midi) }
                    }

                Picker("Ch", selection: $loopVoicer.channel) {
                    ForEach(0..<16, id: \.self) { c in Text("\(c + 1)").tag(UInt8(c)) }
                }
                .frame(width: 62)
                .disabled(!loopVoicer.enabled)

                slider("cells",
                       Binding(get: { Double(loopVoicer.maxVoices) },
                               set: { loopVoicer.maxVoices = Int($0) }),
                       1...24, 88, digits: 0)
                    .disabled(!loopVoicer.enabled)

                slider("octaves", $loopVoicer.radiusOctaves, 0.5...5, 92, digits: 1)
                    .disabled(!loopVoicer.enabled)

                slider("grace",
                       Binding(get: { Double(loopVoicer.graceFrames) },
                               set: { loopVoicer.graceFrames = Int($0) }),
                       0...30, 88, digits: 0)
                    .disabled(!loopVoicer.enabled)

                Spacer(minLength: 0)
              }
            }

            ScrollView(.horizontal, showsIndicators: false) {
              HStack(spacing: 16) {
                Text("MOTION").font(.system(size: 9)).foregroundStyle(.tertiary).kerning(1.2)

                motionMeter

                slider("gain",
                       Binding(get: { Double(analyzer.motionGain) },
                               set: { analyzer.motionGain = Float($0) }),
                       1...200, 96, digits: 0)

                slider("smooth",
                       Binding(get: { Double(analyzer.motionSmoothing) },
                               set: { analyzer.motionSmoothing = Float($0) }),
                       0...0.95, 100)

                slider("→ tempo", $mapper.motionToTempo, 0...6, 102, digits: 1)

                slider("→ vel", $mapper.motionToVelocity, 0...1, 92)

                Toggle("Trigger", isOn: $mapper.motionTrigger).toggleStyle(.checkbox)
                    .help("Fire all voices at once when motion spikes past the level.")

                slider("level",
                       Binding(get: { Double(mapper.motionTriggerLevel) },
                               set: { mapper.motionTriggerLevel = Float($0) }),
                       0...1, 94)
                    .disabled(!mapper.motionTrigger)

                Spacer(minLength: 0)
              }
            }

            ScrollView(.horizontal, showsIndicators: false) {
              HStack(spacing: 16) {
                Text("HYPERGRAPH").font(.system(size: 9)).foregroundStyle(.tertiary).kerning(1.2)

                Toggle("Compose", isOn: $composer.enabled).toggleStyle(.switch)
                    .help("The water composes within music theory: mesh regularity → harmonic tension (crystal = resolve, chaos = tension), angular centroid → root, triangle count → density. Voice-led chords.")
                    .onChange(of: composer.enabled) { _, on in if !on { composer.allOff(midi) } }

                Toggle("mesh", isOn: $state.showMesh).toggleStyle(.checkbox)
                    .help("Draw the Delaunay hypergraph on the dish copy.")

                Picker("Ch", selection: $composer.channel) {
                    ForEach(0..<16, id: \.self) { c in Text("\(c + 1)").tag(UInt8(c)) }
                }
                .frame(width: 62).disabled(!composer.enabled)

                Picker("Mode", selection: $composer.modeIndex) {
                    ForEach(Array(HarmonyGrammar.allModes.enumerated()), id: \.offset) { i, m in
                        Text(m.name).tag(i)
                    }
                }
                .frame(width: 150).disabled(!composer.enabled)

                slider("tonic",
                       Binding(get: { Double(composer.tonic) }, set: { composer.tonic = Int($0) }),
                       33...57, 96, digits: 0)
                    .disabled(!composer.enabled)

                slider("step ms", $composer.stepMs, 300...4000, 110, digits: 0)
                    .disabled(!composer.enabled)

                slider("respond", $composer.responsiveness, 0...1, 96)
                    .disabled(!composer.enabled)

                Divider().frame(height: 22)

                metric("reg", String(format: "%.2f", composer.regularity),
                       composer.enabled ? .cyan : .secondary)
                metric("tension", String(format: "%.2f", composer.tensionTarget),
                       composer.enabled ? .orange : .secondary)
                metric("chord", composer.romanLabel, composer.enabled ? .green : .secondary)

                Spacer(minLength: 0)
              }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    /// Slider plus a typed field: drag for feel, type + Enter for exact values.
    /// Typed input clamps to the slider's range. Fixed widths so nothing reflows.
    private func slider(_ label: String, _ value: Binding<Double>,
                        _ range: ClosedRange<Double>, _ width: CGFloat,
                        digits: Int = 2, typed: Bool = true) -> some View {
        // The label keeps its natural width — the column grows rather than
        // ellipsizing. Only the slider has a fixed width.
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 3) {
                Text(label)
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.tertiary)
                    .fixedSize()
                Spacer(minLength: 2)
                if typed {
                    NumField(value: value, range: range, digits: digits)
                        .frame(width: 52)
                }
            }
            Slider(value: value, in: range).frame(width: width)
        }
        .fixedSize()
    }

    /// Post-gain agitation against the trigger level, plus the raw frame delta.
    /// Set `gain` so the bar swings across most of its width as the water works.
    private var motionMeter: some View {
        let agitation = CGFloat(min(max(analyzer.features.agitation, 0), 1))
        return VStack(alignment: .leading, spacing: 1) {
            Text(String(format: "agit %.2f   raw %.4f",
                        analyzer.features.agitation, analyzer.rawMotion))
                .font(.system(size: 9, design: .monospaced))
                .monospacedDigit()
                .lineLimit(1)
                .foregroundStyle(.tertiary)
                .frame(width: 150, alignment: .leading)
            ZStack(alignment: .leading) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(Color.secondary.opacity(0.15))
                RoundedRectangle(cornerRadius: 2)
                    .fill(mapper.triggerFlash ? Color.orange : Color.green.opacity(0.7))
                    .frame(width: 150 * agitation)
                if mapper.motionTrigger {
                    Rectangle()
                        .fill(Color.orange.opacity(0.9))
                        .frame(width: 1.5)
                        .offset(x: 150 * CGFloat(mapper.motionTriggerLevel))
                }
            }
            .frame(width: 150, height: 10)
        }
    }
}
