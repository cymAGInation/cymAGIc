import CoreMIDI
import Combine

/// A virtual MIDI source named "Cymagic". Any DAW will list it as an input with
/// no configuration — the app never opens an audio device and makes no sound.
final class MIDIOut: ObservableObject {
    @Published private(set) var status = "starting"
    @Published private(set) var isLive = false
    @Published private(set) var sentCount = 0

    private var client = MIDIClientRef()
    private var source = MIDIEndpointRef()
    private var heldNote: UInt8?
    /// voice id (the harmonic order) → note currently sounding for it
    private var held: [Int: UInt8] = [:]

    init() {
        var err = MIDIClientCreateWithBlock("Cymagic" as CFString, &client, nil)
        guard err == noErr else {
            status = "MIDI client failed (\(err))"
            return
        }
        err = MIDISourceCreateWithProtocol(client, "Cymagic" as CFString, ._1_0, &source)
        guard err == noErr else {
            status = "MIDI source failed (\(err))"
            return
        }
        isLive = true
        status = "virtual port “Cymagic” live"
    }

    // UMP 32-bit MIDI 1.0 channel-voice word:
    //   [31:28] message type 0x2   [27:24] group
    //   [23:16] status|channel     [15:8] data1   [7:0] data2
    private func word(_ statusByte: UInt8, _ channel: UInt8, _ d1: UInt8, _ d2: UInt8) -> UInt32 {
        let s = UInt32(statusByte | (channel & 0x0F))
        return (UInt32(0x2) << 28)
            | (UInt32(0) << 24)
            | (s << 16)
            | (UInt32(d1 & 0x7F) << 8)
            | UInt32(d2 & 0x7F)
    }

    private func send(_ w: UInt32) {
        guard isLive else { return }
        var list = MIDIEventList()
        var packet = MIDIEventListInit(&list, ._1_0)
        var words = [w]
        packet = MIDIEventListAdd(&list, MemoryLayout<MIDIEventList>.size, packet, 0, 1, &words)
        _ = packet
        MIDIReceivedEventList(source, &list)
        sentCount += 1
    }

    func noteOn(_ note: UInt8, velocity: UInt8, channel: UInt8) {
        send(word(0x90, channel, note, velocity))
    }

    func noteOff(_ note: UInt8, channel: UInt8) {
        send(word(0x80, channel, note, 0))
    }

    func controlChange(_ number: UInt8, value: UInt8, channel: UInt8) {
        send(word(0xB0, channel, number, value))
    }

    /// 14-bit pitch bend; 8192 is centre.
    func pitchBend(_ value: Int, channel: UInt8) {
        let v = min(max(value, 0), 16383)
        send(word(0xE0, channel, UInt8(v & 0x7F), UInt8((v >> 7) & 0x7F)))
    }

    /// Retrigger a voice: release whatever it was holding, then sound the new note.
    /// Keyed by voice rather than by note so overlapping voices don't steal each
    /// other's note-offs.
    func retrigger(voice: Int, note: UInt8, velocity: UInt8, channel: UInt8) {
        if let previous = held[voice] { noteOff(previous, channel: channel) }
        noteOn(note, velocity: velocity, channel: channel)
        held[voice] = note
    }

    func release(voice: Int, channel: UInt8) {
        if let note = held[voice] {
            noteOff(note, channel: channel)
            held[voice] = nil
        }
    }

    func releaseAll(channel: UInt8) {
        for (voice, note) in held {
            noteOff(note, channel: channel)
            held[voice] = nil
        }
        held.removeAll()
        if let n = heldNote { noteOff(n, channel: channel); heldNote = nil }
        releaseAllTuned()
    }

    var voiceCount: Int { held.count + tunedNote.count }

    // MARK: MPE — one member channel per voice, so each carries its own pitch
    // bend and the water's exact just-intonation ratios sound instead of being
    // rounded to equal temperament. Member channels are 1…15 (display 2…16);
    // channel 0 stays the master. Point the synth at Cymagic in MPE mode.

    private var tunedChannel: [Int: UInt8] = [:]   // voice key → member channel
    private var tunedNote: [Int: UInt8] = [:]      // voice key → held note
    private var freeChannels: [UInt8] = Array(1...15)

    private func allocChannel(for voice: Int) -> UInt8 {
        if let ch = tunedChannel[voice] { return ch }
        let ch = freeChannels.popLast() ?? UInt8(1 + (voice % 15))
        tunedChannel[voice] = ch
        return ch
    }

    /// Play `noteFloat` (fractional semitones) exactly: nearest note on the
    /// voice's own channel, with pitch bend carrying the remaining cents.
    func retriggerTuned(voice: Int, noteFloat: Double, velocity: UInt8, bendRange: Double) {
        let ch = allocChannel(for: voice)
        let base = min(max(Int(noteFloat.rounded()), 0), 127)
        let cents = noteFloat - Double(base)
        let bend = 8192 + Int(max(-1, min(1, cents / max(bendRange, 0.01))) * 8191)
        if let prev = tunedNote[voice] { noteOff(prev, channel: ch) }
        pitchBend(bend, channel: ch)
        noteOn(UInt8(base), velocity: velocity, channel: ch)
        tunedNote[voice] = UInt8(base)
    }

    func releaseTuned(voice: Int) {
        if let ch = tunedChannel[voice] {
            if let note = tunedNote[voice] { noteOff(note, channel: ch) }
            if !freeChannels.contains(ch) { freeChannels.append(ch) }
        }
        tunedNote[voice] = nil
        tunedChannel[voice] = nil
    }

    private func releaseAllTuned() {
        for (voice, note) in tunedNote {
            if let ch = tunedChannel[voice] { noteOff(note, channel: ch) }
        }
        tunedNote.removeAll()
        tunedChannel.removeAll()
        freeChannels = Array(1...15)
    }
}
