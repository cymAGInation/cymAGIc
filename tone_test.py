"""Which output device actually reaches the transducer?

Plays a short tone on one device so you can hear where the drive signal ends
up. Nothing else in the rig needs to be running.

  python3 tone_test.py                       # list devices, play nothing
  python3 tone_test.py "AudioBox"            # 3 s at 42 Hz
  python3 tone_test.py "Loopback Audio 3"    # same, through the virtual device
  python3 tone_test.py 1 --freq 60 --amp 0.4 --secs 5
"""
import argparse
import numpy as np
import sounddevice as sd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("device", nargs="?", default=None,
                   help="Output device: index or name fragment.")
    p.add_argument("--freq", type=float, default=42.0,
                   help="Tone frequency in Hz (default 42 — a strong mode on "
                        "the dish this was written for).")
    p.add_argument("--amp", type=float, default=0.25,
                   help="Amplitude 0..1 (default 0.25). Start low: this drives "
                        "an amplifier.")
    p.add_argument("--secs", type=float, default=3.0)
    a = p.parse_args()

    devs = [(i, d) for i, d in enumerate(sd.query_devices())
            if d["max_output_channels"] > 0]
    if a.device is None:
        print("Output devices:")
        for i, d in devs:
            star = " <== system default" if i == sd.default.device[1] else ""
            print(f"  [{i:2}] {d['name']}  ({d['default_samplerate']:.0f} Hz){star}")
        print("\nPlay a tone on one of them:")
        print('  python3 tone_test.py "AudioBox"')
        return

    idx = None
    try:
        idx = int(a.device)
    except ValueError:
        for i, d in devs:
            if a.device.lower() in d["name"].lower():
                idx = i
                break
    if idx is None:
        print(f"No output device matching {a.device!r}.")
        return

    info = sd.query_devices(idx)
    sr = int(info["default_samplerate"])
    amp = float(np.clip(a.amp, 0.0, 0.9))
    n = int(a.secs * sr)
    # Phase-accumulated, and faded in/out over 50 ms so the test itself cannot
    # be the thing that pops.
    t = np.arange(n) / sr
    sig = amp * np.sin(2 * np.pi * a.freq * t)
    fade = int(0.05 * sr)
    if n > 2 * fade:
        sig[:fade] *= np.linspace(0, 1, fade)
        sig[-fade:] *= np.linspace(1, 0, fade)

    print(f"Playing {a.freq:.1f} Hz at amp {amp:.2f} for {a.secs:.1f}s")
    print(f"  -> [{idx}] {info['name']} @ {sr} Hz")
    print("  If you hear nothing, this device is not reaching your speaker.")
    sd.play(sig.astype(np.float32), samplerate=sr, device=idx, blocking=True)
    print("Done.")


main()
