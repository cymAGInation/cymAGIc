"""The drive's own process: plays audio it is handed, and does nothing else.

The finder makes its tone in the same Python process that runs persistent
homology, OpenCV, the vision and Tk. Python runs one thread at a time, so when
one of those holds on for longer than an audio block, the tone's callback
misses its deadline and CoreAudio logs "Audio IO Overload ... client timeout".
Through the amp that is a pop. It grew with the run (2026-12-07: none for the
first 10 minutes, then 255 in the next hour, every ~10 s), and the finder's
own underrun counter never saw it, because a callback that is merely late is
not reported to it.

So the finder now computes its audio about half a second AHEAD, exactly as
before, and pipes it here. This process owns the output device and only copies
samples, so nothing the finder does can make the sound late. A plain frequency
generator ran for hours without a pop for the same reason.

    python3 audio_pump.py --device NAME --rate 44100 --block 4096

stdin : raw float32 mono samples, `--block` frames at a time.
stdout: "ready", then "<frames played> <starved callbacks> <device status flags>"
        about 20 times a second, so the finder can keep half a second ahead.
It exits when stdin closes (the finder quit or crashed): it plays out what it
holds, then stops.
"""
import argparse
import collections
import sys
import threading
import time

import numpy as np
import sounddevice as sd


def resolve(name):
    """Output device index by exact name, then by name fragment; None = default."""
    if not name:
        return None
    outs = [(i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]
    for i, n in outs:
        if n == name:
            return i
    for i, n in outs:
        if name.lower() in n.lower():
            return i
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None)
    p.add_argument("--rate", type=int, required=True)
    p.add_argument("--block", type=int, default=4096, help="frames per chunk arriving on stdin")
    p.add_argument("--device-block", type=int, default=1024, help="frames per device callback")
    a = p.parse_args()

    fifo = collections.deque()
    st = {"played": 0, "starved": 0, "status": 0, "eof": False}
    cur = [None, 0]                      # chunk being played, position in it

    def callback(out, frames, time_info, status):
        if status:
            st["status"] += 1
        filled = 0
        while filled < frames:
            c, pos = cur
            if c is None or pos >= len(c):
                try:
                    c, pos = fifo.popleft(), 0
                except IndexError:
                    out[filled:, 0] = 0.0
                    if not st["eof"]:
                        st["starved"] += 1
                    break
                cur[0] = c
            n = min(frames - filled, len(c) - pos)
            out[filled:filled + n, 0] = c[pos:pos + n]
            cur[1] = pos + n
            filled += n
        st["played"] += frames

    stream = sd.OutputStream(samplerate=a.rate, channels=1, dtype="float32",
                             device=resolve(a.device), blocksize=a.device_block, callback=callback)
    stream.start()
    print("ready", flush=True)

    def report():
        while not st["eof"] or fifo:
            print(f"{st['played']} {st['starved']} {st['status']}", flush=True)
            time.sleep(0.05)

    threading.Thread(target=report, daemon=True).start()
    nbytes = a.block * 4
    src = sys.stdin.buffer
    while True:
        chunk = src.read(nbytes)
        if not chunk or len(chunk) < nbytes:
            break
        fifo.append(np.frombuffer(chunk, dtype=np.float32).copy())
    st["eof"] = True
    t_end = time.time() + 2.0            # play out what is held, then stop
    while (fifo or (cur[0] is not None and cur[1] < len(cur[0]))) and time.time() < t_end:
        time.sleep(0.02)
    stream.stop()
    stream.close()


if __name__ == "__main__":
    main()
