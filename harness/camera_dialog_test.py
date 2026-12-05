"""The start dialog's camera list: names in OpenCV's own numbering.

OpenCV numbers the Mac's cameras by sorting their unique IDs; the dialog
reads names and IDs from system_profiler and shows a name only when that
list and what OpenCV opens agree camera for camera. The dialog runs on the
headless Tk stand-in (the scan runs, the list is recorded, Start is
pressed), with fake cameras and a throwaway prefs file (never ~/Downloads).

    python3 harness/camera_dialog_test.py
"""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "build"))
sys.path.insert(0, os.path.join(HERE, ".."))
import headless_tk
headless_tk.install()
import tkinter as tk
import cv2
import cymatic_resonance_finder_hypergraph as hg

TMP = os.path.join(HERE, "tmp", "camera_dialog")
os.makedirs(TMP, exist_ok=True)
hg.PREFS_PATH = os.path.join(TMP, "prefs.json")
hg.SineDriver.list_devices = staticmethod(lambda: [])

# ── the stand-in, recording: the list's rows, the selection, Start pressed ──
lists, buttons = [], []
class Listbox(tk.Listbox):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.rows, self.sel = [], (); lists.append(self)
    def insert(self, _where, text): self.rows.append(text)
    def selection_set(self, i): self.sel = (i,)
    def curselection(self): return self.sel
class Button(tk.Button):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); buttons.append(self)
tk.Listbox, tk.Button = Listbox, Button
tk.Tk.after = lambda self, _ms, fn=None, *a: fn(*a) if fn else None
press = [None]       # which row Start is pressed on (None: as preselected)
def mainloop(self, *a, **k):
    lb = lists[-1]
    if press[0] is not None:
        lb.sel = (press[0],)
    next(b for b in buttons if b._cfg.get("text") == "Start")._cfg["command"]()
tk.Tk.mainloop = mainloop

SIZES = {0: (1920, 1080), 1: (1280, 720), 2: (1920, 1080), 3: (1280, 720), 4: (1920, 1440)}
class FakeCapture:
    def __init__(self, i, *a): self.i = i
    def isOpened(self): return self.i in SIZES
    def get(self, prop):
        return SIZES[self.i][0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 1]
    def release(self): pass
cv2.VideoCapture = FakeCapture

def dialog(names, prefs=None, row=None):
    lists.clear(); buttons.clear(); press[0] = row
    hg.camera_names = lambda: names
    if os.path.exists(hg.PREFS_PATH):
        os.remove(hg.PREFS_PATH)
    if prefs:
        json.dump(prefs, open(hg.PREFS_PATH, "w"))
    cam, _backend, _audio, _strat, _amp = hg.pick_camera()
    return cam, lists[-1].rows, json.load(open(hg.PREFS_PATH))

real = hg.camera_names
try:
    # 1. The ordering: by unique ID, as OpenCV sorts, not as the system lists.
    profiler = {"SPCameraDataType": [
        {"_name": "Cam Link 4K", "spcamera_unique-id": "0x22000000fd9007b"},
        {"_name": "Elgato Virtual Camera", "spcamera_unique-id": "C8DB174F-4D65-437F-8134-A6582FA617F0"},
        {"_name": "OBS Virtual Camera", "spcamera_unique-id": "7626645E-4425-469E-9D8B-97E0FA59AC75"},
        {"_name": "FaceTime HD Camera", "spcamera_unique-id": "1FD4B3A2-236E-492B-8CE5-255DD288CE50"},
        {"_name": "Jeffrey’s iPhone Camera", "spcamera_unique-id": "D3668454-2FF3-4382-A82D-D25B00000001"}]}
    _run = subprocess.run
    subprocess.run = lambda *a, **k: type("R", (), {"stdout": json.dumps(profiler)})()
    names = real()
    subprocess.run = _run
    assert names == ["Cam Link 4K", "FaceTime HD Camera", "OBS Virtual Camera",
                     "Elgato Virtual Camera", "Jeffrey’s iPhone Camera"], names
    print("OpenCV order from the system's list:", names)
    print("This Mac now:", real())

    # 2. Names shown, and the one picked is remembered by name.
    cam, rows, prefs = dialog(names, row=0)
    print("\n".join(rows))
    assert rows[0] == "  Camera 0  Cam Link 4K  1920x1080" and "iPhone" in rows[4]
    assert cam == 0 and prefs["cam_name"] == "Cam Link 4K" and prefs["cam"] == 0

    # 3. The numbers shifted (a camera came in ahead of the rig's): the
    #    rig is found by its name, not the old number.
    shifted = ["Another Camera"] + names[:4]
    cam, rows, prefs = dialog(shifted, prefs={"cam": 0, "cam_name": "Cam Link 4K"})
    assert cam == 1 and rows[1].startswith("  Camera 1  Cam Link 4K"), (cam, rows)

    # 4. The system's list and what opened disagree: no names at all.
    cam, rows, prefs = dialog(names + ["Desk View"], prefs={"cam": 2})
    assert all("Cam Link" not in r for r in rows) and cam == 2 and prefs["cam_name"] is None
    cam, rows, prefs = dialog(None, prefs={"cam": 0})
    assert rows[0] == "  Camera 0  1920x1080" and cam == 0

    # 5. The error at launch names the camera.
    assert hg.camera_label(0, names) == "camera 0 (Cam Link 4K)"
    assert hg.camera_label(7, names) == "camera 7" and hg.camera_label(None, names) == "camera None"
finally:
    hg.camera_names = real
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)
print("Camera dialog checks passed")
