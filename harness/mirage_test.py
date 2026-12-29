"""Exercise feed auth, reconnection, paused work, and the local panel boundary.

    .venv-mirage/bin/python harness/mirage_test.py

No camera, audio, or downloaded model is used by these checks.
"""
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirage_vision import FinderFeed, Observer, make_server
from rig_control import ControlServer


def picture():
    output = io.BytesIO()
    Image.new("RGB", (48, 32), "green").save(output, "JPEG")
    return output.getvalue()


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError("Timed out waiting for observer")


class FakeModel:
    def describe(self, *args, **kwargs):
        return {"objects": [{"name": "test object"}], "text": []}


class MirageTest(unittest.TestCase):
    def test_real_finder_feed_reconnects_without_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            control_file = Path(folder) / "control.json"
            observer = Observer(FinderFeed(control_file), interval=1, model_factory=FakeModel)
            observer.start()
            control = None
            try:
                wait_for(lambda: "Waiting for Cymagic" in observer.snapshot()["status"])
                control = ControlServer(0, str(control_file))
                control.publish_frame(picture())
                observer.wake.set()
                wait_for(lambda: observer.snapshot()["result"] is not None)
                self.assertEqual(observer.snapshot()["source"], "Live Cymagic dish camera")
                self.assertEqual(control.pending(), [])
                control.close()
                control = None
                observer.wake.set()
                wait_for(lambda: observer.snapshot()["image"] is None)
                self.assertIsNone(observer.snapshot()["result"])
                control = ControlServer(0, str(control_file))
                control.publish_frame(picture())
                observer.wake.set()
                wait_for(lambda: observer.snapshot()["result"] is not None)
                self.assertEqual(control.pending(), [])
            finally:
                observer.close()
                if control:
                    control.close()

    def test_pause_discards_in_flight_result(self):
        entered, release = threading.Event(), threading.Event()

        class BlockingModel:
            def describe(self, *args, **kwargs):
                entered.set()
                release.wait(5)
                return {"objects": [{"name": "stale"}]}

        class Feed:
            def read(self):
                return picture()

        observer = Observer(Feed(), model_factory=BlockingModel)
        observer.start()
        try:
            self.assertTrue(entered.wait(2))
            observer.set_mode("paused")
            release.set()
            time.sleep(.1)
            self.assertIsNone(observer.snapshot()["result"])
            self.assertEqual(observer.snapshot()["status"], "Paused")
        finally:
            release.set()
            observer.close()

    def test_panel_auth_origin_and_image_validation(self):
        observer = Observer(None, model_factory=FakeModel)
        server = make_server(observer, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base) as response:
                token = re.search("const session='([^']+)'", response.read().decode())[1]
            with self.assertRaises(HTTPError) as error:
                urlopen(base + "/api/state")
            self.assertEqual(error.exception.code, 401)
            headers = {"X-Mirage-Session": token}
            request = Request(base + "/api/state", headers=headers)
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["app"], "cymagic-mirage")
            request = Request(base + "/api/state", headers={**headers, "Origin": "https://example.com"})
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 403)
            request = Request(base + "/api/image", data=b"not an image", headers=headers)
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 400)
            self.assertIsNone(observer.pending)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
