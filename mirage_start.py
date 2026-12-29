"""Open Cymagic's Mirage panel without loading a model into the finder."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8776"


def ready():
    try:
        with urlopen(URL + "/health", timeout=1) as response:
            return json.load(response).get("app") == "cymagic-mirage"
    except (OSError, ValueError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not ready():
        python = ROOT / ".venv-mirage/bin/python"
        if not python.exists():
            raise SystemExit("Mirage's environment is missing: .venv-mirage/bin/python")
        logs = ROOT / "runs/mirage"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / "server.log").open("ab") as log:
            process = subprocess.Popen([str(python), str(ROOT / "mirage_vision.py")],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=log, start_new_session=True)
        for _ in range(60):
            if ready():
                break
            if process.poll() is not None:
                raise SystemExit(f"Mirage did not start. See {logs / 'server.log'}")
            time.sleep(.2)
        else:
            raise SystemExit(f"Mirage is still starting. See {logs / 'server.log'}")
    if not args.no_browser:
        webbrowser.open(URL)
    print(URL)


if __name__ == "__main__":
    main()
