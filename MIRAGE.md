# Mirage camera observations

Click **Mirage** beside **Save Locks** in the resonance finder, or run
`python3 mirage_start.py`. The panel opens at http://127.0.0.1:8776.
Start the resonance finder normally to supply its dish camera. Click **Live
camera** in the Mirage panel. **Try saved dish** tests a saved rig image;
**Choose image** analyzes a local file. Both pause live observation until
**Live camera** is selected again.

Mirage uses Cactus Compute 4.4.0, installed in `.venv-mirage`, with its runtime
and model cached in `.mirage-cache`. The service runs offline after installation,
uses two CPU threads, resizes images to at most 640 pixels on the longest side,
and checks the finder at most once every three seconds. It reads the existing
authenticated `GET /frame.jpg` feed using `~/.cymagic/control.json`; it never
opens another camera, loads LM Studio, or sends a drive command. The service
waits and reconnects automatically when the finder starts or restarts.

The model reports generic objects and Latin-script text. Its labels are not
trained measurements of Faraday waves, stability, or pattern quality. The
physics analysis and learner keep judging the dish. Mirage observations are
displayed separately, with raw JSON available in **Full observation**.

To stop observations, click **Pause**. To release the whole service's memory,
stop the `mirage_vision.py` process. It is not registered to start at login.

Logs: `runs/mirage/server.log`. Runtime dependencies can be checked with
`.venv-mirage/bin/python -m pip check`. No training, Torch, JAX, or MLX extras
are installed in this environment.
