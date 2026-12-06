# Yapay Zekâ Aynası

Permanent exhibit for Eskişehir Bilim Deney Merkezi. A camera watches the visitors, and a full-screen
mirror shows each face as a live mesh. It reads their emotion and estimated age, counts the people
in front of the screen, and offers a game that suits the group: emotion race, statue, animal faces
for kids, duel, dance (solo and duel) and "everyone smile" for groups.

Everything runs locally. No picture is stored. Only daily visitor numbers are kept, in `data/sayac.json`.

## How it fits together

```
camera ─▶ Python perception server (src/server.py) ─▶ WebSocket 127.0.0.1:8765 ─▶ Chrome kiosk (web/)
```

- **Python only perceives.** It runs MediaPipe face landmarks (up to 6 faces), EmotiEffLib emotions and
  MiVOLO v2 age (a batched worker on the GPU), plus MediaPipe pose while a dance game asks for it.
  Each camera frame is sent as one binary packet: JSON header, int16 landmarks and JPEG
  (`src/protocol.py`).
- **The browser does the rest:** game logic, animation (Canvas2D plus CSS), sound (WebAudio, no audio
  files) and texts. It is plain ES modules with no build step.
- **Settings:** `config/varsayilan.json` holds the defaults. Each site changes only `config/deney.json`:
  texts, game rotation, durations, camera. Texts are deliberately not tied to the case print.

## Run (Mac, development)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.server --sim     # fake visitors, no camera
python -m src.server           # real camera
```

Then open http://127.0.0.1:8765.

Hidden keys:

- `Ctrl+Shift+D`: diagnostics panel. In simulation, keys `0`–`6` set the number of people, `K` puts one child in front and `A` goes back to automatic.
- `Ctrl+Shift+R`: reload.
- `Ctrl+Shift+Q` (press twice): maintenance exit.

Adding `?adim` to the address steps the screen on every camera frame. Use it only for tests in a
hidden browser.

The old OpenCV interface (`python src/main.py`) still works. It is also archived on branch
`arsiv/opencv-v1` (tag `opencv-arsiv`).

## Tests

```bash
python -m unittest discover -s tests -t .      # age aggregation, protocol, counters, camera reconnect, config
node --test "web/tests/*.test.js"              # pose matching, game choice, statue score, texts
```

## Windows kiosk (HP + RTX 4060 + LG OLED)

The Windows kit lives in `kurulum/`.

- On the Mac, `scripts/usb_hazirla.sh /Volumes/USB` copies the app, the models and the kit to a USB stick.
- On the PC, run `1_KUR.bat`. It installs Python 3.11, CUDA torch, Chrome kiosk, the watchdog task,
  auto-logon, power settings and RustDesk.
- `kurulum/usb-kok/OKU_BENI.txt` is the Turkish guide for staff. It covers daily use, maintenance mode,
  editing texts, the BIOS and TV settings, and what to ask the municipality IT (the PC is
  domain-joined).
- `scripts/paket_indir.sh` prepares an offline package folder in case the network blocks pip.

Runtime safety:

- A server loop restarts Python within seconds.
- The watchdog checks `/health` and the Chrome window every minute.
- The camera reconnects on its own.
- The analyzer rebuilds itself after repeated errors.
- The page reloads itself after an error storm.
- Every morning between 05:00 and 07:00, Chrome and Python are refreshed.
