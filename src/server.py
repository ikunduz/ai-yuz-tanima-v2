"""Yapay Zekâ Aynası: local server for the browser exhibit.

    python -m src.server            # real camera
    python -m src.server --sim      # fake visitors, no camera needed

Then open http://127.0.0.1:8765 (Chrome --kiosk on the exhibit PC).

Routes:
    /             the exhibit page (files in web/)
    /config.json  merged settings (config/varsayilan.json + config/deney.json)
    /health       JSON status for the watchdog (HTTP 503 when the camera loop is stuck)
    /ws           one binary packet per camera frame (see src/protocol.py); JSON commands back
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set

from aiohttp import WSMsgType, web

try:
    from .config import DEFAULT_CONFIG, PROJECT_ROOT
    from .exhibit_config import apply_perception_settings, load_exhibit_config
    from .perception import LOADING_GRACE_S, PerceptionEngine
    from .visitor_counter import CounterStore
except ImportError:  # python src/server.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import DEFAULT_CONFIG, PROJECT_ROOT
    from exhibit_config import apply_perception_settings, load_exhibit_config
    from perception import LOADING_GRACE_S, PerceptionEngine
    from visitor_counter import CounterStore

log = logging.getLogger("server")

WEB_DIR = PROJECT_ROOT / "web"
KIDS_DIR = PROJECT_ROOT / "assets" / "kids"
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"
MAINTENANCE_FLAG = DATA_DIR / "BAKIM"
HANG_EXIT_SECONDS = 30.0


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "sunucu.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [file_handler, console]
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)


@web.middleware
async def no_cache(request: web.Request, handler):
    response = await handler(request)
    # After a git pull the kiosk must load the new files, never a cached copy.
    response.headers["Cache-Control"] = "no-store"
    return response


class ExhibitServer:
    def __init__(self, simulate: bool) -> None:
        self.simulate = simulate
        self.settings, warnings = load_exhibit_config()
        app_config = apply_perception_settings(DEFAULT_CONFIG, self.settings)
        # Simulated visitors must never touch the real visitor numbers.
        self.counters = CounterStore(DATA_DIR / ("sayac_sim.json" if simulate else "sayac.json"))
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.packet_ready: Optional[asyncio.Condition] = None
        self.engine = PerceptionEngine(
            app_config,
            self.settings,
            self.counters,
            simulate=simulate,
            on_packet=self._on_packet_from_thread,
        )
        self.engine.warnings = list(warnings)
        self.clients: Set[web.WebSocketResponse] = set()
        self.shutdown_requested = False

    # ── packet hand-over from the camera thread ───────────
    def _on_packet_from_thread(self) -> None:
        loop = self.loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._notify()))

    async def _notify(self) -> None:
        assert self.packet_ready is not None
        async with self.packet_ready:
            self.packet_ready.notify_all()

    # ── routes ────────────────────────────────────────────
    async def config_json(self, request: web.Request) -> web.Response:
        # Read again on every page load: edited texts and game settings in deney.json show up
        # after a page refresh (Ctrl+Shift+R). Camera settings still need a server restart.
        settings, warnings = load_exhibit_config()
        payload = dict(settings)
        payload["_warnings"] = warnings
        payload["_simulate"] = self.simulate
        return web.json_response(payload, dumps=lambda o: json.dumps(o, ensure_ascii=False))

    async def health(self, request: web.Request) -> web.Response:
        status = self.engine.health()
        status["clients"] = len(self.clients)
        return web.json_response(status, status=200 if status["ok"] else 503)

    async def static_file(self, request: web.Request) -> web.StreamResponse:
        tail = request.match_info.get("tail", "") or "index.html"
        base = WEB_DIR
        if tail.startswith("kids/"):
            base, tail = KIDS_DIR, tail[len("kids/"):]
        target = (base / tail).resolve()
        if base.resolve() not in target.parents and target != base.resolve():
            raise web.HTTPForbidden()
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(target)

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10.0, max_msg_size=1 << 20)
        await ws.prepare(request)
        self.clients.add(ws)
        log.info("Tarayici baglandi (%d istemci)", len(self.clients))
        sender = asyncio.ensure_future(self._send_loop(ws))
        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT:
                    await self._handle_command(ws, message.data)
                elif message.type == WSMsgType.ERROR:
                    break
        finally:
            sender.cancel()
            self.clients.discard(ws)
            log.info("Tarayici ayrildi (%d istemci)", len(self.clients))
        return ws

    async def _send_loop(self, ws: web.WebSocketResponse) -> None:
        assert self.packet_ready is not None
        last_seq = -1
        try:
            while not ws.closed:
                async with self.packet_ready:
                    await self.packet_ready.wait_for(lambda: self.engine.latest()[0] != last_seq)
                seq, packet = self.engine.latest()
                last_seq = seq
                if packet is not None:
                    await ws.send_bytes(packet)
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        except Exception:
            log.exception("Paket gonderilemedi")

    async def _handle_command(self, ws: web.WebSocketResponse, text: str) -> None:
        try:
            command: Dict[str, Any] = json.loads(text)
        except ValueError:
            return
        name = command.get("cmd")
        if name == "pose":
            self.engine.request_pose(float(command.get("seconds", 4.0)))
        elif name == "group":
            people = int(command.get("people", 0))
            record = self.counters.report_group(people)
            await ws.send_str(json.dumps({"type": "group", "people": people, "record": record}))
        elif name == "sim":
            value = command.get("people")
            self.engine.force_sim_people(None if value is None else int(value), kid=bool(command.get("kid")))
        elif name == "simPose":
            self.engine.set_sim_target_arms(command.get("arms"))
        elif name == "log":
            level = logging.ERROR if command.get("level") == "error" else logging.INFO
            logging.getLogger("tarayici").log(level, "%s", str(command.get("msg", ""))[:2000])
        elif name == "maintenance":
            await self._enter_maintenance()

    async def _enter_maintenance(self) -> None:
        log.warning("Bakim modu istendi: bekci uygulamayi yeniden baslatmayacak")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        MAINTENANCE_FLAG.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        script = PROJECT_ROOT / "kurulum" / "bakim.ps1"
        if platform.system() == "Windows" and script.exists():
            subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.shutdown_requested = True

    # ── lifecycle ─────────────────────────────────────────
    async def _watch_health(self) -> None:
        while True:
            await asyncio.sleep(5.0)
            if self.shutdown_requested:
                await asyncio.sleep(1.0)
                raise web.GracefulExit()
            last = self.engine.last_packet_at
            loading = self.engine.health().get("loadingS")
            if loading is not None and loading < LOADING_GRACE_S:
                continue  # models are still loading
            if last and time.monotonic() - last > HANG_EXIT_SECONDS:
                log.error("Algi dongusu %d sn'dir paket uretmiyor; surec kapatiliyor (bekci yeniden baslatir)", HANG_EXIT_SECONDS)
                logging.shutdown()
                os._exit(3)

    async def on_startup(self, app: web.Application) -> None:
        self.loop = asyncio.get_running_loop()
        self.packet_ready = asyncio.Condition()
        self.engine.start()
        app["health_task"] = asyncio.ensure_future(self._watch_health())

    async def on_cleanup(self, app: web.Application) -> None:
        app["health_task"].cancel()
        for ws in list(self.clients):
            await ws.close()
        await asyncio.get_running_loop().run_in_executor(None, self.engine.stop)
        self.counters.maybe_save(time.monotonic(), force=True)
        log.info("Sunucu kapandi")

    def build_app(self) -> web.Application:
        app = web.Application(middlewares=[no_cache])
        app.router.add_get("/config.json", self.config_json)
        app.router.add_get("/health", self.health)
        app.router.add_get("/ws", self.websocket)
        app.router.add_get("/{tail:.*}", self.static_file)
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)
        return app


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Yapay Zekâ Aynası sunucusu")
    parser.add_argument("--sim", action="store_true", help="kamera yerine sahte ziyaretciler")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    setup_logging(LOG_DIR)
    if MAINTENANCE_FLAG.exists():
        MAINTENANCE_FLAG.unlink()  # starting by hand ends maintenance
    server = ExhibitServer(simulate=args.sim)
    port = args.port or int(server.settings.get("server", {}).get("port", 8765))
    log.info("Sunucu basliyor: http://%s:%d %s", args.host, port, "(simulasyon)" if args.sim else "")
    try:
        web.run_app(server.build_app(), host=args.host, port=port, print=None, handle_signals=True)
    except OSError as exc:
        log.error("Port %d kullanilamiyor (%s). Sunucu zaten calisiyor olabilir.", port, exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
