"""Real-time game visualiser.

Renders the top-down heightmap + side-profile figure used in the analysis
notebook, but updated in-place after each placement. Always saves to disk;
optionally starts a tiny HTTP server so you can watch from a browser
(including over SSH port-forward).

Usage (embedded in a runner):

    viz = GameVisualizer(save_dir='logs', snapshot_every=3, http_port=8088)
    viz.begin_game(game_id='g_abc', mode='compete', game_num=1, total_games=25)
    ...
    for each placement:
        viz.refresh(sim_state, box_count=N, density=D, note=None)
    viz.end_game(final_density=D, termination='completed')
    ...
    viz.close()

The HTTP server serves a single page at /, auto-refreshing a PNG every
500 ms. The image is ``logs/_current_live.png`` — stable across games, so
the browser tab stays open across all 25 games of an eval run.
"""
from __future__ import annotations

import http.server
import shutil
import socketserver
import threading
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless — we render to disk, browser serves
import matplotlib.pyplot as plt
import numpy as np

from src.sim.heightmap import TRUCK_DEPTH, TRUCK_HEIGHT, TRUCK_WIDTH

_CURRENT_FILENAME = "_current_live.png"
_INDEX_HTML = """<!doctype html>
<html><head><title>Dexterity Packing — Live</title><style>
  body {background:#0b0c10; color:#e6e6e6; font-family:ui-monospace,Menlo,monospace;
        margin:0; padding:1.5em;}
  h1 {font-size:1rem; color:#9ae; margin:0 0 .6em 0; font-weight:600;}
  img {max-width:100%; height:auto; border:1px solid #222; background:#fff;}
  .hint {color:#777; margin-top:.6em; font-size:.85em;}
</style></head><body>
  <h1>Dexterity Packing — live game view</h1>
  <img id="img" src="/current.png" alt="current game view"/>
  <div class="hint">refreshes every 500 ms &middot; serving logs/_current_live.png</div>
  <script>
    const img = document.getElementById('img');
    function refresh() { img.src = '/current.png?t=' + Date.now(); }
    setInterval(refresh, 500);
  </script>
</body></html>"""


class _Handler(http.server.BaseHTTPRequestHandler):
    current_path: Path = Path("logs") / _CURRENT_FILENAME

    def log_message(self, *args: Any, **kwargs: Any) -> None:
        # Silence the default per-request stderr spam.
        pass

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = _INDEX_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/current.png":
            p = type(self).current_path
            if not p.exists():
                self.send_error(404, "no current frame yet")
                return
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)


def start_http_viewer(port: int, current_path: Path) -> socketserver.BaseServer:
    """Start a background thread serving the live image at http://localhost:<port>/."""
    _Handler.current_path = Path(current_path)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    print(f"[viz] live view: http://localhost:{port}/  (serving {current_path})")
    return srv


class GameVisualizer:
    def __init__(
        self,
        save_dir: str | Path = "logs",
        snapshot_every: int = 3,
        http_port: int | None = None,
        truck_depth: float = TRUCK_DEPTH,
        truck_width: float = TRUCK_WIDTH,
        truck_height: float = TRUCK_HEIGHT,
        resolution_m: float = 0.02,
        dpi: int = 90,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_every = max(1, snapshot_every)
        self.truck = (truck_depth, truck_width, truck_height)
        self.resolution_m = resolution_m
        self.dpi = dpi
        self.current_path = self.save_dir / _CURRENT_FILENAME

        # Per-game state
        self.game_id: str | None = None
        self.mode: str | None = None
        self.game_num: int | None = None
        self.total_games: int | None = None
        self.game_save_path: Path | None = None
        self._call_count = 0

        # Figure objects
        self.fig, (self.ax_top, self.ax_side) = plt.subplots(1, 2, figsize=(14, 5))
        self._init_axes()

        # Optional HTTP server
        self._server: socketserver.BaseServer | None = None
        if http_port is not None:
            self._server = start_http_viewer(http_port, self.current_path)

    # ---- setup ----

    def _init_axes(self) -> None:
        D, W, H = self.truck
        nx = int(round(D / self.resolution_m))
        ny = int(round(W / self.resolution_m))

        self._im = self.ax_top.imshow(
            np.zeros((ny, nx), dtype=float),
            origin="lower",
            extent=[0, D, 0, W],
            aspect="equal",
            cmap="viridis",
            vmin=0.0,
            vmax=H,
        )
        self._cbar = self.fig.colorbar(self._im, ax=self.ax_top, label="z (m)")
        self.ax_top.set_xlabel("x (m, truck depth)")
        self.ax_top.set_ylabel("y (m, truck width)")

        self.ax_side.set_xlabel("x (m)")
        self.ax_side.set_ylabel("z (m)")
        self.ax_side.set_xlim(0, D)
        self.ax_side.set_ylim(0, H + 0.1)
        self.ax_side.grid(True, alpha=0.3)
        self.fig.tight_layout()

    # ---- API ----

    def begin_game(
        self,
        game_id: str,
        mode: str,
        game_num: int | None = None,
        total_games: int | None = None,
    ) -> None:
        self.game_id = game_id
        self.mode = mode
        self.game_num = game_num
        self.total_games = total_games
        safe_gid = str(game_id).replace("/", "_")
        self.game_save_path = self.save_dir / f"{safe_gid}_live.png"
        self._call_count = 0

        # Reset heatmap
        D, _, H = self.truck
        self._im.set_data(np.zeros_like(self._im.get_array()))
        self.ax_top.set_title(self._title(boxes=0, density=0.0))
        # Clear side axis and redraw the static background
        self.ax_side.clear()
        self.ax_side.set_xlabel("x (m)")
        self.ax_side.set_ylabel("z (m)")
        self.ax_side.set_xlim(0, D)
        self.ax_side.set_ylim(0, H + 0.1)
        self.ax_side.grid(True, alpha=0.3)

        self._write_png(force=True)

    def refresh(
        self,
        sim_state: Any,  # src.sim.simulator.SimState
        box_count: int,
        density: float,
        note: str | None = None,
        force: bool = False,
    ) -> None:
        self._call_count += 1
        if not force and (self._call_count % self.snapshot_every != 0):
            return

        D, W, H = self.truck
        hm = sim_state.heightmap

        # top-down update in place (no imshow re-creation)
        self._im.set_data(hm.grid.T)
        self._im.set_clim(0.0, H)
        self.ax_top.set_title(self._title(box_count, density, note))

        # Clear and redraw the ax_side — simpler than managing line handles.
        self.ax_side.clear()
        x_vals = np.arange(hm.grid.shape[0]) * hm.resolution_m
        col_max = hm.grid.max(axis=1)
        col_mean = hm.grid.mean(axis=1)
        self.ax_side.fill_between(
            x_vals, 0, col_max, alpha=0.25, color="tab:blue", label="column max z"
        )
        self.ax_side.plot(x_vals, col_mean, color="tab:blue", label="column mean z")
        self.ax_side.axhline(H, color="red", linestyle="--", label="truck ceiling")
        self.ax_side.axvline(sim_state.max_x_reached, color="red", linestyle=":", alpha=0.6)
        self.ax_side.set_xlabel("x (m)")
        self.ax_side.set_ylabel("z (m)")
        self.ax_side.set_xlim(0, D)
        self.ax_side.set_ylim(0, H + 0.1)
        self.ax_side.set_title("Side profile (aggregated over y)")
        self.ax_side.grid(True, alpha=0.3)
        self.ax_side.legend(loc="upper right", fontsize=9)

        # Overwrite max_x line on top view too
        for line in list(self.ax_top.lines):
            line.remove()
        self.ax_top.axvline(
            sim_state.max_x_reached,
            color="red",
            linestyle="--",
            label=f"max_x = {sim_state.max_x_reached:.2f} m",
        )
        self.ax_top.legend(loc="upper right", fontsize=9)

        self._write_png()

    def end_game(self, final_density: float, termination: str) -> None:
        """Stamp the final title on the current figure and save a `_final` copy."""
        title = self._title(
            boxes=None,
            density=final_density,
            note=f"DONE: {termination}",
        )
        self.ax_top.set_title(title)
        self._write_png(force=True)
        if self.game_save_path is not None:
            final_path = self.game_save_path.with_name(
                self.game_save_path.stem + "_final.png"
            )
            try:
                self.fig.savefig(final_path, dpi=self.dpi, bbox_inches="tight")
            except Exception:
                pass

    def close(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
        plt.close(self.fig)

    # ---- internals ----

    def _title(
        self, boxes: int | None, density: float, note: str | None = None
    ) -> str:
        prefix = ""
        if self.game_num is not None and self.total_games is not None:
            prefix = f"[{self.game_num}/{self.total_games}] "
        base = f"{prefix}{self.game_id}  (mode={self.mode})\n"
        if boxes is None:
            base += f"density {density:.3f}"
        else:
            base += f"{boxes} boxes, density {density:.3f}"
        if note:
            base += f"  —  {note}"
        return base

    def _write_png(self, force: bool = False) -> None:
        self.fig.tight_layout()
        if self.game_save_path is not None:
            try:
                self.fig.savefig(self.game_save_path, dpi=self.dpi)
            except Exception:
                pass
        try:
            # Overwrite the stable "current" path used by the HTTP viewer.
            if self.game_save_path is not None and self.game_save_path.exists():
                shutil.copyfile(self.game_save_path, self.current_path)
            else:
                self.fig.savefig(self.current_path, dpi=self.dpi)
        except Exception:
            pass
