"""
PodClip Studio - local web interface for podclip.py.

Run:  python app.py      (opens http://localhost:8765 in your browser)
Only listens on this computer (127.0.0.1).
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from podclip import find_claude_cli  # noqa: E402
OUTPUT = ROOT / "output"
ENV_FILE = ROOT / ".env"
PORT = int(os.environ.get("PODCLIP_PORT", "8765"))

STAGES = ["Download", "Transcribe", "Find moments", "Render"]


class Job:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.reset()

    def reset(self) -> None:
        self.running = False
        self.done = False
        self.error = ""
        self.stage = 0
        self.progress = 0.0
        self.detail = ""
        self.log: list[str] = []
        self.out_dir = ""
        self.clip_n = 0
        self.clip_total = 0
        self.started = 0.0

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "running": self.running, "done": self.done, "error": self.error,
                "stage": self.stage, "stages": STAGES, "progress": round(self.progress, 1),
                "detail": self.detail, "log": self.log[-60:],
                "project": Path(self.out_dir).name if self.out_dir else "",
                "clip_n": self.clip_n, "clip_total": self.clip_total,
                "elapsed": int(time.time() - self.started) if self.started else 0,
            }

    def handle_line(self, line: str) -> None:
        line = line.rstrip()
        if not line.strip():
            return
        with self.lock:
            m = re.match(r"\[(\d)/4\]\s*(.*)", line)
            if m:
                self.stage = int(m.group(1))
                self.progress = {1: 2, 2: 10, 3: 45, 4: 55}[self.stage]
                self.detail = m.group(2)
                rm = re.search(r"Rendering (\d+) clips", line)
                if rm:
                    self.clip_total = int(rm.group(1))
            elif (tm := re.search(r"transcribed\s+([\d.]+)\s*/\s*([\d.]+) min", line)):
                done, total = float(tm.group(1)), max(float(tm.group(2)), 0.01)
                self.progress = 10 + 35 * min(done / total, 1)
                self.detail = f"Transcribing... {done:.0f} of {total:.0f} min"
                # replace previous transcribe line instead of spamming the log
                if self.log and "transcribed" in self.log[-1]:
                    self.log[-1] = line.strip()
                    return
            elif (cm := re.search(r"Clip (\d+)/(\d+): (.*)", line)):
                self.clip_n, self.clip_total = int(cm.group(1)), int(cm.group(2))
                self.progress = 55 + 45 * (self.clip_n - 1) / self.clip_total
                self.detail = f"Rendering clip {self.clip_n} of {self.clip_total}"
            elif line.lstrip().startswith("frame="):
                # ffmpeg progress: keep only the latest line
                if self.log and self.log[-1].startswith("frame="):
                    self.log[-1] = line.strip()
                else:
                    self.log.append(line.strip())
                return
            elif line.startswith("OUTDIR:"):
                self.out_dir = line.split(":", 1)[1].strip()
                return
            elif "saved" in line and self.clip_total:
                self.progress = 55 + 45 * self.clip_n / self.clip_total
            elif "asking Claude" in line:
                self.detail = "Claude is reading the transcript..."
            self.log.append(line.strip())

    def start(self, args: list[str]) -> bool:
        with self.lock:
            if self.running:
                return False
        self.reset()
        self.running = True
        self.started = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "podclip.py"), *args],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=env, creationflags=flags,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return True

    def _pump(self) -> None:
        assert self.proc and self.proc.stdout
        buf = b""
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch in (b"\n", b"\r"):
                self.handle_line(buf.decode("utf-8", "replace"))
                buf = b""
            else:
                buf += ch
        if buf:
            self.handle_line(buf.decode("utf-8", "replace"))
        code = self.proc.wait()
        with self.lock:
            self.running = False
            if code == 0:
                self.done, self.progress, self.detail = True, 100.0, "All clips are ready"
            elif not self.error:
                tail = [l for l in self.log if l and not l.startswith("  ")][-1:] or self.log[-1:]
                self.error = tail[0] if tail else f"Stopped (exit code {code})"

    def cancel(self) -> None:
        if self.proc and self.running:
            self.error = "Cancelled"
            self.proc.kill()


JOB = Job()


# --------------------------------------------------------------------------- #
def read_env() -> dict:
    vals = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def write_env(updates: dict) -> None:
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    seen = set()
    for i, line in enumerate(lines):
        if "=" in line and not line.strip().startswith("#"):
            k = line.split("=", 1)[0].strip()
            if k in updates:
                lines[i] = f"{k}={updates[k]}"
                seen.add(k)
    for k, v in updates.items():
        if k not in seen:
            lines.append(f"{k}={v}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mask(v: str) -> str:
    return (v[:7] + "…" + v[-4:]) if len(v) > 14 else ("set" if v else "")


def library() -> list[dict]:
    projects = []
    if OUTPUT.exists():
        for d in OUTPUT.iterdir():
            mf = d / "clips.json"
            if d.is_dir() and mf.exists():
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                data["project"] = d.name
                data["mtime"] = mf.stat().st_mtime
                data["clips"] = [c for c in data.get("clips", []) if (d / c["file"]).exists()]
                projects.append(data)
    projects.sort(key=lambda p: p["mtime"], reverse=True)
    return projects


# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # keep the console quiet
        pass

    def _json(self, obj, code=200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = (ROOT / "ui.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            self._json(JOB.snapshot())
        elif path == "/api/library":
            self._json(library())
        elif path == "/api/settings":
            env = read_env()
            self._json({"anthropic": mask(env.get("ANTHROPIC_API_KEY", "")),
                        "pexels": mask(env.get("PEXELS_API_KEY", "")),
                        "pixabay": mask(env.get("PIXABAY_API_KEY", "")),
                        "subscription": bool(find_claude_cli())})
        elif path.startswith("/files/"):
            self._serve_file(unquote(path[len("/files/"):]))
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        data = self._body()
        if path == "/api/start":
            link = str(data.get("link", "")).strip()
            if not link:
                return self._json({"ok": False, "error": "Paste a podcast link first."}, 400)
            clips = max(1, min(int(data.get("clips", 8)), 15))
            lo, hi = {"short": (20, 40), "medium": (30, 75), "long": (60, 120)}.get(
                data.get("length", "medium"), (30, 75))
            args = [link, "--clips", str(clips), "--min", str(lo), "--max", str(hi),
                    "--whisper", str(data.get("whisper", "small"))]
            if not data.get("broll", True):
                args.append("--no-broll")
            ok = JOB.start(args)
            self._json({"ok": ok, "error": "" if ok else "A job is already running."})
        elif path == "/api/cancel":
            JOB.cancel()
            self._json({"ok": True})
        elif path == "/api/settings":
            updates = {}
            if data.get("anthropic"):
                updates["ANTHROPIC_API_KEY"] = str(data["anthropic"]).strip()
            if data.get("pixabay"):
                updates["PIXABAY_API_KEY"] = str(data["pixabay"]).strip()
            if data.get("pexels"):
                updates["PEXELS_API_KEY"] = str(data["pexels"]).strip()
            if updates:
                write_env(updates)
            self._json({"ok": True})
        elif path == "/api/claude-login":
            cli = find_claude_cli()
            if not cli or os.name != "nt":
                return self._json({"ok": False, "error": "Claude Code isn't installed yet - run setup.bat first."})
            # Opens a terminal running Claude Code; on first run it asks you to sign in with your Claude account.
            subprocess.Popen(["cmd", "/c", "start", "Claude sign-in", "cmd", "/k", cli, "auth", "login", "--claudeai"], cwd=str(ROOT))
            self._json({"ok": True})
        elif path == "/api/open":
            proj = OUTPUT / Path(str(data.get("project", ""))).name
            if proj.is_dir() and os.name == "nt":
                os.startfile(proj)  # type: ignore[attr-defined]
            self._json({"ok": True})
        else:
            self.send_error(404)

    def _serve_file(self, rel: str) -> None:
        target = (OUTPUT / rel).resolve()
        if OUTPUT.resolve() not in target.parents or not target.is_file():
            return self.send_error(404)
        size = target.stat().st_size
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else end
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if "download" in (urlparse(self.path).query or ""):
            self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
        self.end_headers()
        with open(target, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining > 0:
                    chunk = f.read(min(1 << 16, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"PodClip Studio running at {url}  (close this window to stop)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
