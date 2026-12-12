"""
PodClip - turn a podcast link into vertical viral clips.

  1. Downloads the video (YouTube or any site yt-dlp supports, or a local file)
  2. Transcribes it with word-level timestamps (faster-whisper, runs locally, free)
  3. Asks Claude to pick the most viral moments + B-roll ideas
  4. Renders 1080x1920 clips: face-tracked crop, colourful word-by-word
     captions, hook title, stock B-roll (Pexels), loudness-normalised audio

Usage:
  python podclip.py                      (asks you to paste a link)
  python podclip.py <link> --clips 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
OUTPUT = ROOT / "output"
BROLL_CACHE = WORK / "_broll_cache"

OUT_W, OUT_H, FPS = 1080, 1920, 30

# Caption colours (RGB hex). Active word cycles through these.
CAPTION_COLOURS = ["FFE600", "3CFF5A", "00E5FF", "FF3CAC", "FF8A00", "B47CFF"]
HOOK_BOX_COLOUR = "FF2D6F"
CAPTION_FONT = os.environ.get("PODCLIP_FONT", "Arial Black")


# --------------------------------------------------------------------------- #
# Setup helpers
# --------------------------------------------------------------------------- #
def load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    candidates = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")
        pkgs = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if pkgs.exists():
            candidates += list(pkgs.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"))
    for c in candidates:
        if c.exists():
            return str(c)
    sys.exit("ffmpeg not found. Run setup.bat (or: winget install Gyan.FFmpeg) and reopen the terminal.")


FFMPEG = ""


def log(msg: str) -> None:
    print(msg, flush=True)


def slugify(text: str, n: int = 40) -> str:
    s = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE).strip().lower()
    s = re.sub(r"[\s_-]+", "_", s)
    return (s[:n].strip("_")) or "clip"


# --------------------------------------------------------------------------- #
# 1. Download
# --------------------------------------------------------------------------- #
def download(source: str, job_dir: Path) -> tuple[Path, str]:
    local = Path(source.strip('"'))
    if local.exists():
        return local.resolve(), local.stem

    existing = list(job_dir.glob("source.*"))
    meta_file = job_dir / "meta.json"
    if existing and meta_file.exists():
        log("  (using cached download)")
        return existing[0], json.loads(meta_file.read_text(encoding="utf-8"))["title"]

    import yt_dlp

    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(job_dir / "source.%(ext)s"),
        "ffmpeg_location": str(Path(FFMPEG).parent),
        "quiet": True,
        "no_warnings": True,
        "noprogress": False,
        "noplaylist": True,
        # Optional: a cookies.txt exported from your browser, for when YouTube asks to "confirm you're not a bot"
        **({"cookiefile": os.environ["PODCLIP_COOKIES"]} if os.path.isfile(os.environ.get("PODCLIP_COOKIES", "")) else {}),
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
    title = info.get("title") or "podcast"
    meta_file.write_text(json.dumps({"title": title, "url": source}), encoding="utf-8")
    files = [p for p in job_dir.glob("source.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov")]
    if not files:
        sys.exit("Download failed - no video file produced.")
    return files[0], title


# --------------------------------------------------------------------------- #
# 2. Transcribe (word timestamps)
# --------------------------------------------------------------------------- #
def _load_cuda_libs() -> None:
    """faster-whisper (CTranslate2) needs CUDA 12 cuBLAS + cuDNN 9. Newer Colab / Linux GPU
    images ship other CUDA versions, so install the pip wheels if needed and preload them."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    import glob
    import importlib

    def have() -> bool:
        try:
            ctypes.CDLL("libcublas.so.12")
            ctypes.CDLL("libcudnn_ops.so.9")
            return True
        except OSError:
            return False

    def preload() -> None:
        libs = []
        for pkg, pattern in (("nvidia.cublas", "libcublas*.so.12"), ("nvidia.cudnn", "libcudnn*.so.9")):
            try:
                mod = importlib.import_module(pkg)
            except ImportError:
                continue
            for base in list(getattr(mod, "__path__", [])):
                libs += sorted(glob.glob(os.path.join(base, "lib", pattern)))
        # Some libraries depend on others in the list, so retry until nothing new loads.
        pending = sorted(libs, key=lambda p: ("Lt" not in p, "cudnn.so" not in p, p))
        while pending:
            failed = []
            for lib in pending:
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    failed.append(lib)
            if len(failed) == len(pending):
                break
            pending = failed

    if have():
        return
    preload()
    if have():
        return
    log("  installing CUDA 12 libraries for the GPU (one time, about 1 minute)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], check=False)
    importlib.invalidate_caches()
    preload()


def transcribe(video: Path, job_dir: Path, model_size: str) -> dict:
    cache = job_dir / f"transcript_{model_size}.json"
    if cache.exists():
        log("  (using cached transcript)")
        return json.loads(cache.read_text(encoding="utf-8"))

    audio = job_dir / "audio.wav"
    if not audio.exists():
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(video),
                        "-vn", "-ac", "1", "-ar", "16000", str(audio)], check=True)

    from faster_whisper import WhisperModel
    try:
        import ctranslate2
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False
    import wave
    import numpy as np
    # Pass raw samples (not a path) so faster-whisper doesn't depend on PyAV's file reader.
    with wave.open(str(audio), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    samples = pcm.astype(np.float32) / 32768.0

    def run(device: str, ctype: str):
        log(f"  whisper model '{model_size}' on {device} (first run downloads the model)")
        model = WhisperModel(model_size, device=device, compute_type=ctype)
        segments, info = model.transcribe(samples, word_timestamps=True, vad_filter=True)
        segs, words = [], []
        for seg in segments:
            segs.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()})
            for w in seg.words or []:
                t = w.word.strip()
                if t:
                    words.append({"start": round(w.start, 3), "end": round(w.end, 3), "word": t})
            print(f"\r  transcribed {seg.end/60:6.1f} / {info.duration/60:.1f} min", end="", flush=True)
        print()
        return info, segs, words

    if has_cuda:
        _load_cuda_libs()
        try:
            info, segs, words = run("cuda", "float16")
        except Exception as e:  # e.g. missing cuDNN libraries - fall back to CPU
            log(f"\n  GPU transcription failed ({e}); using CPU instead")
            info, segs, words = run("cpu", "int8")
    else:
        info, segs, words = run("cpu", "int8")
    data = {"language": info.language, "duration": info.duration, "segments": segs, "words": words}
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


# --------------------------------------------------------------------------- #
# 3. Find viral moments with Claude
# --------------------------------------------------------------------------- #
def pick_moments(transcript: dict, title: str, n_clips: int, min_len: int, max_len: int, job_dir: Path) -> list[dict]:
    cache = job_dir / f"plan_{n_clips}_{min_len}_{max_len}.json"
    if cache.exists():
        log("  (using cached clip plan - delete it to ask Claude again)")
        return json.loads(cache.read_text(encoding="utf-8"))

    from pydantic import BaseModel

    class BRoll(BaseModel):
        start: float
        end: float
        search_query: str

    class Clip(BaseModel):
        title: str
        hook: str
        start: float
        end: float
        viral_score: int
        why_viral: str
        description: str
        hashtags: list[str]
        broll: list[BRoll]

    class ClipPlan(BaseModel):
        clips: list[Clip]

    lines = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in transcript["segments"])

    system = (
        "You are a top short-form video editor who has produced thousands of viral TikToks, "
        "Reels and YouTube Shorts from long podcasts. You know what makes people stop scrolling."
    )
    prompt = f"""Podcast title: {title}
Duration: {transcript['duration']/60:.1f} minutes. Language: {transcript['language']}.

Below is the full transcript. Each line is [start-end seconds] text.

<transcript>
{lines}
</transcript>

Pick the {n_clips} moments most likely to go viral as standalone vertical shorts.

What to look for:
- A strong hook in the first 2-3 seconds (a bold claim, surprising fact, question, conflict, confession, punchline setup).
- Self-contained: a stranger who never saw the podcast understands it. Don't start mid-thought (no leading "and", "so", "but that's why" unless it works as a hook).
- A payoff: the clip ends on a punchline, conclusion, or strong line - never mid-sentence.
- Emotion: funny, controversial, inspiring, shocking, relatable, or genuinely useful advice.
- Each clip {min_len}-{max_len} seconds long. Clips must not overlap. Rank best first.

Use the exact timestamps from the transcript lines for start and end.

For each clip also give:
- title: punchy, under 60 characters, for the upload.
- hook: on-screen text shown at the top for the first 3 seconds, max 7 words, curiosity-driving (not a copy of the first sentence).
- viral_score: 1-100.
- why_viral: one sentence.
- description: a 1-2 sentence upload caption.
- hashtags: 4-6 relevant hashtags without the # sign.
- broll: 1-3 B-roll cutaways. Choose moments where the speaker mentions something concrete and visual
  (money, a city, the gym, a car, food, a phone, the ocean...). start/end are ABSOLUTE seconds in the podcast,
  inside the clip, each 2-4 seconds long, not in the first 3 seconds of the clip, not overlapping.
  search_query: 1-3 plain English words that will find good stock footage (e.g. "counting money", "city night", "running").
  If nothing in the clip is visual, return an empty list."""

    engine = os.environ.get("PODCLIP_ENGINE", "auto").lower()
    cli = find_claude_cli()
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if engine == "api" or (engine == "auto" and not cli and has_key):
        clips = _ask_api(system, prompt, ClipPlan)
    elif cli:
        clips = _ask_subscription(cli, system, prompt, ClipPlan)
    else:
        sys.exit("Claude Code isn't installed, so PodClip can't use your Claude subscription. "
                 "Run setup.bat (it installs it), then sign in once by typing  claude  in a terminal. "
                 "Or add a Claude API key under 'API keys'.")
    cache.write_text(json.dumps(clips, indent=2, ensure_ascii=False), encoding="utf-8")
    return clips


def find_claude_cli() -> str | None:
    exe = shutil.which("claude")
    if exe:
        return exe
    home = Path.home()
    for c in [home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude",
              Path(os.environ.get("APPDATA", "")) / "npm" / "claude.cmd"]:
        if c.exists():
            return str(c)
    return None


def _extract_json(text: str) -> dict:
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        i, j = text.find("{"), text.rfind("}")
        if i == -1 or j == -1:
            raise ValueError("no JSON object in reply")
        text = text[i:j + 1]
    return json.loads(text)


def _ask_subscription(cli: str, system: str, prompt: str, ClipPlan) -> list[dict]:
    """Uses your Claude Pro/Max subscription through Claude Code's headless mode (no API key)."""
    log("  asking Claude (your subscription, via Claude Code) to find the viral moments...")
    schema = json.dumps(ClipPlan.model_json_schema())
    instructions = (system + "\n\nThe podcast transcript and the task are given on standard input. "
                    "Do not use any tools. Reply with ONLY a JSON object matching this JSON schema, no other text:\n"
                    + schema)
    cmd = [cli, "-p", instructions, "--output-format", "json",
           "--model", os.environ.get("PODCLIP_MODEL", "opus"), "--tools", ""]
    env = dict(os.environ)
    # Make sure Claude Code signs in with the subscription, not an API key that may be in .env
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    last_err = ""
    for attempt in range(2):
        try:
            res = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", env=env, cwd=str(WORK), timeout=900)
        except subprocess.TimeoutExpired:
            last_err = "Claude Code took too long to answer."
            continue
        out = (res.stdout or "").strip()
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            msg = (out or res.stderr or "").strip()
            if re.search(r"log ?in|logged|authenticat|/login", msg, re.I):
                sys.exit("Claude isn't signed in yet. Click 'Connect Claude' (top right), then 'Sign in', and log in with your Claude account. Then try again.")
            last_err = msg[-400:] or f"Claude Code exited with code {res.returncode}"
            continue
        reply = str(data.get("result", ""))
        if data.get("is_error"):
            if re.search(r"log ?in|authenticat|/login", reply, re.I):
                sys.exit("Claude isn't signed in yet. Click 'Connect Claude' (top right), then 'Sign in', and log in with your Claude account. Then try again.")
            if re.search(r"limit|usage", reply, re.I):
                sys.exit(f"Your Claude plan's usage limit was reached: {reply[:200]}")
            last_err = reply[:400]
            continue
        try:
            plan = ClipPlan.model_validate(_extract_json(reply))
        except Exception as e:
            last_err = f"Claude's reply wasn't valid clip JSON ({e})"
            log(f"  {last_err} - retrying")
            continue
        log("  done (counted against your Claude plan's usage, no API credits used)")
        return [c.model_dump() for c in plan.clips]
    sys.exit(f"Couldn't get a clip plan from Claude Code: {last_err}")


def _ask_api(system: str, prompt: str, ClipPlan) -> list[dict]:
    import anthropic
    client = anthropic.Anthropic()
    log("  asking Claude (API key) to find the viral moments...")
    kwargs = dict(
        model="claude-opus-5-5",
        max_tokens=16000,
        output_config={"effort": "high"},
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=ClipPlan,
    )
    try:
        try:
            # Server-side fallback: if the request is ever declined, the API re-runs it on a fallback model.
            resp = client.messages.parse(
                **kwargs,
                extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                extra_body={"fallbacks": "default"},
            )
        except anthropic.BadRequestError as e:
            if "credit balance" in str(e.message).lower():
                raise
            log(f"  (fallback option rejected, retrying without it: {e.message})")
            resp = client.messages.parse(**kwargs)
    except TypeError as e:
        if "authentication" in str(e).lower():
            sys.exit("No Claude API key found. Add your key under 'API keys' (or in the .env file).")
        raise
    except anthropic.AuthenticationError:
        sys.exit("Your Claude API key was rejected. Check it under 'API keys'.")
    except anthropic.PermissionDeniedError:
        sys.exit("Your Claude API key doesn't have access to this model.")
    except anthropic.RateLimitError:
        sys.exit("Claude API rate limit hit. Wait a minute and try again.")
    except anthropic.BadRequestError as e:
        if "credit balance" in str(e.message).lower():
            sys.exit("Your Claude API account is out of credits. Add credits at console.anthropic.com.")
        sys.exit(f"Claude API error: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Couldn't reach the Claude API. Check your internet connection.")

    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        sys.exit(f"Claude did not return a clip plan (stop_reason={resp.stop_reason}).")
    u = resp.usage
    cost = u.input_tokens * 4 / 1e6 + u.output_tokens * 20 / 1e6
    log(f"  Claude used {u.input_tokens:,} input + {u.output_tokens:,} output tokens (~${cost:.2f})")

    return [c.model_dump() for c in resp.parsed_output.clips]




def snap_to_words(clip: dict, words: list[dict], duration: float, max_len: int) -> tuple[float, float, list[dict]]:
    s, e = float(clip["start"]), float(clip["end"])
    if e - s > max_len + 15:
        e = s + max_len
    inside = [w for w in words if w["start"] >= s - 0.4 and w["end"] <= e + 0.6]
    if not inside:
        return s, e, []
    start = max(0.0, inside[0]["start"] - 0.15)
    end = min(duration, inside[-1]["end"] + 0.4)
    return start, end, inside


# --------------------------------------------------------------------------- #
# 4a. Face tracking -> crop keyframes
# --------------------------------------------------------------------------- #
def face_track(video: Path, start: float, dur: float) -> tuple[int, int, list[tuple[float, float]]]:
    """Returns (src_w, src_h, [(t, center_x_norm), ...]) with camera-cut-style holds."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = max(1, int(round(fps * 0.5)))  # sample every 0.5s
    total = int(dur * fps)
    samples: list[tuple[float, float | None]] = []
    scale = 480 / max(w, 1)
    for i in range(total):
        if i % step:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (int(w * scale), int(h * scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(int(30), int(30)))
        cx = None
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            cx = (x + fw / 2) / small.shape[1]
        samples.append((i / fps, cx))
    cap.release()

    # fill gaps
    known = [c for _, c in samples if c is not None]
    fill = sorted(known)[len(known) // 2] if known else 0.5
    vals, last = [], None
    for t, c in samples:
        last = c if c is not None else (last if last is not None else fill)
        vals.append((t, last))
    # median smooth (window 5)
    sm = []
    for i, (t, _) in enumerate(vals):
        win = sorted(v for _, v in vals[max(0, i - 2): i + 3])
        sm.append((t, win[len(win) // 2]))
    # hold position, jump only on a sustained shift (like a camera cut)
    keys: list[tuple[float, float]] = []
    cur = sm[0][1] if sm else 0.5
    keys.append((0.0, cur))
    pending = 0
    for t, v in sm[1:]:
        if abs(v - cur) > 0.08:
            pending += 1
            if pending >= 2:
                cur = v
                keys.append((t, cur))
                pending = 0
        else:
            pending = 0
    return w, h, keys


def crop_filter(src_w: int, src_h: int, keys: list[tuple[float, float]]) -> str:
    target = OUT_W / OUT_H
    if src_w / src_h <= target + 0.01:  # already vertical-ish: scale and pad
        return (f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease,"
                f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1")
    cw = int(src_h * target) // 2 * 2

    def px(c: float) -> int:
        return int(min(max(c * src_w - cw / 2, 0), src_w - cw))

    expr = str(px(keys[-1][1]))
    for i in range(len(keys) - 1, 0, -1):
        expr = f"if(lt(t\\,{keys[i][0]:.2f})\\,{px(keys[i-1][1])}\\,{expr})"
    return f"crop={cw}:{src_h}:{expr}:0,scale={OUT_W}:{OUT_H},setsar=1"


# --------------------------------------------------------------------------- #
# 4b. Captions (ASS, word-by-word karaoke pop)
# --------------------------------------------------------------------------- #
def ass_colour(rgb: str) -> str:
    r, g, b = rgb[0:2], rgb[2:4], rgb[4:6]
    return f"&H00{b}{g}{r}".upper()


def ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def clean_word(w: str) -> str:
    return w.replace("{", "").replace("}", "").replace("\\", "").upper()


def group_words(words: list[dict], max_words: int = 3) -> list[list[dict]]:
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > 0.6):
            groups.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?,;:]$", w["word"]) and len(cur) >= 1:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def build_ass(words: list[dict], clip_start: float, clip_dur: float, hook: str) -> str:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{CAPTION_FONT},96,&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,7,4,2,60,60,560,1
Style: Hook,{CAPTION_FONT},68,&H00FFFFFF,&H00FFFFFF,{ass_colour(HOOK_BOX_COLOUR)},&H00000000,-1,0,0,0,100,100,0,0,3,18,0,8,90,90,230,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    if hook:
        events.append(f"Dialogue: 1,{ass_time(0.05)},{ass_time(min(3.5, clip_dur))},Hook,,0,0,0,,"
                      f"{{\\fad(150,300)\\fscx85\\fscy85\\t(0,180,\\fscx100\\fscy100)}}{clean_word(hook)}")

    groups = group_words(words)
    for gi, g in enumerate(groups):
        colour = ass_colour(CAPTION_COLOURS[gi % len(CAPTION_COLOURS)])
        next_start = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else g[-1]["end"] + 0.5
        g_end = min(next_start, g[-1]["end"] + 0.35)
        for wi, w in enumerate(g):
            t0 = w["start"] - clip_start
            t1 = (g[wi + 1]["start"] if wi + 1 < len(g) else g_end) - clip_start
            if t1 <= 0 or t0 >= clip_dur:
                continue
            parts = []
            for wj, other in enumerate(g):
                txt = clean_word(other["word"])
                if wj == wi:
                    parts.append(f"{{\\c{colour}\\fscx112\\fscy112}}{txt}{{\\r}}")
                else:
                    parts.append(txt)
            pop = "{\\fscx88\\fscy88\\t(0,90,\\fscx100\\fscy100)}" if wi == 0 else ""
            events.append(f"Dialogue: 0,{ass_time(t0)},{ass_time(min(t1, clip_dur))},Cap,,0,0,0,,{pop}{' '.join(parts)}")
    return header + "\n".join(events) + "\n"


# --------------------------------------------------------------------------- #
# 4c. B-roll from Pexels
# --------------------------------------------------------------------------- #
def _download(url: str, dest: Path) -> bool:
    import requests
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        with requests.get(url, stream=True, timeout=60) as d:
            d.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in d.iter_content(1 << 16):
                    fh.write(chunk)
        return True
    except Exception as e:
        log(f"    b-roll download failed: {e}")
        dest.unlink(missing_ok=True)
        return False


def _pixabay(query: str, key: str, used: set[str]) -> Path | None:
    import requests
    try:
        r = requests.get("https://pixabay.com/api/videos/",
                         params={"key": key, "q": query[:100], "per_page": 10, "safesearch": "true"}, timeout=20)
        r.raise_for_status()
        hits = r.json().get("hits", [])
    except Exception as e:
        log(f"    pixabay search failed for '{query}': {e}")
        return None
    # prefer short stock clips: we only use a few seconds, and long ones are huge downloads
    hits.sort(key=lambda h: (h.get("duration") or 0) > 25)
    for h in hits:
        vid = f"pixabay_{h.get('id')}"
        if vid in used:
            continue
        variants = [v for v in (h.get("videos") or {}).values() if isinstance(v, dict) and v.get("url")]
        good = [v for v in variants if (v.get("height") or 0) >= 720]
        if not good:
            continue
        # prefer ~1080p, portrait if available (it gets cropped to 9:16 anyway)
        best = min(good, key=lambda v: (abs((v.get("height") or 0) - 1080), (v.get("width") or 0) > (v.get("height") or 0)))
        dest = BROLL_CACHE / f"{vid}.mp4"
        if _download(best["url"], dest):
            used.add(vid)
            return dest
    return None


def _pexels(query: str, key: str, used: set[str]) -> Path | None:
    import requests
    try:
        r = requests.get("https://api.pexels.com/videos/search",
                         params={"query": query, "orientation": "portrait", "per_page": 8, "size": "medium"},
                         headers={"Authorization": key}, timeout=20)
        r.raise_for_status()
        videos = r.json().get("videos", [])
    except Exception as e:
        log(f"    pexels search failed for '{query}': {e}")
        return None
    for v in videos:
        vid = f"pexels_{v['id']}"
        if vid in used:
            continue
        files = [f for f in v.get("video_files", [])
                 if f.get("file_type") == "video/mp4" and (f.get("height") or 0) >= 960]
        if not files:
            continue
        best = min(files, key=lambda f: abs((f.get("height") or 0) - 1920))
        dest = BROLL_CACHE / f"{vid}.mp4"
        if _download(best["link"], dest):
            used.add(vid)
            return dest
    return None


def broll_enabled() -> bool:
    return bool(os.environ.get("PIXABAY_API_KEY") or os.environ.get("PEXELS_API_KEY"))


def fetch_broll(query: str, used: set[str]) -> Path | None:
    """Search Pixabay first, then Pexels, for whichever keys are set."""
    BROLL_CACHE.mkdir(parents=True, exist_ok=True)
    if key := os.environ.get("PIXABAY_API_KEY"):
        if path := _pixabay(query, key, used):
            return path
    if key := os.environ.get("PEXELS_API_KEY"):
        if path := _pexels(query, key, used):
            return path
    return None


def plan_broll(clip: dict, start: float, dur: float, used: set[str]) -> list[tuple[float, float, Path, str]]:
    out = []
    last_end = 3.0
    for b in sorted(clip.get("broll", []), key=lambda x: x["start"])[:3]:
        a = max(float(b["start"]) - start, last_end)
        e = min(float(b["end"]) - start, a + 4.0, dur - 1.0)
        if e - a < 1.5:
            continue
        log(f"    downloading b-roll: {b['search_query']}")
        path = fetch_broll(b["search_query"], used)
        if path:
            out.append((a, e, path, b["search_query"]))
            last_end = e + 1.5
    return out


# --------------------------------------------------------------------------- #
# 4d. Render
# --------------------------------------------------------------------------- #
def render_clip(video: Path, start: float, dur: float, vf_crop: str, ass_path: Path,
                broll: list[tuple[float, float, Path, str]], out_file: Path) -> None:
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-stats",
           "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video)]
    for a, e, path, _ in broll:
        cmd += ["-stream_loop", "-1", "-t", f"{e - a + 0.2:.2f}", "-i", str(path)]

    fc = [f"[0:v]{vf_crop},fps={FPS}[v0]"]
    last = "v0"
    for i, (a, e, _, _) in enumerate(broll, start=1):
        fc.append(f"[{i}:v]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
                  f"crop={OUT_W}:{OUT_H},setsar=1,fps={FPS},"
                  f"setpts=PTS-STARTPTS+{a:.3f}/TB[b{i}]")
        fc.append(f"[{last}][b{i}]overlay=0:0:enable='between(t,{a:.3f},{e:.3f})':eof_action=pass[o{i}]")
        last = f"o{i}"
    fc.append(f"[{last}]ass={ass_path.name}[vout]")
    fc.append("[0:a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]")

    cmd += ["-filter_complex", ";".join(fc), "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_file)]
    # Run ffmpeg from a short temp folder holding the captions file: this keeps the .ass path free of
    # drive-letter colons (which break ffmpeg filter syntax) and avoids Windows' 260-char working-dir limit.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="podclip_") as tmp:
        shutil.copy(ass_path, Path(tmp) / ass_path.name)
        subprocess.run(cmd, check=True, cwd=tmp)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    global FFMPEG
    load_env()
    ap = argparse.ArgumentParser(description="Clip viral moments from a podcast into vertical shorts.")
    ap.add_argument("link", nargs="?", help="Podcast URL (YouTube etc.) or path to a local video")
    ap.add_argument("--clips", type=int, default=8, help="How many clips to make (default 8)")
    ap.add_argument("--min", type=int, default=30, dest="min_len", help="Min clip length in seconds (default 30)")
    ap.add_argument("--max", type=int, default=75, dest="max_len", help="Max clip length in seconds (default 75)")
    ap.add_argument("--whisper", default="small",
                    help="Whisper model: tiny, base, small, medium, large-v3 (bigger = slower, more accurate)")
    ap.add_argument("--no-broll", action="store_true", help="Skip B-roll")
    args = ap.parse_args()

    link = args.link or input("Paste podcast link (or video file path): ").strip()
    if not link:
        sys.exit("No link given.")
    if args.no_broll:
        os.environ.pop("PEXELS_API_KEY", None)
        os.environ.pop("PIXABAY_API_KEY", None)
    elif not broll_enabled():
        log("Note: no Pixabay key set - clips will be made without B-roll.")

    FFMPEG = find_ffmpeg()
    job_id = slugify(re.sub(r"^https?://(www\.)?", "", link), 60)
    job_dir = WORK / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    log("[1/4] Downloading video...")
    video, title = download(link, job_dir)
    log(f"  {title}")

    log("[2/4] Transcribing...")
    transcript = transcribe(video, job_dir, args.whisper)
    if not transcript["words"]:
        sys.exit("No speech found in the video.")

    log("[3/4] Finding viral moments...")
    clips = pick_moments(transcript, title, args.clips, args.min_len, args.max_len, job_dir)

    log(f"[4/4] Rendering {len(clips)} clips...")
    out_dir = OUTPUT / slugify(title, 50)
    out_dir.mkdir(parents=True, exist_ok=True)
    used_broll: set[str] = set()
    report = [f"# {title}\n", f"Source: {link}\n"]
    manifest = {"title": title, "source": link, "clips": []}
    log(f"OUTDIR: {out_dir}")

    for n, clip in enumerate(clips, start=1):
        start, end, words = snap_to_words(clip, transcript["words"], transcript["duration"], args.max_len)
        dur = end - start
        name = f"{n:02d}_{slugify(clip['title'])}"
        log(f"\n  Clip {n}/{len(clips)}: {clip['title']}  ({dur:.0f}s, score {clip['viral_score']})")
        cdir = job_dir / "clips" / name
        cdir.mkdir(parents=True, exist_ok=True)

        log("    tracking faces...")
        sw, sh, keys = face_track(video, start, dur)
        vf = crop_filter(sw, sh, keys)

        ass_path = cdir / "captions.ass"
        ass_path.write_text(build_ass(words, start, dur, clip.get("hook", "")), encoding="utf-8")

        broll = plan_broll(clip, start, dur, used_broll)
        if broll:
            log("    b-roll: " + ", ".join(f"{q} @{a:.0f}s" for a, _, _, q in broll))

        out_file = out_dir / f"{name}.mp4"
        log("    rendering...")
        try:
            render_clip(video, start, dur, vf, ass_path, broll, out_file)
        except subprocess.CalledProcessError:
            log("    render failed, retrying without b-roll")
            render_clip(video, start, dur, vf, ass_path, [], out_file)
        log(f"    saved {out_file}")

        manifest["clips"].append({
            "file": out_file.name, "title": clip["title"], "hook": clip.get("hook", ""),
            "description": clip["description"], "hashtags": clip["hashtags"],
            "score": clip["viral_score"], "why": clip["why_viral"],
            "start": round(start, 1), "duration": round(dur, 1),
        })
        (out_dir / "clips.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        mm, ss = divmod(int(start), 60)
        report += [
            f"\n## {n}. {clip['title']}",
            f"- File: `{out_file.name}`",
            f"- From {mm}:{ss:02d} in the podcast, {dur:.0f}s long, viral score {clip['viral_score']}/100",
            f"- Why: {clip['why_viral']}",
            f"- Caption: {clip['description']}",
            f"- Hashtags: {' '.join('#' + h.lstrip('#') for h in clip['hashtags'])}",
        ]

    (out_dir / "clips.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    log(f"\nDone! {len(clips)} clips + titles/captions in:\n  {out_dir}")


if __name__ == "__main__":
    main()
