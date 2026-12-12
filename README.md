# PodClip — podcast link in, viral vertical shorts out

Paste a podcast link → PodClip downloads it, transcribes it, has Claude pick the
most viral moments, and renders 1080×1920 clips with:

- **Face-tracked vertical crop** (follows the speaker, jumps on camera cuts)
- **Colourful word-by-word captions** (active word pops in yellow / green / cyan / pink / orange)
- **Hook title** box at the top for the first 3 seconds
- **B-roll cutaways** from Pixabay stock footage where the speaker mentions something visual
- Loudness-normalised audio (-14 LUFS, the level TikTok/Reels/Shorts use)
- A `clips.md` with a title, upload caption, hashtags and viral score for every clip

## What you need

- Windows 10/11
- Python 3.10 or newer from python.org (tick **"Add python.exe to PATH"** during install)
- A Claude Pro or Max subscription (or a Claude API key)
- Optional, for B-roll: a free Pixabay account

## One-time setup

1. Double-click **setup.bat** (installs Python packages, ffmpeg and Claude Code).
2. Double-click **run.bat**, click **Connect Claude** → **Sign in**, and sign in with your Claude account
   in the window that opens. PodClip then uses your Claude Pro/Max subscription — no API credits.
3. For B-roll: paste a free Pixabay key (sign up at pixabay.com, key is on pixabay.com/api/docs) in the same window.

## Every time

Double-click **run.bat** — PodClip Studio opens in your browser (http://localhost:8765).
Paste the link, pick how many clips (5–10), length, caption accuracy and B-roll, and hit **Create clips**.
You can watch the progress live, then play, download and copy captions for each clip right on the page.
You can also paste your API keys there (the **API keys** button, top right).

Keep the black run.bat window open while it works — closing it stops PodClip.
Finished clips also land in `output\<podcast title>\`.

Prefer the terminal? `run_cli.bat`, or:

```
python podclip.py "https://www.youtube.com/watch?v=..." --clips 10
python podclip.py "C:\Videos\episode.mp4" --clips 6 --min 25 --max 60
```

Options: `--clips N`, `--min`/`--max` clip seconds (default 30–75), `--whisper tiny|base|small|medium|large-v3`, `--no-broll`.

## Run it in the cloud instead (Google Colab, free)

Uses Google's computers and internet: nothing big downloads to your PC except the finished clips
(or save them straight to Google Drive).

1. Double-click **setup_token.bat** on your PC and copy the Claude token it prints.
2. Open the notebook: [**Open in Colab**](https://colab.research.google.com/github/sadewsandeepastrox-ops/podclip/blob/main/podclip_colab.ipynb).
   The repo is private, so Colab asks to connect your GitHub account the first time (tick *Include private repos*).
   Or in Colab: **File → Upload notebook** and pick `podclip_colab.ipynb` from this folder.
3. Follow the steps at the top of the notebook: add your token (and Pixabay key) with the 🔑 icon,
   switch to a **T4 GPU**, then run cells 1 → 2 → 3.

Notes: YouTube sometimes blocks cloud servers; the notebook has an optional cookies step for that.
Free Colab sessions end after a few hours of use or when idle.

## Cost & speed

- Claude reads the whole transcript once per podcast. With your subscription this counts toward your
  plan's usage limits (a long podcast is a big message). With an API key instead it's ~$0.10–$0.40.
- Transcription runs on your PC for free. On a CPU, a 1-hour podcast takes ~10–25 min with
  the default `small` model (`--whisper base` is faster, `medium` is more accurate).
  It's cached, so re-running the same link skips download + transcription.
- Delete `work\<job>\plan_*.json` to make Claude pick fresh moments.

Only clip content you have the rights to use.
