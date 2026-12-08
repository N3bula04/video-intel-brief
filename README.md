# Video Intel Brief

Video Intel Brief (`vib`) is a **personal portfolio project** by
[N3bula04](https://github.com/N3bula04), built to practise video and audio
analysis in Python. It is not a product, it is not audited, and it is offered
as-is under the MIT licence.

Give it a **public video URL or a local video file**. It produces a brief:

- a **transcript** (faster-whisper, with an English translation pass for other languages)
- **on-screen text** read from sampled frames (RapidOCR), such as name captions and lower thirds
- **speakers** (voice clustering) with speaking time and excerpts
- **named people, each with the evidence for the name** (a caption, a self-introduction or the post's own metadata, with a timestamp and quote)
- links from a voice to a face in the video, only where on-screen timing supports it
- a **summary brief**: topic, overview, timestamped key points and entities

Open `brief.html` in a browser; `brief.json` and `brief.md` are also written.

## Measured results & limits

I tested on public videos that were labelled by hand before I changed any code
and then left alone. On a held-out set of **6 videos the code had never seen**:

| Measure | Held-out result |
|---|---|
| Name precision (names reported that were right) | 80% |
| Name recall (real names it found) | 30.8% |
| Role accuracy | 100% |
| Speaker-count error (average miss, in speakers) | 0.17 |
| Voice-to-face link precision | 100% |
| Voice-to-face link coverage | 30.8% |

The sample is small (six videos), so treat these as rough indications, not
benchmarks. The pattern matters more than the numbers:

- **Works best** on English news and interview videos that show a name caption bar.
  It names who it can see evidence for, and stays quiet otherwise.
- **Weak on** podcasts and talk shows without captions (recall was 0% on the ones I
  tried), names written in Chinese or other Han-script text, and vertical short-form video.
- Low recall is by design: if there is no on-screen or spoken evidence for a name, it
  leaves the person unnamed rather than guess.
- Voice-to-face links are heuristics. A link supported only by caption timing is shown as "possible".
- The summary is machine-generated and can be wrong. Check the evidence shown beside each name.
- CPU transcription is slow, and the small Whisper model can mishear accents and noisy audio.
- YouTube often blocks downloads from servers and cloud machines. This project does not
  work around that (see Ethics). If a URL is blocked, download the file yourself where
  you are allowed to and pass the local path.

## Ethics and responsible use

- **No facial identification.** There is no face recognition against any database,
  no reverse face search and no matching of faces to outside photos or services.
  Faces are only grouped by visual similarity within the same video, and voice
  embeddings are used only to cluster speakers within a run.
- **Names come only from evidence in or about the video:** on-screen captions,
  something a person says about themself, or the post's own metadata (title,
  description, uploader). Every name is shown with its evidence, and a name with no
  evidence is not reported.
- **Public videos only.** URL downloads use public pages with no cookies, no sign-in,
  no proxies, no DRM bypass and no bot-check evasion.
- **You are responsible for lawful use.** Respect the video's licence and the
  hosting site's terms, follow the law where you are, and do not use this to harass,
  profile or target anyone. Treat the output as leads to verify, not as fact.
- **Keep outputs private.** Face thumbnails, `observations.npz` and `voices.npz` can
  contain personal data. They are git-ignored; do not publish them, and delete them
  when finished. Processing is local by default. The optional `codex` and `llm`
  summary modes send transcript text (never frames, faces or embeddings) to that service.

## Install

Use Python 3.10 or later and install FFmpeg (both `ffmpeg` and `ffprobe` on your PATH).
It runs on your computer; it is not a website. Install once, then run it from a terminal.

```bash
git clone https://github.com/N3bula04/video-intel-brief.git
cd video-intel-brief
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[speakers,nlp,ocr]'
python -m spacy download en_core_web_sm
```

On Debian or Ubuntu, `sudo apt install ffmpeg python3-venv` first. On Windows,
`winget install --id Gyan.FFmpeg -e`. The core install (`python -m pip install -e .`)
works without the extras but skips speaker analysis and name captions. The first run
downloads speech and face models.

## Run

```bash
# a local file you have the right to analyse
vib analyze ./clip.mp4 --out runs/clip

# or a public video URL
vib analyze 'https://example.com/public-video.mp4' --out runs/public --scenes --max-height 720

# then open runs/clip/brief.html in a browser
```

Use a fresh `--out` directory for each run. Replace the example URL with a public
video you have permission to analyse.

### Optional speaker and language analysis

In the same environment, install the extras (`ocr` is what reads on-screen name captions) and the English spaCy model:

```bash
python -m pip install -e '.[speakers,nlp,ocr]'
python -m spacy download en_core_web_sm
```

The core install works without the extras. If speaker analysis cannot run,
the brief includes a status note. If the spaCy model is unavailable, a local
heuristic extracts dates and filtered capitalized phrases.

## Options and models

- `--model small` uses faster-whisper on the CPU with int8 computation. You can
  select a different model or supply a local model directory.
- `--frame-interval 5` controls periodic keyframes. `--scenes` records the
  opening frame and histogram changes in the sampled frames appendix.
- `--face-fps 4` samples faces four times per second for videos with speech,
  separately from keyframes. Face sampling is capped at 8 fps and 3,600 frames
  per run. Long videos may use a lower sample rate.
- `--max-height 480` caps the resolution of URL downloads. Use
  `--max-height 720` to allow higher-resolution downloads.
- `--min-detections N` raises the minimum for main face groups above the default floor of five.
- `--title "Episode title"` sets the brief title for a local file. By default it uses the file stem.
  Smaller groups appear in a brief-appearances note with counts and times.
- `--no-faces` skips face analysis and its model downloads. Otherwise YuNet and
  SFace download from OpenCV Zoo over HTTPS into `~/.cache/vib`. Set
  `VIB_MODEL_DIR` to use a different directory, such as `models/`. For offline
  use, place `face_detection_yunet_2023mar.onnx` and
  `face_recognition_sface_2021dec.onnx` in that directory first.
- `--no-translate` skips the second Whisper pass for non-English speech. The
  brief uses source text where English text is unavailable.
- `--no-speakers` skips diarization. With the speaker extra installed,
  diarization runs SpeechBrain ECAPA on CPU. The public model requires no
  access token and caches under `ecapa/` in the model directory.
  `--max-speakers 6` caps automatic inference. Clusters with less than
  `--min-speaker-seconds` (default 10) or under 5% of speaking time can merge
  into the nearest retained voice cluster when cosine distance is below
  `--merge-distance` (default 0.7). For clusters below both duration and share
  cutoffs, every window may instead match an individual window from the same
  established voice cluster within that distance. The brief lists short
  clusters kept due to distance. `--speakers N` fixes the count when enough windows are available
  and skips this merge. Speaker labels follow transcript order of first appearance.
- `--link-threshold 0.5` sets minimum confidence. The linker combines changes
  in aligned mouth patches with vertical lip-profile contrast. It normalizes
  activity per face, subtracts nearby reference motion when available, and
  smooths adjacent observations at dense sampling rates. It compares exclusive
  turns by the target speaker with exclusive turns by other speakers, or with
  silence when only one speaker was detected. Links require at least three
  seconds of speech overlap, comparison samples, a circular-shift significance
  test, and margins over competing faces and voices. Confidence is an evidence
  score. The JSON records evidence and reasons for each candidate.

### Summary backends

`--summarizer offline` is the default and uses local transcript excerpts.
Its topic line prefers recurring names and noun phrases and requires at least
two occurrences of each displayed term in the English transcript.

`--summarizer codex` optionally uses your own ChatGPT login through the local
Codex CLI. It sends English transcript text, timestamps, anonymous speaker
and person labels, and link status. Frames, face crops, patches, landmarks,
and embeddings stay local. Set `VIB_CODEX_BIN` to override the executable.
Video Intel Brief looks for `codex` on your PATH by default. Set `VIB_CODEX_TIMEOUT` to change the default 180-second timeout.
Reports label Codex assessments as AI-generated and record the backend and
elapsed time in JSON. If the call or response validation fails, the report
records a note and uses the offline summary.

`--summarizer llm` sends a transcript excerpt with the `VIB_LLM_API_KEY` value
redacted to the OpenAI-compatible endpoint configured by `VIB_LLM_BASE_URL`
(default `https://api.openai.com/v1`) and `VIB_LLM_MODEL` (default
`gpt-4o-mini`). This opt-in mode requires the key. The provider can charge for
requests, and failed requests fall back to the offline summary.

## Outputs

Open `brief.html` directly in a browser. It starts with the topic, an overview,
and a tentative role assessment based on each speaker's own transcript.
Speaker cards show speaking time and share, timestamped excerpts, claims,
questions, and entities mentioned. Each card reports a face link with its
confidence and evidence, or shows “unlinked.” The brief also includes key
moments from key points, questions, and claims, a collapsed sampled-frames
appendix, the appearance timeline, grouped entities, and a transcript with
speaker labels. `brief.json` contains structured data and `brief.md` is a
text-friendly version. Sample JPEGs for retained face groups are in `faces/`.
Use a fresh output directory for each analysis to keep outputs from different
runs separate. Keep run outputs in ignored directories such as `runs/clip`.

Each run saves `observations.npz` with timestamps, bounding boxes, unclustered
face embeddings, the five YuNet landmarks, and small mouth and reference patches.
The archive contains no full face crops. To regroup the saved observations and
rebuild links and reports without decoding the video, run:

```bash
vib relink runs/clip --link-threshold 0.5
```

Diarization also saves usable speech windows and their within-video voice
embeddings in the private `voices.npz` archive (mode `0600`). With an inferred
speaker count, prominent faces and lower thirds can seed a split when the
voice embeddings support distinct speakers. The brief notes accepted splits
and records the separation scores. An explicit `--speakers N` fixes the count.

Relink uses `brief.json` and reuses any existing thumbnails in `faces/`. It can
evaluate a legacy brief once if a matching `voices.npz` is present. It reuses
saved speaker assignments for briefs already evaluated and for legacy outputs
without the archive. The JSON
reports each candidate's on-screen presence, caption timing, self-introduction
agreement, mouth-motion statistics, and confidence margins. Links are one-to-one
and may be withheld when the evidence is weak or ambiguous.

## Limitations

- CPU transcription can be slow, especially when translation needs a second
  pass. The small model can miss speech or get words wrong with background
  noise, accents, and overlapping voices. Translation quality varies, and
  translated spans may only approximately align with the original timestamps.
- Sampling can miss short appearances and subtle cuts. Lighting, camera angle,
  occlusion, and image quality can split one person across groups or merge
  different people. Camera motion, editing, and overlapping speech can affect
  the mouth-motion estimates. Confidence describes the strength of the heuristic
  evidence. It has no probability calibration.
- OCR can misread captions; the tool cross-checks spellings against the transcript
  where it can, but errors remain possible.
- YouTube may block yt-dlp. URL fetching supports public videos only, with no
  cookies, sign-in, or DRM bypass.

## Development

Tests use offline synthetic fixtures with fictional names only. No media or real
people's data is in this repository.

```bash
python -m pip install -r requirements-dev.txt -e .
python -m pyflakes src tests
python -m pytest -q
```

MIT licensed · [N3bula04](https://github.com/N3bula04)
