# Video Intel Brief

Video Intel Brief (`vib`) is a **personal portfolio project** by
[N3bula04](https://github.com/N3bula04), built to practise video and audio
analysis in Python. It is not a product, it is not audited, and it is offered
as-is under the MIT licence.

Give it a **public video URL or a local video file**. It produces a brief:

- a **transcript** (faster-whisper) with each line's language marked and an English
  translation beside lines in other languages, including **mixed-language video** such as
  English with Mandarin or Malay
- **on-screen text** read from sampled frames (RapidOCR), such as name captions and lower thirds
- **speakers** (voice clustering) with speaking time and excerpts
- **named people, each with the evidence for the name** (a caption, a self-introduction or the post's own metadata, with a timestamp and quote)
- links from a voice to a face in the video, only where on-screen timing supports it
- a **summary brief**: topic, overview, timestamped key points and entities
- a **who, what, when, where, why** summary: named people and organisations, the topic
  and key points, dates and places mentioned (each with the line it came from), and the
  video's apparent aim, which is always labelled as an inferred assessment with a confidence
  level, its evidence and the other readings considered
- a **STIX 2.1 export** (`stix.json`) of the same findings for threat intel platforms
  such as OpenCTI or MISP
- a **claims-to-verify worksheet** (`claims.csv`): each notable claim with its time,
  speaker, why it was flagged, a suggested first check and an "unverified" status
- a **batch mode** (`vib batch`) that briefs a folder of videos and indexes every name,
  organisation and place across them
- a **provenance record**: the file's SHA-256 and size, where it came from, when it was
  collected and analysed (UTC), and the container and stream metadata the file reports

Open `brief.html` in a browser; `brief.json`, `brief.md`, `claims.csv`, `intel.json` and
`stix.json` are also written.

**See what a brief looks like:** [fictional sample brief](https://n3bula04.github.io/samples/video-intel-brief-sample.html)
(a made-up reporter on a generated clip, so no real person appears).

**Try it in a minute, offline:** after the core install (`python -m pip install -e .`,
plus FFmpeg), run

```bash
vib demo            # writes runs/demo/brief.html
```

The demo builds a short clip with two fictional speakers (one line each in Mandarin
and Malay, to show translation), then runs the real
pipeline on it with a scripted speech model and a scripted voice model, so nothing
is downloaded. Speaker clustering, names from self-introductions, the summary and
the reports are the same code a real run uses. Face and caption steps are skipped
because the clip has no faces or captions.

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
benchmarks.

**Second round: names from caption cards.** The 12 first-round videos then became the
development set, and 10 new videos were labelled. Eight of them were held out, using the
selection rule recorded in the test set's manifest. I changed the code using only the
14 development videos, then scored the 8 held-out videos once:

| Measure | Dev before | Dev after | Held-out before | Held-out after |
|---|---|---|---|---|
| Name precision | 88% (22/25) | 91% (31/34) | 100% (9/9) | 100% (10/10) |
| Name recall | 51% (22/43) | 72% (31/43) | 36% (9/25) | 36% (9/25) |

- These numbers re-read the saved on-screen text of earlier runs with
  `tools/replay_names.py`. They are not new full runs, so treat them as an estimate.
- The development gain comes from name cards that were read but never matched to a face.
  They are now listed as **Named on screen only**. On the held-out videos this found no
  new person, only a second spelling of a person already found.
- Recall is still far from 80% on unseen video. In the saved runs, only 13 of the 25
  held-out people (52%) have their name anywhere in the text that was read or
  transcribed, so 52% is the most this step could reach without reading the videos
  again. Ten of the 16 misses are in three vertical videos where OCR never read the
  name cards. Two more were read, but each shared its card with a second name, and the
  caption reader does not trust crowded cards.

The pattern matters more than the numbers:

- **Works best** on English news and interview videos that show a name caption bar.
  It names who it can see evidence for, and stays quiet otherwise.
- **Weak on** podcasts and talk shows without captions (recall was 0% on the ones I
  tried) and vertical short-form video.
- **Chinese caption names are new and not yet measured.** Name cards in simplified or
  traditional Chinese are read when the name is two to four characters starting with a
  common family name (陈美玲, 欧阳娜娜), or a transliterated name joined by a middle dot
  (约翰·史密斯). Lines with titles or organisation words (记者, 部长, 政府) are treated as
  roles, not names. It was checked on generated clips only, not on real broadcasts, and
  the held-out numbers above do not cover it. Names are not cross-checked against the
  transcript, and Japanese or Korean names are not supported.
- **Mixed-language video is checked line by line, but only with scripted models so far.**
  Whisper guesses the language of each line of 2 seconds or more on its own, and a line it
  is at least 70% sure is in another language is transcribed again in that language and
  translated to English. Shorter lines keep the video's main language. A switch in the
  middle of a sentence is not separated, and Malay and Indonesian are treated as one
  language because Whisper often confuses them. The English for other languages is
  Whisper's machine translation; the `small` model translates Mandarin loosely, so try
  `--model medium` when translation matters and have a fluent reader check lines you rely on.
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
`winget install --id Gyan.FFmpeg -e`.

The extras are optional: `ocr` reads on-screen name captions, `speakers` separates
voices, and `nlp` (with the spaCy model) groups entities. The core install
(`python -m pip install -e .`) still works; the brief notes what was skipped, and a
local heuristic picks out dates and capitalised phrases without spaCy.

The first run downloads its models: the Whisper speech model from Hugging Face, the
face models from OpenCV Zoo, and the voice model from SpeechBrain on Hugging Face.
If a download fails, the error names the model. To work offline, see
[Options and models](#options-and-models).

## Run

```bash
# a local file you have the right to analyse
vib analyze ./clip.mp4 --out runs/clip

# or a public video URL
vib analyze 'https://example.com/public-video.mp4' --out runs/public --scenes --max-height 720

# then open runs/clip/brief.html in a browser
```

### A folder of videos

```bash
vib batch ./videos --out runs/batch            # add --recursive for subfolders
# then open runs/batch/index.html
```

Each video gets its own brief in `runs/batch/<video-name>/`, with the same options as
`vib analyze`. If one video fails, it is recorded and the rest carry on. Running the same
command again skips videos whose brief already exists for the same file (checked by
SHA-256), so an interrupted batch finishes where it stopped; `--redo` analyses everything again.

The batch writes one index across all the videos: `index.html`, `index.json`, `names.csv`
(one row per name per video, with the time, speaker, role and evidence) and `entities.csv`
(organisations and places). People named in more than one video are listed first. Names
are matched by exact spelling, ignoring case, so two spellings of one name stay separate
and different people who share a name are merged: check the evidence in each brief before
treating a match as the same person. The index names real people when the videos do, so
keep it private like the rest of the run output.

Use a fresh `--out` directory for each run. Replace the example URL with a public
video you have permission to analyse.

## Options and models

Run `vib analyze --help` for the full list. The ones you are most likely to need:

| Option | What it does |
|---|---|
| `--title "Episode title"` | Sets the brief title for a local file (default: the file name). |
| `--model small` | Chooses the faster-whisper model (CPU, int8). Pass a local model folder to work offline. |
| `--no-faces` | Skips face analysis and its model downloads. On-screen captions are still read. |
| `--no-speakers` | Skips voice separation. |
| `--speakers N` | Fixes the number of speakers instead of inferring it (`--max-speakers 6` caps the guess). |
| `--no-translate` | Skips the English translation pass for other languages. |
| `--single-language` | Skips the per-line language check (faster on long single-language videos). |
| `--max-height 480` | Caps the resolution of URL downloads (use 720 for sharper captions). |
| `--scenes` | Adds the opening frame and scene changes to the sampled-frames appendix. |
| `--summarizer offline` | Picks the summary backend (see below). |

**Models offline.** Models cache in `~/.cache/vib`; set `VIB_MODEL_DIR` to use
another folder such as `models/`. For offline face analysis, put
`face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` there
first. The voice model caches under `ecapa/` in the same folder and needs no access token.

**Tuning.** These rarely need changing:

- `--frame-interval 5` sets how often keyframes are sampled, in seconds.
- `--face-fps 4` sets face sampling for videos with speech (capped at 8 fps and
  3,600 frames per run, and at 2 fps for videos over 10 minutes).
- `--min-detections N` raises the minimum size of a main face group above the
  floor of five. Smaller groups are listed as brief appearances.
- `--min-speaker-seconds 10` and `--merge-distance 0.7` control when a small voice
  cluster merges into the nearest larger one (clusters under 5% of speaking time
  are also candidates). The brief lists small clusters it kept.
- `--link-threshold 0.5` sets the minimum evidence score for a voice-to-face link.
  The linker compares mouth movement on each face with each speaker's turns and
  requires at least three seconds of overlap, a significance test and a margin over
  competing faces and voices. The JSON records the evidence for every candidate.

### Summary backends

`--summarizer offline` is the default and uses local transcript excerpts.
Its topic line prefers recurring names and noun phrases and requires at least
two occurrences of each displayed term in the English transcript.

`--summarizer codex` optionally uses your own ChatGPT login through the local
Codex CLI. It sends English transcript text, timestamps, anonymous speaker
and person labels, and link status. Frames, face crops, patches, landmarks,
and embeddings stay local. Set `VIB_CODEX_BIN` to override the executable.
Video Intel Brief looks for `codex` on your PATH by default. Set `VIB_CODEX_TIMEOUT`, or pass
`--summary-timeout`, to change the default 420-second budget.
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
speaker labels and each line's language. When a video mixes languages, the header
shows the share of speech in each, and machine-translated lines are labelled as such. `brief.json` contains structured data and `brief.md` is a
text-friendly version.

**Who, what, when, where, why.** Near the top of the brief, and in `intel.json`:

- **Who:** each named person with their speaker, role and the evidence for the name;
  unnamed speakers with their share of speaking time; organisations mentioned.
- **What:** the topic, key points and how many claims are in `claims.csv`.
- **When:** dates and times said in the video, each with its time and quote, plus the
  file's own creation date (as the file claims) and when it was collected.
- **Where:** places mentioned, from the named-entity model or from wording such as "in",
  "at" or "from" (marked "possible place"). Nothing here locates where it was filmed.
- **Why (intent):** an **assessment**, never a fact. Each line is checked for wording that
  fits one of seven readings (inform or report, announce a plan, persuade, mobilise, promote
  or sell, warn, explain). The best-supported reading is given with **low** or **moderate**
  confidence, up to three quoted lines as evidence and the other readings with their counts.
  Keyword cues cannot see tone or context, so confidence never goes above moderate, and with
  no supporting wording intent is not assessed at all.

`stix.json` is a STIX 2.1 bundle: a `report`, the analysed file (SHA-256, name, size) and
source URL as `observed-data`, an `identity` for each named person and organisation, and
two `note` objects, one with the who/what/when/where summary and one with the intent
assessment, labelled `assessment` and `inferred`, with STIX confidence 15 (low) or 50
(moderate). Places stay in the note because a STIX `location` needs a country, region or
coordinates and the video gives only a name. The bundle names real people when the video
does, so keep it private like the rest of the run output. To rebuild `intel.json` and
`stix.json` from an existing run, for example after an upgrade:

```bash
vib export runs/clip
```

**Named on screen only.** A caption card can name someone whom the tool cannot match to
a face or a voice, for example when the card appears over another shot. Such names are
listed under the People seen section, with their role line and the time of the card,
and marked "caption card only" in the who list, `stix.json` and the batch index. A name
is listed only when the caption reader trusted it as a name card, it was read in at
least two frames, it stayed on screen for 15 seconds or less at a time, and it was not
in the last tenth of the video, where closing credits usually appear.

`claims.csv` is a verification worksheet. Each notable claim a speaker made gets a
row with its ID, time, speaker (and name, where the evidence supports one), the exact
quote, why it was flagged (a figure, a date, a first-hand account, an opinion or an
absolute statement), a suggested first check, and the source URL and file hash. Every
row starts as `unverified`, with empty `verified_by` and `analyst_notes` columns to
fill in. Quotes that start like a spreadsheet formula are prefixed with `'` so they
open as text.

A **Provenance** section sits under the title. It records the SHA-256 and size of
the exact file analysed, whether it was downloaded or supplied locally, the
collection time for downloads and the analysis time (both UTC), the tool version,
and the container and stream metadata from `ffprobe`. Container dates and encoder
tags are shown as what the file claims, since any software can write or edit them.
Only the file name is kept, never its local folder, and location tags are left out.
A re-encoded copy of the same video hashes differently, so the hash proves which
file you analysed, not which video. Sample JPEGs for retained face groups are in `faces/`.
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
python -m pyflakes src tests tools
python -m pytest -q
```

To score saved runs against your own labelled videos (kept out of this repository):

```bash
python tools/replay_names.py --runs runs/eval --out runs/eval-replayed   # optional, no models needed
python tools/eval_score.py --videos videos.json --labels labels --runs runs/eval-replayed --split dev --out results/dev
```

Tune on `--split dev` only and score `--split heldout` once at the end.

MIT licensed · [N3bula04](https://github.com/N3bula04)
