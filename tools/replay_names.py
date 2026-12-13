"""Re-read caption names in saved runs with the current code, without any models.

The speech, face and OCR models are not run again. For each saved brief.json this
reads the saved on-screen text (ocr_hits) with the current caption-name rules, keeps
the names the original run already gave to faces and speakers, and adds the
"named on screen" list. Caption names are read without face positions, so any new
name lands in that list rather than on a face. Treat scores from replayed runs as an
estimate of what a full new run would give, not as the same thing.

    python tools/replay_names.py --runs runs/eval --out runs/eval-replayed
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from vib.names import (
    _caption_names, _name_key, _name_variant, names_on_screen, restore_transcript_text,
)
from vib.spelling import TranscriptVocabulary


def replay(brief):
    transcript = [dict(span) for span in brief["transcript"]]
    restore_transcript_text(transcript)
    records = _caption_names(brief.get("ocr_hits", []), {}, defaultdict(dict), brief.get("duration", 0),
                             TranscriptVocabulary(transcript), {}, transcript=transcript,
                             links=brief.get("links", []))
    kept = [row for row in brief.get("names", []) if row["source"] != "caption" or row["status"] != "candidate"]
    known = [row["name"] for row in kept]
    grouped = {}
    for row in records:
        if any(_name_variant(row["name"], name) for name in known):
            continue
        group = grouped.setdefault(_name_key(row["name"]), {
            "name": row["name"], "source": "caption", "status": "candidate",
            "speaker": None, "person": None, "evidence": row["evidence"], "occurrences": [],
        })
        group["occurrences"].append({**row["evidence"], "source": "caption"})
        if row.get("trusted_caption"):
            group["trusted_caption"] = True
    for row in grouped.values():
        stamps = [sample["timestamp"] for sample in row["occurrences"]]
        row.update(count=len(stamps), first_timestamp=min(stamps), last_timestamp=max(stamps))
    brief["names"] = kept + list(grouped.values())
    brief["named_on_screen"] = names_on_screen(brief)
    return brief


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True, type=Path, help="folder of run folders with brief.json")
    parser.add_argument("--out", required=True, type=Path, help="new folder for the replayed briefs")
    args = parser.parse_args(argv)
    for path in sorted(args.runs.glob("*/brief.json")):
        brief = replay(json.loads(path.read_text(encoding="utf-8")))
        target = args.out / path.parent.name / "brief.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        named = ", ".join(row["name"] for row in brief["named_on_screen"]) or "none"
        print(f"{path.parent.name}: named on screen only: {named}")


if __name__ == "__main__":
    main()
