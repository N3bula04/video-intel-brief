"""Batch mode: brief every video in a folder, then index names and entities across them.

Each video gets its own brief in ``OUT/<video-name>/``, made by the same
``analyze`` a single run uses. A video that fails is recorded and the rest
carry on. A video whose brief already exists for the same file (same SHA-256)
is skipped, so an interrupted batch can be run again to finish.

The combined index (``index.html``, ``index.json``, ``names.csv`` and
``entities.csv``) lists every named person, organisation and place, which
videos mention them and where, with the people seen in more than one video
first. Matching across videos is by exact name only (ignoring case), so two
spellings of one name stay separate, and two people who share a name are merged.
"""
import csv
import hashlib
import io
import json
from html import escape
from pathlib import Path

from .claims import _cell
from .fetch import safe_slug
from .report import CSP, CSS, redact_text

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".ts", ".flv", ".3gp"}
NAME_HEADERS = ["name", "videos", "video", "time", "speaker", "role", "name_source", "evidence", "video_sha256"]
ENTITY_HEADERS = ["kind", "name", "videos", "video", "time", "basis", "video_sha256"]
INDEX_NOTE = ("Names are matched across videos by exact spelling (ignoring case). Two spellings of one "
              "name stay separate, and different people who share a name are merged, so check the "
              "evidence in each brief before treating a match as the same person.")


def find_videos(folder: Path, recursive=False) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(path for path in folder.glob(pattern)
                  if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES and not path.name.startswith("."))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_folders(videos, folder):
    """Give each video its own output folder name, unique even when names collide."""
    used, folders = set(), {}
    for video in videos:
        base = safe_slug(str(video.relative_to(folder).with_suffix("")))
        name, number = base, 2
        while name in used:
            name, number = f"{base}-{number}", number + 1
        used.add(name)
        folders[video] = name
    return folders


def run_batch(folder: Path, out: Path, *, recursive=False, redo=False, analyze_fn=None, log=print,
              **analyze_kwargs) -> dict:
    """Analyse each video in ``folder`` into ``out`` and write the combined index."""
    if analyze_fn is None:
        from .cli import analyze as analyze_fn
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    videos = find_videos(folder, recursive)
    if not videos:
        raise ValueError(f"no video files found in {folder}")
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for number, (video, name) in enumerate(_run_folders(videos, folder).items(), 1):
        target = out / name
        relative = str(video.relative_to(folder))
        row = {"video": relative, "folder": name, "status": None, "error": None}
        log(redact_text(f"[{number}/{len(videos)}] {relative}"))
        existing = target / "brief.json"
        try:
            digest = _sha256(video)
            if not redo and existing.is_file():
                old = json.loads(existing.read_text(encoding="utf-8"))
                if (old.get("provenance") or {}).get("sha256") == digest:
                    runs.append({**row, "status": "skipped (brief already exists)"})
                    continue
            analyze_fn(str(video), target, **analyze_kwargs)
            runs.append({**row, "status": "analysed"})
        except Exception as exc:
            runs.append({**row, "status": "failed", "error": redact_text(str(exc))[:300]})
            log(redact_text(f"  failed: {exc}"))
    index = build_index(out, runs)
    write_index(index, out)
    return index


def _load(out, run):
    path = out / run["folder"] / "brief.json"
    if run["status"] == "failed" or not path.is_file():
        return None
    brief = json.loads(path.read_text(encoding="utf-8"))
    if "intel" not in brief:
        from .intel import five_ws

        brief["intel"] = five_ws(brief)
    return brief


def build_index(out: Path, runs: list[dict]) -> dict:
    """Combine the briefs of a batch into one index of videos, names and entities."""
    videos, names, entities = [], {}, {}

    def add(table, key, display, entry):
        item = table.setdefault(key, {"name": display, "mentions": []})
        item["mentions"].append(entry)

    for run in runs:
        brief = _load(out, run)
        if brief is None:
            videos.append({**run, "brief": None})
            continue
        intel = brief["intel"]
        provenance = brief.get("provenance") or {}
        digest = provenance.get("sha256")
        why = intel["why"]
        videos.append({
            **run, "brief": f'{run["folder"]}/brief.html',
            "title": (brief.get("source") or {}).get("title"),
            "duration": brief.get("duration"), "language": brief.get("language"),
            "languages": [row["name"] for row in brief.get("language_mix") or []],
            "speakers": len(brief.get("speakers") or []), "topic": intel["what"]["topic"],
            "named_people": [row["name"] for row in intel["who"]["people"]],
            "intent": why["assessment"], "intent_confidence": why["confidence"],
            "claims_to_verify": intel["what"]["claims_to_verify"], "sha256": digest,
        })
        for person in intel["who"]["people"]:
            add(names, person["name"].casefold(), person["name"], {
                "video": run["video"], "folder": run["folder"], "time": person["evidence"]["time"],
                "speaker": person["speaker"], "role": person.get("role"),
                "name_source": person["name_source"], "evidence": person["evidence"]["quote"],
                "video_sha256": digest,
            })
        for kind, rows, basis in (("organisation", intel["who"]["organisations"], None),
                                  ("place", intel["where"]["places"], "basis")):
            for row in rows:
                mention = row.get("first_mention") or {}
                add(entities, (kind, row["name"].casefold()), row["name"], {
                    "kind": kind, "video": run["video"], "folder": run["folder"], "time": mention.get("time"),
                    "basis": row.get(basis) if basis else "mentioned", "video_sha256": digest,
                })

    def ordered(table):
        rows = []
        for item in table.values():
            mentions = item["mentions"]
            count = len({mention["video"] for mention in mentions})
            rows.append({"name": item["name"], "videos": count, "mentions": mentions})
        return sorted(rows, key=lambda row: (-row["videos"], row["name"].casefold()))

    people = ordered(names)
    places_and_orgs = []
    for row in ordered(entities):
        places_and_orgs.append({"kind": row["mentions"][0]["kind"], **row})
    return {
        "videos": videos,
        "names": people,
        "entities": places_and_orgs,
        "summary": {
            "videos": len(videos),
            "analysed": sum(1 for row in videos if row["status"] == "analysed"),
            "skipped": sum(1 for row in videos if (row["status"] or "").startswith("skipped")),
            "failed": sum(1 for row in videos if row["status"] == "failed"),
            "names": len(people),
            "names_in_several_videos": sum(1 for row in people if row["videos"] > 1),
        },
        "note": INDEX_NOTE,
    }


def _csv(headers, rows) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=headers, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _cell(row.get(key)) for key in headers})
    return output.getvalue()


def _h(value) -> str:
    return escape(str(value)) if value not in (None, "") else "—"


def render_index_html(index: dict) -> str:
    summary = index["summary"]
    video_rows = "".join(
        "<tr><td>" + (f'<a href="{escape(row["brief"])}">{_h(row["video"])}</a>' if row["brief"]
                      else _h(row["video"]))
        + f'</td><td>{_h(row["status"])}{": " + _h(row["error"]) if row["error"] else ""}</td>'
        f'<td>{_h(row.get("topic"))}</td><td>{_h(", ".join(row.get("named_people") or []) or None)}</td>'
        f'<td>{_h(", ".join(row.get("languages") or []) or row.get("language"))}</td>'
        f'<td>{_h(row.get("intent"))}{" (" + row["intent_confidence"] + " confidence)" if row.get("intent_confidence") else ""}</td></tr>'
        for row in index["videos"]
    )

    def where(mentions):
        return "; ".join(
            f'<a href="{escape(mention["folder"])}/brief.html">{_h(mention["video"])}</a>'
            + (f' at {_h(mention["time"])}' if mention.get("time") else "")
            for mention in mentions
        )

    name_rows = "".join(
        f'<tr><td>{_h(row["name"])}</td><td>{row["videos"]}</td><td>{where(row["mentions"])}</td></tr>'
        for row in index["names"]
    )
    entity_rows = "".join(
        f'<tr><td>{_h(row["kind"])}</td><td>{_h(row["name"])}</td><td>{row["videos"]}</td>'
        f'<td>{where(row["mentions"])}</td></tr>'
        for row in index["entities"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Batch index | Video Intel Brief</title><style>{CSS}</style></head>
<body><header><h1>Batch index</h1>
<p>{summary["videos"]} videos · {summary["analysed"]} analysed · {summary["skipped"]} skipped · {summary["failed"]} failed
 · {summary["names"]} named people, {summary["names_in_several_videos"]} in more than one video</p></header>
<section><h2>Named people across videos</h2><p>{_h(INDEX_NOTE)}</p>
{"<table><thead><tr><th>Name</th><th>Videos</th><th>Where</th></tr></thead><tbody>" + name_rows + "</tbody></table>" if name_rows else "<p>No named people.</p>"}</section>
<section><h2>Organisations and places</h2>
{"<table><thead><tr><th>Kind</th><th>Name</th><th>Videos</th><th>Where</th></tr></thead><tbody>" + entity_rows + "</tbody></table>" if entity_rows else "<p>None mentioned.</p>"}</section>
<section><h2>Videos</h2><table><thead><tr><th>Video</th><th>Status</th><th>Topic</th><th>Named people</th>
<th>Language</th><th>Apparent aim (assessment)</th></tr></thead><tbody>{video_rows}</tbody></table></section>
</body></html>
"""


def write_index(index: dict, out: Path) -> None:
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "index.html").write_text(render_index_html(index), encoding="utf-8")
    name_rows = [{"name": row["name"], "videos": row["videos"], **mention}
                 for row in index["names"] for mention in row["mentions"]]
    entity_rows = [{"name": row["name"], "videos": row["videos"], **mention}
                   for row in index["entities"] for mention in row["mentions"]]
    # The byte-order mark lets Excel open non-English names correctly.
    (out / "names.csv").write_text(_csv(NAME_HEADERS, name_rows), encoding="utf-8-sig")
    (out / "entities.csv").write_text(_csv(ENTITY_HEADERS, entity_rows), encoding="utf-8-sig")
