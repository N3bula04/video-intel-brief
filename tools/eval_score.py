"""Score local vib analyze reports against labeled videos.

P uses people_seen[].name (the gallery, falling back to people[].name),
cards[].name (speaker headings) and named_on_screen[].name (caption name cards
not matched to a face or voice). C uses names[] whose status is not "assigned"
(the candidate section) and cards[].names[] (the evidence printed on cards),
excluding P. Raw speakers, hidden assignments, and free text are not scored
as name predictions. Gallery and card roles come from their displayed role
fields, with the renderer's caption-role fallback for the gallery.

Names are distinct by normalized spelling. Each prediction independently
matches its best GT person, preferring an exact or reordered match over a
fuzzy match. Recall counts each GT person once. Role scoring accepts any
displayed role for that GT person. Frontal scoring uses the first existing
thumbnail per GT person in gallery then card order and excludes unknowns
from the ratio. Missing runs are counted separately from scored runs.
"""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from statistics import mean, median
import unicodedata

import cv2

from vib import visual
from vib.people import identity_role
from vib.visual import THUMBNAIL_FRONTAL_TIERS


HONORIFICS = set("""
mr mrs ms miss dr prof professor sir dame col lt gen maj capt cpt sgt cpl adm
brig cdr ltc me mme m sr sra dra ing rev fr hon cmdr pvt sfc ssg
""".split())
SPLITS = ("dev", "heldout")
RATIOS = (
    "name_precision", "name_recall", "role_accuracy", "role_coverage",
    "link_precision", "link_coverage", "frontal_rate",
)


def normalize(value):
    value = unicodedata.normalize("NFKD", value.casefold())
    return " ".join("".join(
        char if char.isalnum() else " "
        for char in value if not unicodedata.category(char).startswith("M")
    ).split())


def normalize_name(value):
    tokens = normalize(value).split()
    while tokens and tokens[0] in HONORIFICS:
        tokens.pop(0)
    return " ".join(tokens)


def name_similarity(left, right):
    if left == right or Counter(left.split()) == Counter(right.split()):
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def best_match(name, aliases):
    best_index, best_score = None, 0.0
    for index, variants in enumerate(aliases):
        score = max((name_similarity(name, variant) for variant in variants), default=0)
        if score >= 0.85 and score > best_score:
            best_index, best_score = index, score
    return best_index


def role_matches(displayed, expected):
    left = normalize(re.sub(r"\(inferred\)", "", displayed, flags=re.I))
    right = normalize(expected)
    if not left or not right:
        return False
    a, b = set(left.split()), set(right.split())
    return left in right or right in left or len(a & b) / len(a | b) >= 0.5


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def overlap_fraction(speech, speaking_times):
    total = sum(end - start for start, end in speech)
    overlap = sum(max(0, min(end, gt_end) - max(start, gt_start))
                  for start, end in speech for gt_start, gt_end in speaking_times)
    return overlap / total if total else 0.0


def score_links(brief, gallery, people, matches):
    faces = {row["label"]: row for row in gallery}
    eligible = {i for i, row in enumerate(people) if row["speaks"] and row["captioned"]}
    captioned = {i for i, row in enumerate(people) if row["captioned"]}
    windows = [merge_intervals(row["speaking_times"]) for row in people]
    speech = defaultdict(list)
    for span in brief.get("transcript", []):
        speech[span.get("speaker")].append((span["start"], span["end"]))

    correct_people = set()
    correct_count = scored_count = unnamed = misses = 0
    details = []
    for link in brief.get("links", []):
        if link["status"] != "linked":
            continue
        speaker = link["speaker"]
        name = faces.get(link.get("person"), {}).get("name")
        index = matches.get(normalize_name(name)) if name else None
        spans = merge_intervals(speech[speaker])
        detail = dict(speaker=speaker, person=link.get("person"), name=name,
                      confidence=link.get("confidence"), correct=None)
        if "method" in link:
            detail["method"] = link["method"]
        if index is not None:
            fraction = overlap_fraction(spans, windows[index])
            correct = fraction >= 0.5
            detail.update(matched_name=people[index]["name"], overlap_fraction=fraction,
                          correct=correct)
            scored_count += 1
            if correct:
                correct_count += 1
                correct_people.add(index)
        if not name:
            miss = any(overlap_fraction(spans, windows[i]) >= 0.5 for i in captioned)
            detail["link_to_unnamed_face_for_named_person"] = miss
            unnamed += 1
            misses += miss
        details.append(detail)
    return details, (correct_count, scored_count), (len(eligible & correct_people), len(eligible)), unnamed, misses


class FrontalScorer:
    def __init__(self):
        self.detector = None
        self.unavailable = False

    def score(self, thumbnail):
        try:
            frame = cv2.imread(str(thumbnail))
            if frame is None or self.unavailable:
                return None
            if self.detector is None:
                try:
                    model = visual._model_path("face_detection_yunet")
                    self.detector = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.85)
                except (RuntimeError, OSError, ValueError, cv2.error):
                    self.unavailable = True
                    return None
            height, width = frame.shape[:2]
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(frame)
        except cv2.error:
            return None
        if faces is None or not len(faces):
            return False
        face = max(faces, key=lambda row: row[2] * row[3])
        detection = visual.Detection(0, None, None, tuple(face[:4]), None, face[4:14].reshape(5, 2))
        return visual._frontal_score(detection) >= THUMBNAIL_FRONTAL_TIERS[0]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score_video(video, labels_dir, runs_dir, frontal_scorer):
    result = {key: video[key] for key in ("id", "split", "duration")}
    run = runs_dir / video["id"]
    brief_path = run / "brief.json"
    if not brief_path.is_file():
        return {**result, "status": "missing"}

    brief = read_json(brief_path)
    labels = read_json(labels_dir / f'{video["id"]}.json')
    people = labels["people"]
    aliases = [set(filter(None, map(normalize_name, [row["name"], *row["aliases"]])))
               for row in people]
    other_names = set(filter(None, map(normalize_name, labels["other_names"])))
    gallery = brief.get("people_seen", brief.get("people", []))
    cards = brief.get("cards", [])
    predicted, candidates = {}, {}
    roles, thumbnails = defaultdict(list), {}
    matches = {}
    displayed_rows = [(row, row.get("role") or identity_role(row.get("caption_role", [])))
                      for row in gallery]
    displayed_rows.extend((row, row.get("role")) for row in cards)
    # Names from caption cards that were not matched to a face or voice are shown too.
    displayed_rows.extend((row, row.get("role")) for row in brief.get("named_on_screen", []))
    for row, role in displayed_rows:
        name = row.get("name")
        key = normalize_name(name) if name else ""
        if not key:
            continue
        predicted.setdefault(key, name)
        if key not in matches:
            matches[key] = best_match(key, aliases)
        index = matches[key]
        if index is None:
            continue
        if role and role not in roles[index]:
            roles[index].append(role)
        thumbnail = row.get("thumbnail")
        if thumbnail and re.fullmatch(r"faces/person-[a-z]+\.jpg", thumbnail):
            path = run / thumbnail
            if path.is_file() and path.resolve().is_relative_to(run.resolve()):
                thumbnails.setdefault(index, path)

    evidence = [row for row in brief.get("names", []) if row["status"] != "assigned"]
    evidence.extend(row for card in cards for row in card.get("names", []))
    for row in evidence:
        key = normalize_name(row["name"])
        if key and key not in predicted:
            candidates.setdefault(key, row["name"])
    unmatched_candidates = {key: name for key, name in candidates.items()
                            if best_match(key, aliases) is None}
    unmatched = {key: name for key, name in predicted.items() if matches[key] is None}
    junk = [name for key, name in (unmatched | unmatched_candidates).items()
            if best_match(key, [other_names]) is None]

    matched = {index for index in matches.values() if index is not None}
    role_details = []
    for index in sorted(matched):
        row = people[index]
        if row["role"] is None:
            continue
        displayed = roles[index]
        correct = any(role_matches(role, expected) for role in displayed
                      for expected in [row["role"], *row["role_aliases"]])
        role_details.append(dict(name=row["name"], expected=row["role"], predicted=displayed,
                                 correct=correct))

    links, link_precision, link_coverage, unnamed, misses = score_links(brief, gallery, people, matches)
    frontal_details = []
    for index, path in thumbnails.items():
        frontal = frontal_scorer.score(path)
        frontal_details.append(dict(name=people[index]["name"], thumbnail=path.relative_to(run).as_posix(),
                                    frontal=frontal if frontal is not None else "unknown"))
    counts = dict(
        name_precision=(sum(index is not None for index in matches.values()), len(predicted)),
        name_recall=(len(matched), len(people)),
        role_accuracy=(sum(row["correct"] for row in role_details), len(role_details)),
        role_coverage=(sum(bool(row["predicted"]) for row in role_details), len(role_details)),
        link_precision=link_precision,
        link_coverage=link_coverage,
        frontal_rate=(sum(row["frontal"] is True for row in frontal_details),
                      sum(row["frontal"] != "unknown" for row in frontal_details)),
    )
    speakers = len(brief.get("speakers") or [])
    low, high = labels["speaker_count_range"]
    runtime = brief.get("timings", {}).get("total")
    duration = video["duration"]
    return {
        **result, "status": "scored",
        **{key: ratio(*pair) for key, pair in counts.items()},
        "counts": counts,
        "predicted_names": list(predicted.values()), "candidate_names": list(candidates.values()),
        "name_matches": {predicted[key]: people[index]["name"] for key, index in matches.items()
                         if index is not None},
        "junk_names": len(junk), "junk_name_list": junk, "roles": role_details,
        "speaker_count": speakers, "expected_speaker_count": labels["speaker_count"],
        "speaker_count_range": [low, high], "speaker_count_error": max(low - speakers, speakers - high, 0),
        "links": links, "unnamed_links": unnamed,
        "link_to_unnamed_face_for_named_person": misses, "frontal_details": frontal_details,
        "runtime_s": runtime, "rtf": runtime / duration if runtime is not None and duration > 0 else None,
    }


def aggregate(rows):
    scored = [row for row in rows if row["status"] == "scored"]
    counts = {key: tuple(sum(row["counts"][key][i] for row in scored) for i in (0, 1))
              for key in RATIOS}
    runtimes = [row for row in scored if row["runtime_s"] is not None]
    times = [row["runtime_s"] for row in runtimes]
    duration = sum(row["duration"] for row in runtimes)
    return {
        **{key: ratio(*pair) for key, pair in counts.items()},
        "counts": counts, "scored": len(scored), "missing": len(rows) - len(scored),
        "speaker_count_error": mean(row["speaker_count_error"] for row in scored) if scored else None,
        **{key: sum(row[key] for row in scored) for key in
           ("junk_names", "unnamed_links", "link_to_unnamed_face_for_named_person")},
        "total_runtime_s": sum(times), "median_runtime_s": median(times) if times else None,
        "rtf": ratio(sum(times), duration),
    }


def markdown(results):
    def escape(value):
        return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")

    def fmt(value, spec):
        return "—" if value is None else format(value, spec)

    def metrics(row, runtime):
        return [
            fmt(row.get("name_precision"), ".1%"), fmt(row.get("name_recall"), ".1%"),
            fmt(row.get("role_accuracy"), ".1%"), fmt(row.get("junk_names"), "d"),
            fmt(row.get("speaker_count_error"), ".2g"), fmt(row.get("link_precision"), ".1%"),
            fmt(row.get("link_coverage"), ".1%"), fmt(row.get("frontal_rate"), ".1%"), runtime,
        ]

    tag = f' ({escape(results["tag"])})' if results["tag"] else ""
    lines = [f"# Evaluation{tag}", "",
             "| ID | Split | P | R | Roles | Junk | Spk err | Link P | Link cov | Frontal | Runtime (s) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in results["videos"]:
        runtime = "missing" if row["status"] == "missing" else fmt(row["runtime_s"], ".2f")
        lines.append("| " + " | ".join([escape(row["id"]), row["split"], *metrics(row, runtime)]) + " |")
    for split, row in results["aggregates"].items():
        runtime = f'{row["total_runtime_s"]:.2f} total / {fmt(row["median_runtime_s"], ".2f")} median'
        lines.append("| " + " | ".join(["**Aggregate**", split, *metrics(row, runtime)]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=(*SPLITS, "all"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    splits = SPLITS if args.split == "all" else (args.split,)
    frontal_scorer = FrontalScorer()
    manifest = read_json(args.videos)
    rows = [score_video(video, args.labels, args.runs, frontal_scorer)
            for video in manifest["videos"] if video["split"] in splits]
    aggregates = {split: aggregate([row for row in rows if row["split"] == split]) for split in splits}
    if args.split == "all":
        aggregates["all"] = aggregate(rows)
    results = dict(tag=args.tag, split=args.split, videos=rows, aggregates=aggregates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.out}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    Path(f"{args.out}.md").write_text(markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
