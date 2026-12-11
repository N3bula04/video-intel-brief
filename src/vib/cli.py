"""Command-line entry point for Video Intel Brief."""
import argparse
import json
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .audio import extract_audio
from .codex_summary import FALLBACK, codex_assessment
from .fetch import fetch, http_url, source_page_url
from .linking import link_speakers
from .names import (
    apply_names, caption_link_evidence, correct_summary_names, display_names, read_captions,
    restore_transcript_text, split_caption_faces,
)
from .people import build_cards
from .provenance import media_provenance, utc_now
from .report import redact_text, timestamp, write_reports
from .speaker_split import split_mixed_speakers, validate_speaker_clusters
from .speakers import MERGE_DISTANCE, MIN_SPEAKER_SECONDS, diarize, load_voices, save_voices
from .summarize import complete_sentence, summarize
from .transcribe import _read_pcm_wav, transcribe
from .visual import analyze_visual, cluster_appearances, dominant_faces, load_observations


def analyze(source: str, out: Path, model="small", frame_interval=5, scenes=False,
            faces=True, translate=True, *, model_factory=None, detector=None, embedder=None,
            speaker_embedder=None, no_speakers=False, speakers=None, max_speakers=None,
            min_speaker_seconds=MIN_SPEAKER_SECONDS,
            face_fps=4.0, link_threshold=0.5, min_detections=3, max_height=480,
            merge_distance=MERGE_DISTANCE, summarizer="offline", language=None, summary_timeout=None,
            no_names=False, source_url=None, title=None, line_languages=True):
    started = checkpoint = perf_counter()
    timings = {}

    def mark(stage):
        nonlocal checkpoint
        now = perf_counter()
        timings[stage] = now - checkpoint
        checkpoint = now

    ocr_hits, ocr_status = [], None
    voices = {}
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="vib-") as temporary:
        work = Path(temporary)
        media, metadata = fetch(source, work, max_height, source_url=source_url)
        downloaded = http_url(source)
        provenance = media_provenance(media, url=source if downloaded else None,
                                      collected_at=utc_now() if downloaded else None)
        if source_url is not None:
            metadata["post_title"] = None
        if title is not None:
            metadata.update(post_title=metadata["title"] if http_url(source) else None, title=title)
        mark("fetch")
        wav = work / "audio.wav"
        has_audio, duration = extract_audio(media, wav)
        audio = _read_pcm_wav(wav) if has_audio else None
        mark("audio_extraction")
        transcript, language, probability = (
            transcribe(wav, model, translate, model_factory, audio=audio, language=language,
                       line_languages=line_languages)
            if has_audio else ([], None, None)
        )
        for span in transcript:
            span["speaker"] = None
        mark("transcription")
        if no_speakers:
            speaker_rows, speaker_note = None, "Speaker diarization disabled."
        else:
            speaker_rows, speaker_note = diarize(
                transcript, audio, embedder=speaker_embedder, count=speakers, max_speakers=max_speakers,
                min_speaker_seconds=min_speaker_seconds, merge_distance=merge_distance, intro_hints=not no_names,
                window_sink=voices,
            )
        voice_archive = out / "voices.npz"
        if voices:
            save_voices(voice_archive, **voices)
        else:
            voice_archive.unlink(missing_ok=True)
        mark("diarization")
        scene_moments, people, detections, brief_appearances = analyze_visual(
            media, out / "faces", frame_interval, scenes, faces, detector, embedder,
            speech=bool(transcript), face_fps=face_fps, duration=duration, min_detections=min_detections,
            observations_path=out / "observations.npz", timings=timings,
        )
        checkpoint = perf_counter()
        archive = out / "observations.npz"
        observations = load_observations(archive)[0] if archive.is_file() else []
        if not no_names:
            ocr_hits, ocr_status = read_captions(media, detections, observations=observations, duration=duration)
        mark("ocr")
        face_splits = split_caption_faces(ocr_hits, observations, detections, people, duration, out / "faces")
    events, intros, signoffs = caption_link_evidence(
        ocr_hits, observations, detections, transcript, speaker_rows, duration,
    )
    split_diagnostics = []
    if voices and speakers is None:
        speaker_rows, validation_note = validate_speaker_clusters(
            transcript, speaker_rows, **voices, detections=detections,
            observations=observations, duration=duration, caption_events=events,
            min_speaker_seconds=min_speaker_seconds,
        )
        if validation_note:
            events, intros, signoffs = caption_link_evidence(
                ocr_hits, observations, detections, transcript, speaker_rows, duration,
            )
            speaker_note = _join_notes(speaker_note, validation_note)
        updated, speaker_rows, note, split_diagnostics = split_mixed_speakers(
            transcript, speaker_rows, **voices, detections=detections,
            observations=observations, duration=duration, caption_events=events,
        )
        if updated is not transcript:
            transcript[:] = updated
            events, intros, signoffs = caption_link_evidence(
                ocr_hits, observations, detections, transcript, speaker_rows, duration,
            )
        speaker_note = _join_notes(speaker_note, note)
    links = _link_with_captions(transcript, speaker_rows, detections, link_threshold, ocr_hits,
                                observations, duration, events, intros, signoffs)
    cards = build_cards(transcript, speaker_rows, links, people)
    mark("linking")
    brief = {
        "source": metadata, "provenance": provenance, "duration": duration, "language": language,
        "language_probability": probability,
        **getattr(transcript, "language_metadata", {}),
        "sampled_frames": scene_moments,
        "link_threshold": link_threshold,
        "people": people, "transcript": transcript, "speakers": speaker_rows,
        "speaker_note": speaker_note, "links": links, "cards": cards,
        "speaker_split": split_diagnostics,
        "brief_appearances": brief_appearances,
    }
    brief["names_enabled"] = not no_names
    if not no_names:
        brief.update(ocr_hits=ocr_hits, ocr_status=ocr_status, face_caption_splits=face_splits)
        apply_names(brief, observations, detections)
    mark("naming")
    final_names = display_names(brief)
    summary = summarize(transcript, len(speaker_rows or []), backend=summarizer, names=final_names)
    used = "llm" if summary["method"] == "llm" else "offline"
    codex_seconds = None
    if summarizer == "codex":
        assessment, codex_seconds = codex_assessment(
            transcript, links, duration, timeout=summary_timeout, names=final_names,
        )
        if assessment is None:
            summary["note"] = FALLBACK
        else:
            used = "codex"
            summary.update(method="codex", topic=assessment["topic"].removeprefix("Topic: ").strip(),
                           about=assessment["about"], text=assessment["about"],
                           ai_people=assessment["people"])
            if len(assessment.get("key_points", [])) >= 3:
                summary["key_points"] = assessment["key_points"]
    brief.update(summary=summary, summarizer=used, codex_seconds=codex_seconds)
    correct_summary_names(brief)
    mark("summary")
    brief["moments"] = _moments(brief)
    brief["timings"] = timings
    write_reports(brief, out, timing_start=started)
    for stage, elapsed in timings.items():
        print(f"timing {stage} {elapsed:.1f}s", file=sys.stderr)
    return brief


def _moments(brief):
    points = list(brief["summary"]["key_points"])
    for card in brief["cards"]:
        points.extend([point for point in card["claims"] if complete_sentence(point["text"])][:3])
        points.extend([point for point in card["questions"] if complete_sentence(point["text"])][:3])
    distinct = {(point["start"], point["text"]): None for point in points}
    return [{"start": start, "text": text} for start, text in sorted(distinct)]


def _join_notes(existing, new):
    return " ".join(filter(None, (existing, new))) or None


def _link_with_captions(transcript, speakers, detections, threshold, hits, observations,
                        duration, events, intros, signoffs):
    links = link_speakers(transcript, speakers, detections, threshold,
                          caption_events=events, intro_matches=intros, signoff_matches=signoffs,
                          observations=observations, duration=duration)
    # Only independent links can resolve a caption that was ambiguous before
    # linking. Do not let an association corroborate its own caption evidence.
    independent = [row for row in links if row["status"] == "linked"
                   and set(row["method"]) <= {"on_screen", "mouth_motion"}]
    people_with_captions = {person for person, _, _ in events}
    if not hits or all(row["person"] in people_with_captions for row in independent):
        return links
    refined, _, _ = caption_link_evidence(
        hits, observations, detections, transcript, speakers, duration, links=independent,
    )
    extra = [event for event in refined if event[0] not in people_with_captions]
    if not extra:
        return links
    return link_speakers(transcript, speakers, detections, threshold,
                         caption_events=[*events, *extra], intro_matches=intros, signoff_matches=signoffs,
                         observations=observations, duration=duration)


def relink(out: Path, threshold=0.5, *, media=None):
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    if brief.get("names_enabled", True):
        restore_transcript_text(brief["transcript"])
    source_url = brief["source"].get("url")
    if source_url:
        try:
            source_page_url(source_url)
        except ValueError:
            brief["source"]["url"] = None
    observations, min_detections = load_observations(out / "observations.npz")
    people, detections, brief_appearances = cluster_appearances(
        observations, out / "faces", min_detections,
    )
    hits = brief.get("ocr_hits", []) if brief.get("names_enabled", True) else []
    duration = brief["duration"]
    face_splits = split_caption_faces(hits, observations, detections, people, duration, out / "faces", media=media)
    if brief.get("names_enabled", True):
        brief["face_caption_splits"] = face_splits
    events, intros, signoffs = caption_link_evidence(
        hits, observations, detections, brief["transcript"], brief["speakers"], duration,
    )
    changed = False
    voice_archive = out / "voices.npz"
    if "speaker_split" not in brief and voice_archive.is_file():
        updated, rows, note, diagnostics = split_mixed_speakers(
            brief["transcript"], brief["speakers"], **load_voices(voice_archive),
            detections=detections, observations=observations, duration=duration, caption_events=events,
        )
        changed = updated is not brief["transcript"]
        brief.update(transcript=updated, speakers=rows, speaker_split=diagnostics,
                     speaker_note=_join_notes(brief.get("speaker_note"), note))
        if changed:
            events, intros, signoffs = caption_link_evidence(
                hits, observations, detections, updated, rows, duration,
            )
    links = _link_with_captions(brief["transcript"], brief["speakers"], detections, threshold,
                                hits, observations, duration, events, intros, signoffs)
    # A saved sample can follow its observation when a group changes labels.
    crops = {}
    for old in brief["people"]:
        if (sample := old.get("thumbnail_sample")) and (thumbnail := old.get("thumbnail")):
            crops[sample[0], tuple(sample[1])] = (thumbnail, sample)
    for person in people:
        if person.get("thumbnail_sample"):
            continue
        person["thumbnail"] = None
        for row in dominant_faces(detections[person["label"]]):
            if saved := crops.get((row.stamp, tuple(row.bbox))):
                thumbnail, sample = saved
                person.update(thumbnail=thumbnail, thumbnail_sample=sample)
                break
    if changed:
        brief["cards"] = build_cards(brief["transcript"], brief["speakers"], links, people)
    else:
        thumbnails = {person["label"]: person["thumbnail"] for person in people}
        cards = {card["speaker"]: card for card in brief["cards"]}
        for link in links:
            cards[link["speaker"]].update(link=link, thumbnail=thumbnails.get(link["person"]))
    brief.update(people=people, brief_appearances=brief_appearances, links=links,
                 link_threshold=threshold)
    if brief.get("names_enabled", True):
        apply_names(brief, observations, detections)
        correct_summary_names(brief)
    if changed or brief.get("names_enabled", True):
        brief["moments"] = _moments(brief)
    write_reports(brief, out)
    return brief

def positive_interval(value: str) -> float:
    try:
        interval = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a positive interval in seconds") from None
    if not math.isfinite(interval) or interval <= 0:
        raise argparse.ArgumentTypeError("use a positive, finite interval in seconds")
    return interval


def positive_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a positive integer") from None
    if count < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return count


def link_confidence(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use a number between 0 and 1") from None
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("use a number between 0 and 1")
    return threshold


def language_code(value: str) -> str:
    if not re.fullmatch(r"[a-z]{2}|yue|haw", value, flags=re.ASCII | re.IGNORECASE):
        raise argparse.ArgumentTypeError("use a Whisper language code such as en, fr, or yue")
    return value.lower()


def _source_page(value):
    try:
        return source_page_url(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_analysis_options(command):
    """Options shared by analyze and batch."""
    command.add_argument("--max-height", type=positive_count, default=480, help="maximum URL video height")
    command.add_argument("--model", default="small", help="faster-whisper model name or local path")
    command.add_argument("--language", type=language_code, metavar="CODE", help="force the spoken language")
    sampling = command.add_mutually_exclusive_group()
    sampling.add_argument("--frame-interval", type=positive_interval, default=5, metavar="SECONDS")
    sampling.add_argument("--scenes", action="store_true", help="sample histogram changes")
    command.add_argument("--no-faces", action="store_true")
    command.add_argument("--no-names", action="store_true", help="skip names from captions, transcript, and post")
    command.add_argument("--no-translate", action="store_true")
    command.add_argument("--single-language", action="store_true",
                         help="skip the per-line language check for mixed-language video")
    diarization = command.add_mutually_exclusive_group()
    diarization.add_argument("--no-speakers", action="store_true", help="skip speaker diarization")
    diarization.add_argument("--speakers", type=positive_count, metavar="N", help="fix the speaker count")
    command.add_argument("--max-speakers", type=positive_count, help="cap the inferred speaker count")
    command.add_argument("--min-speaker-seconds", type=positive_interval, default=MIN_SPEAKER_SECONDS,
                         metavar="SECONDS", help="minimum total speaking time for inferred speakers (default 10.0)")
    command.add_argument("--face-fps", type=positive_interval, default=4, help="face samples per second with speech (capped at 2 for videos over 10 min)")
    command.add_argument("--min-detections", type=positive_count, default=3, help="minimum detections per face group (main people require at least 5)")
    command.add_argument("--link-threshold", type=link_confidence, default=0.5, help="minimum link confidence")
    command.add_argument("--merge-distance", type=link_confidence, default=MERGE_DISTANCE,
                         help="maximum cosine distance for short-speaker centroid or window matches")
    command.add_argument("--summarizer", choices=("offline", "codex", "llm"), default="offline")
    command.add_argument("--summary-timeout", type=positive_interval, metavar="SECONDS",
                         help="total Codex summary budget (default: VIB_CODEX_TIMEOUT or 420)")


def _analysis_kwargs(args) -> dict:
    return dict(
        model=args.model, frame_interval=args.frame_interval, scenes=args.scenes,
        faces=not args.no_faces, translate=not args.no_translate, no_speakers=args.no_speakers,
        speakers=args.speakers, max_speakers=args.max_speakers, face_fps=args.face_fps,
        min_speaker_seconds=args.min_speaker_seconds, link_threshold=args.link_threshold,
        min_detections=args.min_detections, max_height=args.max_height,
        merge_distance=args.merge_distance, summarizer=args.summarizer, language=args.language,
        summary_timeout=args.summary_timeout, no_names=args.no_names,
        line_languages=not args.single_language,
    )


def run_batch_command(args) -> int:
    from .batch import run_batch

    try:
        index = run_batch(args.folder, args.out, recursive=args.recursive, redo=args.redo,
                          analyze_fn=analyze, log=lambda line: print(line, file=sys.stderr),
                          **_analysis_kwargs(args))
    except Exception as exc:
        print(redact_text(f"vib: {exc}"), file=sys.stderr)
        return 1
    summary = index["summary"]
    print(f'{summary["videos"]} videos · {summary["analysed"]} analysed · {summary["skipped"]} skipped'
          f' · {summary["failed"]} failed · {summary["names_in_several_videos"]} names in more than one video')
    for filename in ("index.html", "index.json", "names.csv", "entities.csv"):
        print(redact_text(str((args.out / filename).resolve())))
    return 1 if summary["failed"] == summary["videos"] else 0


def export_intel(out: Path) -> int:
    """Rebuild the who/what/when/where/why summary and STIX bundle from brief.json."""
    from .intel import five_ws
    from .report import write_intel

    try:
        brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
        brief["intel"] = five_ws(brief)
        write_intel(brief, out)
    except (OSError, ValueError, KeyError) as exc:
        print(redact_text(f"vib: could not export {out}: {exc}"), file=sys.stderr)
        return 1
    for filename in ("intel.json", "stix.json"):
        print(redact_text(str((out / filename).resolve())))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="vib", description="Build a local video brief.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("analyze", help="analyze a public URL or local video")
    command.add_argument("source", metavar="URL-or-file")
    command.add_argument("--title", help="override the brief title")
    command.add_argument("--source-url", type=_source_page, help="original page URL for a local file")
    command.add_argument("--out", type=Path, required=True, help="output directory")
    _add_analysis_options(command)
    batch = commands.add_parser("batch", help="brief every video in a folder and index names across them")
    batch.add_argument("folder", type=Path)
    batch.add_argument("--out", type=Path, required=True, help="output directory for all briefs and the index")
    batch.add_argument("--recursive", action="store_true", help="include videos in subfolders")
    batch.add_argument("--redo", action="store_true", help="analyse again even when a brief already exists")
    _add_analysis_options(batch)
    demo = commands.add_parser("demo", help="run the offline demo on a generated fictional clip")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"), help="output directory (default runs/demo)")
    export = commands.add_parser("export", help="write intel.json and stix.json from an existing brief")
    export.add_argument("out", type=Path, metavar="outdir")
    replay = commands.add_parser("relink", help="rebuild links and reports from saved observations")
    replay.add_argument("out", type=Path, metavar="outdir")
    replay.add_argument("--link-threshold", type=link_confidence, default=0.5)
    replay.add_argument("--media", type=Path, help="local analysis media for split-group thumbnails")
    args = parser.parse_args(argv)
    if args.command == "export":
        return export_intel(args.out)
    if args.command == "batch":
        return run_batch_command(args)
    try:
        if args.command == "relink":
            brief = relink(args.out, args.link_threshold, media=args.media)
        elif args.command == "demo":
            from .demo import run_demo

            brief = run_demo(args.out)
        else:
            brief = analyze(args.source, args.out, source_url=args.source_url, title=args.title,
                            **_analysis_kwargs(args))
    except Exception as exc:
        print(redact_text(f"vib: {exc}"), file=sys.stderr)
        return 1
    print(redact_text(f'{timestamp(brief["duration"])} · {brief["language"] or "language unavailable"}'
                      f' · {len(brief["people"])} face groups'))
    for filename in ("brief.html", "brief.json", "brief.md"):
        print(redact_text(str((args.out / filename).resolve())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
