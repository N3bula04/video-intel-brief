import hashlib
import json
import subprocess

from vib import cli
from vib.provenance import media_provenance, provenance_rows
from vib.report import render_markdown


def _tagged_clip(path):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:size=64x48:rate=5:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-c:v", "mpeg4", "-c:a", "aac",
         "-metadata", "creation_time=2026-03-01T10:00:00Z", "-metadata", "location=+01.2800+103.8500/",
         "-shortest", str(path)],
        check=True, capture_output=True,
    )
    return path


def test_provenance_hashes_the_exact_file_and_keeps_only_its_name(tmp_path):
    clip = _tagged_clip(tmp_path / "clip.mp4")
    record = media_provenance(clip)
    assert record["sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert record["size_bytes"] == clip.stat().st_size
    assert record["file_name"] == "clip.mp4" and str(tmp_path) not in json.dumps(record)
    assert record["acquisition"] == "local file supplied by the analyst"
    assert record["collected_at"] is None and record["analysed_at"].endswith("Z")
    assert record["container_tags"]["creation_time"].startswith("2026-03-01T10:00:00")
    assert "location" not in json.dumps(record)
    kinds = [stream["type"] for stream in record["streams"]]
    assert kinds == ["video", "audio"]
    assert record["streams"][0]["width"] == 64 and record["streams"][0]["frame_rate"] == 5


def test_provenance_survives_a_file_ffprobe_cannot_read(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    record = media_provenance(junk, url="https://example.com/v", collected_at="2026-12-11T00:00:00Z")
    assert record["acquisition"] == "downloaded from a public URL"
    assert "streams" not in record and record["sha256"]
    labels = dict(provenance_rows(record))
    assert labels["Collected (UTC)"] == "2026-12-11T00:00:00Z" and "Video stream" not in labels


def test_provenance_rows_are_escaped_in_markdown():
    rows = provenance_rows({"file_name": "a|b.mp4", "size_bytes": 1, "sha256": "ab", "tool": "vib"})
    assert ("File", "a|b.mp4") in rows
    brief = {"source": {"title": "t", "url": None, "uploader": None, "license": None},
             "provenance": {"file_name": "a|b.mp4", "size_bytes": 1, "sha256": "ab", "tool": "vib"},
             "language": None, "language_probability": None, "duration": 1, "summary": {
                 "text": "", "note": None, "key_points": [], "entities": {}},
             "people": [], "transcript": [], "moments": []}
    markdown = render_markdown(brief)
    assert "## Provenance" in markdown and r"a\|b\.mp4" in markdown


def test_analysed_brief_carries_provenance(synthetic_media, fake_whisper, tmp_path):
    clip, _ = synthetic_media
    brief = cli.analyze(str(clip), tmp_path, faces=False, no_speakers=True, model_factory=fake_whisper)
    assert brief["provenance"]["sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    html = (tmp_path / "brief.html").read_text(encoding="utf-8")
    assert "<h2>Provenance</h2>" in html and brief["provenance"]["sha256"] in html
