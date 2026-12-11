"""Batch mode: a folder of videos into one index of names and entities."""
import csv
import json
import shutil

import pytest

from vib import cli
from vib.batch import find_videos, run_batch
from vib.demo import ScriptedWhisper, make_clip, tone_voice

SCRIPTED = dict(faces=False, model_factory=ScriptedWhisper, speaker_embedder=tone_voice)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("clip") / "demo.mp4")


@pytest.fixture
def folder(tmp_path, clip):
    videos = tmp_path / "videos"
    (videos / "more").mkdir(parents=True)
    shutil.copy(clip, videos / "Station Report.mp4")
    shutil.copy(clip, videos / "more" / "follow-up.MOV")
    (videos / "broken.mp4").write_text("not a video")
    (videos / "notes.txt").write_text("ignore me")
    return videos


def test_find_videos_filters_by_extension(folder):
    assert [path.name for path in find_videos(folder)] == ["Station Report.mp4", "broken.mp4"]
    assert [path.name for path in find_videos(folder, recursive=True)] == [
        "Station Report.mp4", "broken.mp4", "follow-up.MOV"]


def test_batch_indexes_names_across_videos_and_keeps_going(folder, tmp_path):
    out = tmp_path / "out"
    index = run_batch(folder, out, recursive=True, log=lambda line: None, **SCRIPTED)
    statuses = {row["video"]: row["status"] for row in index["videos"]}
    assert statuses == {"Station Report.mp4": "analysed", "broken.mp4": "failed",
                        "more/follow-up.MOV": "analysed"}
    assert index["summary"]["failed"] == 1 and index["summary"]["names_in_several_videos"] == 2
    ilsa = next(row for row in index["names"] if row["name"] == "Ilsa Vardane")
    assert ilsa["videos"] == 2
    assert {mention["folder"] for mention in ilsa["mentions"]} == {"station-report", "more-follow-up"}
    assert (out / "station-report" / "brief.html").is_file()
    kinds = {(row["kind"], row["name"]) for row in index["entities"]}
    assert ("organisation", "Valdrel Transit Authority") in kinds and ("place", "Valdrel") in kinds
    html = (out / "index.html").read_text(encoding="utf-8")
    assert '<a href="station-report/brief.html">' in html and "Ilsa Vardane" in html
    with (out / "names.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert {row["video"] for row in rows if row["name"] == "Oren Kestle"} == {
        "Station Report.mp4", "more/follow-up.MOV"}
    assert (out / "entities.csv").read_text(encoding="utf-8-sig").startswith("kind,name,videos")


def test_second_run_skips_finished_briefs_unless_redo(folder, tmp_path):
    out = tmp_path / "out"
    calls = []

    def counting(*args, **kwargs):
        calls.append(args[0])
        return cli.analyze(*args, **kwargs)

    run_batch(folder, out, analyze_fn=counting, log=lambda line: None, **SCRIPTED)
    calls.clear()
    index = run_batch(folder, out, analyze_fn=counting, log=lambda line: None, **SCRIPTED)
    assert [row["status"] for row in index["videos"]] == ["skipped (brief already exists)", "failed"]
    assert len(calls) == 1  # only the broken file is tried again
    assert index["names"][0]["videos"] == 1
    calls.clear()
    run_batch(folder, out, analyze_fn=counting, redo=True, log=lambda line: None, **SCRIPTED)
    assert len(calls) == 2


def test_batch_command(folder, tmp_path, monkeypatch, capsys):
    original = cli.analyze
    monkeypatch.setattr(cli, "analyze", lambda *a, **k: original(*a, **{**k, **SCRIPTED}))
    out = tmp_path / "out"
    assert cli.main(["batch", str(folder), "--out", str(out), "--no-faces"]) == 0
    printed = capsys.readouterr().out
    assert "2 videos · 1 analysed · 0 skipped · 1 failed" in printed
    assert json.loads((out / "index.json").read_text(encoding="utf-8"))["summary"]["videos"] == 2


def test_batch_reports_an_empty_or_missing_folder(tmp_path):
    assert cli.main(["batch", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert cli.main(["batch", str(tmp_path / "missing"), "--out", str(tmp_path / "out")]) == 1
