import json
import sys

import numpy as np
import pytest

from vib import cli, summarize as summaries
from vib.fetch import download_options, fetch, http_url, safe_slug
from vib.report import CSP, write_reports
from vib.transcribe import _read_pcm_wav, transcribe
from vib.visual import Detection, cluster_appearances, keyframes


def test_safe_slug():
    assert safe_slug("../A\\b/Café?") == "a-b-cafe"
    assert safe_slug("..") == "video"
    assert len(safe_slug("a" * 200)) == 70


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/video", "javascript:alert(1)",
                                 "https://user:pass@example.com/clip", "https://example.com\\evil"])
def test_url_rejection(url, tmp_path):
    assert not http_url(url)
    with pytest.raises(ValueError):
        fetch(url, tmp_path)


def test_download_options(tmp_path):
    options = download_options(tmp_path)
    assert not any("cookie" in name for name in options)
    assert not {"username", "password", "usenetrc", "allow_unplayable_formats"} & options.keys()
    assert "[height<=480]" in options["format"] and "[width<=480]" in options["format"]
    assert options["noplaylist"] and not options["enable_file_urls"]


@pytest.mark.parametrize("options, cap", [({}, 480), ({"max_height": 720}, 720)])
def test_download_format_fallback_order(tmp_path, options, cap):
    choices = download_options(tmp_path, **options)["format"].split("/")
    height, width = f"[height<={cap}]", f"[width<={cap}]"
    assert choices == [
        f"bestvideo{height}+bestaudio", f"bestvideo{width}+bestaudio",
        f"best{height}", f"best{width}",
        f"bestvideo{height}", f"bestvideo{width}",
        "worst", "worstvideo+bestaudio", "best",
    ]


def test_read_pcm_wav(synthetic_wav):
    audio = _read_pcm_wav(synthetic_wav)
    assert audio.dtype == np.float32
    np.testing.assert_array_equal(audio, [-1.0, -0.5, 0.0, 0.5, 1.0 - 1.0 / 32768])


def test_translation_alignment(synthetic_wav, fake_whisper):
    segments, language, probability = transcribe(synthetic_wav, model_factory=fake_whisper)
    assert language == "fr" and probability == pytest.approx(0.98)
    assert [s["english"] for s in segments] == [
        "Valdrel opened the meeting. The topic was transit.", "Veldrin Station needs repairs."
    ]
    assert segments[0]["text"] == "Réunion à Valdrel."
    untranslated, _, _ = transcribe(synthetic_wav, translate=False, model_factory=fake_whisper)
    assert [s["english"] for s in untranslated] == [None, None]


def test_extractive_order():
    segments = [
        {"start": i, "end": i + 1, "text": "original", "english": sentence}
        for i, sentence in enumerate(["Transit station opens.", "Bananas.", "Transit station repairs."])
    ]
    assert [point["start"] for point in summaries.extractive(segments, top_k=2)] == [0, 2]


def test_entity_fallback(monkeypatch):
    from vib.entities import _load_nlp

    _load_nlp.cache_clear()
    monkeypatch.setitem(sys.modules, "spacy", None)
    assert summaries.extract_entities("The Veldrin Station is in Valdrel. Valdrel is busy.") == {
        "People-names": [], "Places": [], "Organisations": [], "Dates": [],
        "Other": ["Veldrin Station", "Valdrel"],
    }


def test_face_labels_order_and_brief_singleton(tmp_path, synthetic_crop):
    observations = [
        Detection(stamp, np.array(embedding), synthetic_crop, (0, 0, 12, 16), None)
        for base, embedding in [(8, [1, 0, 0]), (4, [0, 1, 0]), (9, [0, 0, 1]), (2, [1, 0, 0])]
        for stamp in (base + i / 10 for i in range(1 if base == 9 else 5))
    ]
    groups, detections, brief = cluster_appearances(observations, tmp_path / "faces", min_detections=1)
    assert brief == [{"count": 1, "timestamps": [9]}]
    assert list(detections) == [p["label"] for p in groups] == ["Person A", "Person B"]
    assert [p["count"] for p in groups] == [10, 5]
    assert [(p["first_seen"], p["last_seen"]) for p in groups] == [(2, 8.4), (4, 4.4)]
    assert all((tmp_path / p["thumbnail"]).read_bytes().startswith(b"\xff\xd8") for p in groups)


def test_keyframe_extraction(synthetic_media):
    clip, _ = synthetic_media
    samples = list(keyframes(clip, interval=1))
    assert [stamp for stamp, _ in samples] == pytest.approx([0, 1, 2])
    assert all(frame.shape == (64, 96, 3) for _, frame in samples)
    assert next(keyframes(clip, scenes=True))[0] == 0


def test_reports_escape_hostile_fields_and_remove_llm_secret(tmp_path, monkeypatch):
    secret = "fake-secret-123"
    monkeypatch.setenv("VIB_LLM_API_KEY", secret)
    title = "<script>alert(1)</script>"
    hostile = f"<img src=x onerror=alert(2)> & {secret}"
    segments = [{"start": 0, "end": 1, "text": hostile, "english": hostile}]

    def failed_service(*args):
        raise ValueError(f"Service echoed {secret}")

    monkeypatch.setattr(summaries, "_remote_summary", failed_service)
    summary = summaries.summarize(segments, backend="llm")
    assert summary["method"] == "extractive"
    assert "unavailable" in summary["note"]
    assert secret not in repr(summary["note"])
    summary["entities"] = {"Other": ["<em>Hostile</em>"]}
    brief = {
        "source": {"title": title, "url": "javascript:alert(3)", "license": None, "uploader": "<b>Uploader</b>"},
        "duration": 1, "language": "en", "language_probability": 0.9, "summary": summary,
        "people": [], "transcript": segments, "moments": [],
    }
    write_reports(brief, tmp_path)
    assert all(secret not in path.read_text(encoding="utf-8") for path in tmp_path.iterdir())
    html = (tmp_path / "brief.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(2)&gt; &amp;" in html
    assert "&lt;em&gt;Hostile&lt;/em&gt;" in html
    assert "<script>" not in html and "href=" not in html
    assert "Content-Security-Policy" in html
    brief["source"]["url"] = 'https://example.com/?q="test"&a=2'
    write_reports(brief, tmp_path)
    assert 'href="https://example.com/?q=&quot;test&quot;&amp;a=2"' in (
        tmp_path / "brief.html"
    ).read_text(encoding="utf-8")


def test_end_to_end(synthetic_media, fake_whisper, fake_faces, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("VIB_LLM_API_KEY", raising=False)
    clip, _ = synthetic_media
    detector, embedder = fake_faces
    analyze = cli.analyze

    def injected(*args, **kwargs):
        assert kwargs["min_speaker_seconds"] == 7.5
        return analyze(*args, **kwargs, model_factory=fake_whisper, detector=detector,
                       embedder=embedder, speaker_embedder=lambda audio: np.array([1, 0]))

    monkeypatch.setattr(cli, "analyze", injected)
    assert cli.main(["analyze", str(clip), "--out", str(tmp_path), "--frame-interval", "1",
                     "--speakers", "1", "--max-speakers", "2", "--min-speaker-seconds", "7.5",
                     "--link-threshold", "0.6", "--face-fps", "2",
                     "--source-url", "https://example.com/original"]) == 0
    outputs, stderr = capsys.readouterr()
    for name in ("brief.html", "brief.json", "brief.md"):
        assert str(tmp_path / name) in outputs
        assert (tmp_path / name).stat().st_size > 0
    brief = json.loads((tmp_path / "brief.json").read_text(encoding="utf-8"))
    assert brief["source"]["url"] == "https://example.com/original"
    assert set(brief["timings"]) == {
        "fetch", "audio_extraction", "transcription", "diarization", "face_detection_embedding",
        "face_clustering", "ocr", "linking", "naming", "summary", "report_writing", "total",
    }
    for stage, seconds in brief["timings"].items():
        assert 0 <= seconds <= brief["timings"]["total"]
        assert f"timing {stage} {seconds:.1f}s" in stderr
    assert len(brief["people"]) == 2
    assert brief["people"][0]["appearances"] == [0, 0.5, 1, 1.5, 2, 2.5]
    assert brief["people"][0]["count"] == 6
    assert brief["speakers"] == [{"speaker": "Speaker 1", "speaking_time": 2.8}]
    assert brief["transcript"][0]["speaker"] == "Speaker 1"
    assert brief["links"][0]["status"] == "unlinked"
    assert brief["cards"][0]["speaking_share"] == 1
    assert brief["topic"] and brief["about"] and not brief["brief_appearances"]
    assert [moment["start"] for moment in brief["sampled_frames"]] == [0, 1, 2]
    assert brief["transcript"][0]["english"].startswith("Valdrel")
    assert brief["duration"] == pytest.approx(3)
    html = (tmp_path / "brief.html").read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html and 'x1="33.3333%"' in html
    assert html.index("Summary</h2>") < html.index("Key moments</h2>") < html.index("Full transcript</h2>")
    key_moments, appendix = html.split("<h2>Key moments</h2>", 1)[1].split("<details>", 1)
    assert "Sampled keyframe" not in key_moments and "Opening frame" not in key_moments
    assert "<summary>Appendix: sampled frames</summary>" in appendix
    assert "What this video is about" in html and "<th>Speaker</th>" in html
    assert (html.index("Assessment (inferred") < html.index("Summary</h2>")
            < html.index("People seen</h2>") < html.index("People cards</h2>"))
    markdown = (tmp_path / "brief.md").read_text(encoding="utf-8")
    assert "| Time | Speaker | Language | Original | English |" in markdown
    assert "Speaker 1" in markdown and "unlinked" in markdown
    assert not list(tmp_path.glob("*.wav"))


def test_silent_video(synthetic_media, tmp_path):
    _, silent = synthetic_media
    brief = cli.analyze(str(silent), tmp_path, scenes=True, faces=False)
    assert brief["source"]["url"] is None
    assert brief["transcript"] == [] and brief["language"] is None
    assert brief["moments"] == []
    assert brief["sampled_frames"] == [{"start": 0, "text": "Opening frame"}]


@pytest.mark.parametrize("options", [{}, {"max_height": 720}])
def test_public_download_uses_safe_filename(tmp_path, monkeypatch, options):
    import yt_dlp

    class Downloader:
        def __init__(self, settings):
            assert settings == download_options(tmp_path, **options)
            cap = options.get("max_height", 480)
            assert f"[height<={cap}]" in settings["format"]
            assert f"[width<={cap}]" in settings["format"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, *, download, process):
            assert url == "https://example.com/clip"
            assert not download and not process
            return {"title": "../Breaking <News>", "uploader": "Public channel",
                    "license": "CC BY",
                    "webpage_url": "https://embed.example/clip#__youtubedl_smuggle=metadata"}

        def process_ie_result(self, info, *, download):
            assert download
            path = tmp_path / "source.mp4"
            path.write_bytes(b"test")
            info["requested_downloads"] = [{"filepath": str(path)}]
            return info

    monkeypatch.setattr(yt_dlp, "YoutubeDL", Downloader)
    path, metadata = fetch("https://example.com/clip", tmp_path, **options)
    assert path == tmp_path / "source-breaking-news.mp4"
    assert metadata == {"title": "../Breaking <News>", "uploader": "Public channel",
                        "license": "CC BY", "url": "https://example.com/clip"}


def test_optional_summary_request_is_opt_in_and_redacted(monkeypatch):
    from io import BytesIO

    secret = "a-fake-bearer-key"
    segments = [{"start": 0, "end": 1, "text": "Source.", "english": f"Valdrel. {secret}."}]

    class Opener:
        def open(self, request, *, timeout):
            assert request.full_url == "https://example.com/v1/chat/completions"
            assert request.get_header("Authorization") == f"Bearer {secret}"
            assert secret.encode() not in request.data
            assert json.loads(request.data)["model"] == "summary-model"
            assert timeout > 0
            body = {"choices": [{"message": {"content": f"Valdrel summary. {secret}"}}]}
            return BytesIO(json.dumps(body).encode())

    monkeypatch.setenv("VIB_LLM_API_KEY", secret)
    monkeypatch.setenv("VIB_LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("VIB_LLM_MODEL", "summary-model")
    monkeypatch.setattr(summaries.urllib.request, "build_opener", lambda *args: Opener())
    assert summaries.summarize(segments)["method"] == "extractive"
    result = summaries.summarize(segments, backend="llm")
    assert result["method"] == "llm"
    assert result["text"] == "Valdrel summary. [redacted]"
    monkeypatch.delenv("VIB_LLM_API_KEY")
    monkeypatch.setattr(summaries, "_remote_summary", lambda *args: pytest.fail("Remote summary called"))
    assert summaries.summarize(segments)["method"] == "extractive"


def test_cli_error_redacts_key(tmp_path, monkeypatch, capsys):
    secret = "fake-key-in-exception"
    monkeypatch.setenv("VIB_LLM_API_KEY", secret)

    def fail(*args, **kwargs):
        raise RuntimeError(f"Request failed with {secret}")

    monkeypatch.setattr(cli, "analyze", fail)
    assert cli.main(["analyze", "clip.mp4", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "Request failed with [redacted]" in err
    assert secret not in repr(err)


def test_people_seen_gallery(tmp_path):
    faces = tmp_path / "faces"
    faces.mkdir()
    (faces / "person-a.jpg").write_bytes(b"synthetic image A")
    (faces / "person-b.jpg").write_bytes(b"synthetic image B")
    people = [
        {"label": "Person A", "thumbnail": "faces/person-a.jpg", "first_seen": 0,
         "last_seen": 8, "count": 4, "appearances": [0, 0.25, 8, 8]},
        {"label": "Person <B>", "thumbnail": "faces/person-b.jpg", "first_seen": 1,
         "last_seen": 2, "count": 5, "appearances": [1, 1.25, 1.5, 1.75, 2]},
        {"label": "Person C", "thumbnail": None, "first_seen": 5,
         "last_seen": 5, "count": 1, "appearances": [5]},
    ]
    brief = {
        "source": {"title": "Synthetic", "url": None, "uploader": None, "license": None},
        "language": None, "language_probability": None, "duration": 10,
        "transcript": [], "summary": summaries.summarize([]), "moments": [], "people": people,
        "links": [{"status": "linked", "person": "Person A", "speaker": "Speaker 1"},
                  {"status": "unlinked", "person": "Person <B>", "speaker": "Speaker 2"}],
    }
    write_reports(brief, tmp_path)
    gallery = json.loads((tmp_path / "brief.json").read_text())["people_seen"]
    assert gallery == [
        {"label": "Person <B>", "thumbnail": "faces/person-b.jpg", "first_seen": 1,
         "count": 5, "on_screen": 1.25, "linked_speaker": None, "link_confidence": None, "role": None},
        {"label": "Person A", "thumbnail": "faces/person-a.jpg", "first_seen": 0,
         "count": 4, "on_screen": 0.75, "linked_speaker": "Speaker 1", "link_confidence": None, "role": None},
        {"label": "Person C", "thumbnail": None, "first_seen": 5,
         "count": 1, "on_screen": 0.25, "linked_speaker": None, "link_confidence": None, "role": None},
    ]
    html = (tmp_path / "brief.html").read_text()
    start, end = html.index("<h2>People seen"), html.index("<h2>People cards")
    assert html.index("<h2>Summary") < start < end
    assert CSP in html
    section = html[start:end]
    assert "Person <B>" not in section
    unlinked, linked = section.split("<h3>Person A")
    assert "Person &lt;B&gt;" in unlinked and 'src="data:image/jpeg;base64,' in unlinked
    assert "linked to" not in unlinked and linked.count("linked to Speaker 1") == 1
    markdown = (tmp_path / "brief.md").read_text().split("## People seen")[1].split("## People cards")[0]
    assert markdown.index("Person &lt;B&gt;") < markdown.index("Person A")
    assert "![Sample face crop](faces/person-b.jpg)" in markdown
    assert markdown.count("linked to Speaker 1") == 1 and "Speaker 2" not in markdown

    brief["people"] = people[-1:]
    write_reports(brief, tmp_path)
    gallery = json.loads((tmp_path / "brief.json").read_text())["people_seen"]
    assert gallery[0]["on_screen"] is None and gallery[0]["count"] == 1

    person = brief["people"][0]
    person.update(name="Neris <Velan>", names=[
        {"name": "Neris <Velan>", "source": "caption", "confidence": 0.9,
         "evidence": {"text": f"<hit {index}> " + "word " * 40, "timestamp": index}}
        for index in range(5)
    ])
    person["caption_role"] = ["Co-founder", "QF Juice"]
    person["caption_role_ocr"] = ["Co-founder", "QFjooze<script>"]
    person["spelling"] = [{"from": "QFjooze<script>", "to": "QF Juice",
                           "evidence": "transcript 00:15:09"}]
    write_reports(brief, tmp_path)
    html = (tmp_path / "brief.html").read_text().split("<h2>People seen")[1].split("<h2>People cards")[0]
    markdown = (tmp_path / "brief.md").read_text().split("## People seen")[1].split("## People cards")[0]
    for report in (html, markdown.replace(r"\-", "-").replace(r"\:", ":")):
        assert "Neris &lt;Velan&gt;" in report and "Co-founder · QF Juice" in report
        assert "QFjooze&lt;script&gt;” → “QF Juice” · transcript 00:15:09" in report
        assert "<script>" not in report
        assert "&lt;hit 0&gt;" in report and "&lt;hit 1&gt;" not in report
        assert "…" in report and "word " * 40 not in report
    gallery = json.loads((tmp_path / "brief.json").read_text())["people_seen"]
    assert 'class="spelling"' in html
    assert gallery[0]["caption_role"] == ["Co-founder", "QF Juice"]
    assert gallery[0]["caption_role_ocr"] == ["Co-founder", "QFjooze<script>"]
    assert len(gallery[0]["names"]) == 5


@pytest.mark.parametrize("url", ["file:///tmp/page", "https://example.com/#__youtubedl_smuggle=meta",
                                 "https://example.com/#%5F%5FyoutubeDL_smuggle=meta"])
def test_source_page_rejects_unsafe_urls(tmp_path, url):
    clip = tmp_path / "clip.mp4"
    clip.touch()
    with pytest.raises(ValueError, match="source page URL"):
        fetch(str(clip), tmp_path, source_url=url)
    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", str(clip), "--out", str(tmp_path), "--source-url", url])
    assert error.value.code == 2


def test_cli_local_title_override_escapes_html(synthetic_media, tmp_path):
    _, video = synthetic_media
    title = "Juice <Testing> & Review"
    assert cli.main(["analyze", str(video), "--out", str(tmp_path), "--title", title,
                     "--no-faces", "--no-speakers", "--no-names"]) == 0
    assert json.loads((tmp_path / "brief.json").read_text())["source"]["title"] == title
    assert "Juice &lt;Testing&gt; &amp; Review" in (tmp_path / "brief.html").read_text()


@pytest.mark.parametrize("assessment,caption,role", [
    ("Host/Narrator (inferred).", ["HOST"], "HOST"),
    ("Host/Narrator (inferred).", [], "Host/Narrator (inferred)"),
    ("Guest/Interviewee (inferred).", ["HOST"], "HOST"),
    ("Host/Narrator (inferred).", ["Co-founder"], "Co-founder"),
])
def test_linked_role_and_name_render_on_both_cards(tmp_path, assessment, caption, role):
    from vib.people import build_cards
    from vib.report import _link_text

    speaker = {"speaker": "Speaker 1", "speaking_time": 12}
    person = {"label": "Person A", "thumbnail": "faces/person-a.jpg", "name": "Neris <Velan>",
              "first_seen": 0, "last_seen": 0.5, "count": 2, "appearances": [0, 0.5], "caption_role": caption}
    link = {"speaker": speaker["speaker"], "person": person["label"], "status": "linked",
            "confidence": 0.78, "method": ["on_screen", "caption"],
            "signals": {"presence": 0.76, "coverage": 0.5}}
    cards = build_cards([], [speaker], [link], [person])
    cards[0]["assessment"] = assessment
    brief = {"source": {"title": "Synthetic", "url": None, "uploader": None, "license": None},
             "duration": 12,
             "language": None, "language_probability": None, "transcript": [],
             "summary": summaries.summarize([]), "moments": [], "people": [person],
             "links": [link], "cards": cards}
    (tmp_path / "faces").mkdir()
    (tmp_path / person["thumbnail"]).write_bytes(b"thumbnail")
    write_reports(brief, tmp_path)

    seen, = brief["people_seen"]
    assert seen["role"] == cards[0]["role"] == role
    assert seen["name"] == cards[0]["name"] == person["name"]
    assert seen["linked_speaker"] == speaker["speaker"] and seen["link_confidence"] == 0.78
    html = (tmp_path / "brief.html").read_text()
    assert "Neris <Velan>" not in html and f"Neris &lt;Velan&gt; · {role}" in html
    assert "78% confidence, on screen 38% of speech, caption match" in html
    assert html.split('<h2>People cards</h2>')[1].split('<h2>Key moments</h2>')[0].count(
        'src="data:image/jpeg;base64,') == 1
    assert "ambiguous face or speaker" in _link_text({"person": None, "reason": "ambiguous face or speaker"})
