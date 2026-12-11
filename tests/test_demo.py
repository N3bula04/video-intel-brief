import json

import numpy as np

from vib import cli
from vib.demo import SAMPLE_RATE, SCRIPT, tone_voice


def test_tone_voice_separates_the_two_demo_voices():
    seconds = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    low, high = (np.sin(2 * np.pi * freq * seconds) for freq in (300, 700))
    assert list(tone_voice(low)) == [1.0, 0.0]
    assert list(tone_voice(high)) == [0.0, 1.0]


def test_demo_runs_offline_and_names_both_speakers(tmp_path, capsys):
    out = tmp_path / "demo"
    assert cli.main(["demo", "--out", str(out)]) == 0
    assert str(out / "brief.html") in capsys.readouterr().out
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert brief["source"]["title"].endswith("(fictional demo)")
    assert [row["speaker"] for row in brief["speakers"]] == ["Speaker 1", "Speaker 2"]
    names = {row["name"]: row["speaker"] for row in brief["names"]}
    assert names == {"Ilsa Vardane": "Speaker 1", "Oren Kestle": "Speaker 2"}
    assert len(brief["transcript"]) == len(SCRIPT)
    html = (out / "brief.html").read_text(encoding="utf-8")
    assert "Ilsa Vardane" in html and "Oren Kestle" in html
