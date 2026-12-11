from collections import defaultdict

import numpy as np
import pytest

from vib import names
from vib.visual import Detection


def hit(text, stamp, x=100, y=370, width=150, height=20):
    return {"text": text, "timestamp": stamp, "confidence": 0.96, "lower_third": True,
            "frame_size": [800, 450],
            "box": [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]}


def face(stamp):
    return Detection(stamp, np.array((1.0, 0.0)), None, (300, 20, 80, 90), None)


@pytest.mark.parametrize("text", ["王小明", "陳美玲", "欧阳娜娜", "司馬光", "李 嘉 文", "约翰·史密斯", "马克・吐温"])
def test_han_names_are_accepted(text):
    assert names._caption_name(text)
    assert names._caption_name(text, allow_short=True)


@pytest.mark.parametrize("text", ["记者王小明", "交通部长", "新闻直播", "今天下雨", "香港", "王", "王小明先生在",
                                  "欧阳", "新加坡政府"])
def test_han_titles_words_and_fragments_are_rejected(text):
    assert not names._caption_name(text, allow_short=True)


def test_latin_names_are_unchanged():
    assert names._caption_name("Maya Ng", allow_short=True)
    assert not names._caption_name("Breaking News Today")


def test_han_name_card_with_role_line_attaches_to_the_face():
    frames = [[hit("陈 美 玲", stamp), hit("维德林交通局 局长", stamp, y=393, width=200)] for stamp in (1, 2)]
    observations = [face(1), face(2)]
    targets = names._caption_targets(observations, {"Person A": observations})
    roles = defaultdict(dict)
    rows = list(names._caption_names([h for frame in frames for h in frame], targets, roles))
    assert {(row["name"], row["person"]) for row in rows} == {("陈美玲", "Person A")}
    assert all(row["evidence"]["role_text"] == ["维德林交通局 局长"] for row in rows)


def test_full_width_bar_separates_name_and_role():
    rows = list(names._caption_names([hit("王小明｜维德林车站站长", stamp) for stamp in (1, 2)],
                                     defaultdict(list), defaultdict(dict)))
    assert {row["name"] for row in rows} == {"王小明"}


def test_transliterated_name_is_not_split_at_its_dot():
    rows = list(names._caption_names([hit("马克·吐温", stamp, x=40) for stamp in (1, 2)],
                                     defaultdict(list), defaultdict(dict)))
    assert {row["name"] for row in rows} == {"马克·吐温"}
