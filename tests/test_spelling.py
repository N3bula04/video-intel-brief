import pytest

from vib.spelling import TranscriptVocabulary, phonetic_key, similarity


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("QFjooze", "QF Juice", "qfjs"),
    ("Frouddy", "Froodie", "frd"),
    ("Avxxel", "Avzel", "avsl"),
])
def test_phonetic_key(first, second, expected):
    assert phonetic_key(first) == phonetic_key(second) == expected


def test_similarity_is_normalized_edit_distance():
    assert similarity("annabell", "annabelle") == 1 - 1 / 9
    assert similarity("abcde", "axcye") == 0.6


def test_vocabulary_prefers_nearest_matching_transcript_spelling():
    vocabulary = TranscriptVocabulary([
        {"text": "Velo Craft Labs", "start": 50},
        {"text": "Vela Craft Labs", "start": 5},
    ])
    assert vocabulary.match("VeloCraftLubs", [49]) == {
        "from": "VeloCraftLubs", "to": "Velo Craft Labs", "evidence": "transcript 00:00:50",
    }


def test_vocabulary_does_not_count_the_same_span_twice_for_names():
    vocabulary = TranscriptVocabulary([{"text": "Annabelle", "english": "Annabelle", "start": 1}])
    assert vocabulary.match("Annabell", [1], personal=True) is None


def test_vocabulary_preserves_initials_and_short_tokens():
    vocabulary = TranscriptVocabulary([{"text": "Kivro Corp. QL Juice. Orange.", "start": 1}])
    assert vocabulary.match("Civro Corp", [1]) is None
    assert vocabulary.match("QF Jooze", [1]) is None
    assert vocabulary.match("Org", [1]) is None


def test_exact_spacing_recovers_short_affiliation_tokens():
    vocabulary = TranscriptVocabulary([{"text": "Our studio is ZX Loom.", "start": 1}])
    assert vocabulary.restore_spacing("ZXLoom", [1])["to"] == "ZX Loom"
