"""Extract English transcript entities with a conservative offline fallback."""
import re
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GROUPS = ("People-names", "Places", "Organisations", "Dates", "Other")
LABELS = {"PERSON": "People-names", "GPE": "Places", "LOC": "Places", "ORG": "Organisations",
          "DATE": "Dates", "TIME": "Dates"}
STOP_WORDS = ENGLISH_STOP_WORDS | set(
    "hello hi hey so why what well yes no maybe okay ok thanks thank please sure oh ah uh um "
    "wow hmm right yeah yep nope greetings welcome goodbye bye cheers anyway actually good "
    "morning afternoon evening great nice today tomorrow yesterday alright i ve don didn "
    "let tell listen look think know want need go going get got come came say said".split()
)
CAPITALIZED = re.compile(r"\b[A-Z][\w’'-]*(?:[ \t]+[A-Z][\w’'-]*)*\b")
DATE = re.compile(
    r"\b(?:(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|\s+\d{4})?"
    r"|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|(?:19|20)\d{2})\b", re.I,
)


@lru_cache(maxsize=1)
def _load_nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def _fallback(text, grouped):
    dates = [match for match in DATE.finditer(text) if match.group() != "may"]
    grouped["Dates"].extend(match.group() for match in dates)
    without_dates = text
    for match in reversed(dates):
        without_dates = without_dates[:match.start()] + " " + without_dates[match.end():]
    for match in CAPITALIZED.finditer(without_dates):
        words = match.group().split()
        while words and words[0].casefold().split("'")[0].split("’")[0] in STOP_WORDS:
            words.pop(0)
        if words:
            grouped["Other"].append(" ".join(words))


def extract_entities(text: str) -> dict:
    grouped = {group: [] for group in GROUPS}
    if not text.strip():
        return grouped
    try:
        nlp = _load_nlp()
        # Stay below spaCy's document limit even for long videos.
        for start in range(0, len(text), 50000):
            for entity in nlp(text[start:start + 50000]).ents:
                grouped[LABELS.get(entity.label_, "Other")].append(entity.text)
    except Exception:
        grouped = {group: [] for group in GROUPS}
        _fallback(text, grouped)
    return {group: list(dict.fromkeys(values)) for group, values in grouped.items()}
