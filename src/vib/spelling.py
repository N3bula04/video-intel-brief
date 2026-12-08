"""Conservative transcript matching for OCR caption spellings."""
import re
from collections import defaultdict
from itertools import accumulate, combinations

SIBILANTS = str.maketrans("zcxy", "sssi")
TOKEN = re.compile(r"[^\W_]+(?:[’'\-][^\W_]+)*")


def compact(text):
    return re.sub(r"[\s\-]", "", text.casefold())


def similarity(first, second):
    """Return one minus Levenshtein distance divided by the longer length."""
    if first == second:
        return 1.0
    previous = list(range(len(second) + 1))
    for index, left in enumerate(first, 1):
        current = [index]
        for column, right in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (left != right)))
        previous = current
    return 1 - previous[-1] / max(len(first), len(second))


def phonetic_key(text):
    key = compact(text).translate(SIBILANTS)
    key = re.sub(r"oo|ou|ui|[ou]", "u", key)
    key = re.sub(r"(.)\1+", r"\1", key)
    return key[:1] + re.sub(r"[aeiou]", "", key[1:])


def _same_initial(left, right):
    return left[0] == right[0] and (len(left) >= 4 or left == right)


def _alignments(first, second):
    if len(first) == len(second):
        if all(_same_initial(left, right) for left, right in zip(first, second)):
            yield first
    elif len(first) < len(second):
        joined = "".join(first)
        boundaries = set(accumulate(map(len, first[:-1])))
        # Keep OCR boundaries and test extra splits inside merged OCR words.
        extra = [index for index in range(1, len(joined)) if index not in boundaries]
        for cuts in combinations(extra, len(second) - len(first)):
            ends = [0, *sorted(boundaries.union(cuts)), len(joined)]
            parts = [joined[start:end] for start, end in zip(ends, ends[1:])]
            if all(_same_initial(left, right) and (
                phonetic_key(left) == phonetic_key(right) or similarity(left, right) >= 0.75
            ) for left, right in zip(parts, second)):
                yield parts


class TranscriptVocabulary:
    def __init__(self, transcript):
        self.exact = set()
        self.lowercase = defaultdict(set)
        self.named_forms = set()
        variants = defaultdict(lambda: defaultdict(set))
        for span in transcript:
            for text in dict.fromkeys((span.get("text"), span.get("english"))):
                if not text:
                    continue
                for phrase in re.split(r"[^\w\s’'\-]+", text):
                    tokens = TOKEN.findall(phrase)
                    for start in range(len(tokens)):
                        for length in range(1, min(3, len(tokens) - start) + 1):
                            display = " ".join(tokens[start:start + length])
                            self.exact.add(display.casefold())
                            if length == 1 and display.islower():
                                self.lowercase[display].add(span["start"])
                            if length > 1 and all(word.istitle() for word in tokens[start:start + length]):
                                self.named_forms.add(display.casefold())
                            variants[display.casefold()][display].add(span["start"])

        self.spaced = defaultdict(dict)
        self.by_initial = defaultdict(list)
        for folded, spellings in variants.items():
            tokens = tuple(compact(word) for word in folded.split())
            joined = "".join(tokens)
            distinct_times = set().union(*spellings.values())
            if len(tokens) > 1:
                self.spaced[joined].update(spellings)
            self.by_initial[joined[0]].append(
                (tokens, joined, phonetic_key(joined), len(distinct_times), spellings)
            )

    def named_form(self, text):
        return text.casefold() in self.named_forms

    def common_phrase(self, text):
        """Use repeated lowercase observations from this clip as lexical evidence."""
        words = text.casefold().split()
        return bool(words and not self.named_form(text)
                    and all(len(self.lowercase.get(word, ())) >= 2 for word in words))

    def restore_spacing(self, text, stamps):
        """Recover missing boundaries without changing any letters."""
        forms = self.spaced.get(compact(text), {})
        def splits(form):
            return frozenset(list(accumulate(len(compact(word)) for word in form.split()))[:-1])

        boundaries = {splits(form) for form in forms}
        if len(boundaries) != 1 or not splits(text) < next(iter(boundaries)):
            return None
        _, stamp, display = min((abs(time - caption), time, form)
                                for form, times in forms.items() for time in times for caption in stamps)
        seconds = int(stamp)
        time = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
        return {"from": text, "to": display, "evidence": f"transcript {time}"}

    def match(self, text, stamps, *, personal=False):
        words = tuple(compact(word) for word in text.split())
        key = compact(text)
        if (not words or not all(words) or sum(char.isalpha() for char in key) < 4
                or " ".join(text.casefold().split()) in self.exact):
            return None
        threshold = 0.85 if personal else 0.75
        phonetic = phonetic_key(key)
        best = None
        for tokens, candidate, sound, count, spellings in self.by_initial.get(key[0], ()):
            if personal and (len(tokens) != 1 or count < 2):
                continue
            alignments = list(_alignments(words, tokens))
            if not alignments and key != candidate:
                continue
            sound_match = not personal and (phonetic == sound or any(
                all(phonetic_key(left) == phonetic_key(right) for left, right in zip(parts, tokens))
                for parts in alignments
            ))
            longest = max(len(key), len(candidate))
            if not sound_match and 1 - abs(len(key) - len(candidate)) / longest < threshold:
                continue
            score = similarity(key, candidate)
            if score < threshold and not sound_match:
                continue
            distance, stamp, display = min(
                (abs(time - caption), time, display)
                for display, times in spellings.items() for time in times for caption in stamps
            )
            rank = (key != candidate, distance, -score, -count, display)
            if best is None or rank < best[0]:
                best = rank, display, stamp
        if best is None:
            return None
        _, display, stamp = best
        seconds = int(stamp)
        time = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
        return {"from": text, "to": display, "evidence": f"transcript {time}"}
