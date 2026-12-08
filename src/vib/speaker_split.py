"""Split a mixed voice cluster using independent visual and acoustic evidence."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from .linking import CAPTION_ONSET_WINDOW, MIN_CAPTION_OVERLAP, _dominant_frames, _overlap, _union
from .speakers import DISTANCE_THRESHOLD, MIN_SPEAKER_SECONDS, SAMPLE_RATE, _span_groups

MIN_ANCHOR_SECONDS = 15
MIN_ANCHOR_SEGMENTS = 3
MIN_PART_SECONDS = 15
MIN_WINDOW_SHARE = 0.10
MIN_SEED_DISTANCE = 0.20
MIN_SILHOUETTE = 0.12
AMBIGUOUS_MARGIN = 0.05


def _anchors(spans, detections, observations, duration, caption_events):
    starts, ends, owners = _dominant_frames(detections, observations, duration)
    face_masks = {person: owners == person for person in sorted(detections)}
    by_speaker = defaultdict(list)
    for span in spans:
        by_speaker[span.get("speaker")].append((span["start"], span["end"]))
    competing = {speaker: _union(turn for other, turns in by_speaker.items()
                                 if other != speaker and other is not None for turn in turns)
                 for speaker in by_speaker}
    anchors = []
    for span in spans:
        start, end = span["start"], span["end"]
        captions = set()
        for person, left, right in caption_events:
            overlap = min(end, right) - max(start, left)
            if overlap <= 0:
                continue
            # An ongoing segment needs substantial actual caption overlap.
            if overlap < (right - left) / 2 and not left - CAPTION_ONSET_WINDOW <= start < right:
                continue
            other = sum(max(0, min(right, b) - max(left, a))
                        for a, b in competing[span.get("speaker")])
            if other < overlap and other < (right - left) / 2:
                captions.add(person)
        if captions:
            anchors.append(next(iter(captions)) if len(captions) == 1 else None)
            continue
        seconds = _overlap(starts, ends, [(start, end)])
        anchors.append(next((person for person, mask in face_masks.items()
                             if seconds[mask].sum() > (end - start) / 2), None))
    return anchors


def _window_owners(windows, spans):
    """Attribute each overlapping window to the segment with the most speech in it."""
    starts, ends = windows.T
    owners = np.full(len(windows), -1, dtype=int)
    best = np.zeros(len(windows), dtype=int)
    for i, (left, right) in enumerate(spans):
        indices = np.arange(np.searchsorted(ends, left, side="right"), np.searchsorted(starts, right))
        overlap = np.minimum(ends[indices], right) - np.maximum(starts[indices], left)
        better = overlap > best[indices]
        owners[indices[better]] = i
        best[indices[better]] = overlap[better]
    return owners


def validate_speaker_clusters(transcript, speakers, windows, vectors, detections, *,
                              observations=None, duration, caption_events=(),
                              min_speaker_seconds=MIN_SPEAKER_SECONDS):
    """Merge unresolved automatic clusters using directional spread and BIC."""
    if not speakers or len(speakers) < 2 or not len(windows):
        return speakers, None
    spans = sorted((span for span in transcript if span.get("speaker")),
                   key=lambda span: (span["start"], span["end"]))
    samples = [(round(span["start"] * SAMPLE_RATE), round(span["end"] * SAMPLE_RATE))
               for span in spans]
    owners = _window_owners(np.asarray(windows), samples)
    mask = owners >= 0
    vectors = np.asarray(vectors)[mask]
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    labels = np.array([spans[i]["speaker"] for i in owners[mask]])
    support = defaultdict(lambda: defaultdict(float))
    airtime = defaultdict(float)
    anchors = _anchors(spans, detections, observations, duration, caption_events)
    for span, person in zip(spans, anchors):
        seconds = max(0, span["end"] - span["start"])
        airtime[span["speaker"]] += seconds
        if person:
            support[span["speaker"]][person] += seconds

    groups = {}
    for row in speakers:
        speaker = row["speaker"]
        members = unit[labels == speaker]
        if len(members):
            groups[speaker] = (members.sum(axis=0), len(members))
    spreads = [1 - np.linalg.norm(total) / count for total, count in groups.values() if count > 1]
    floor = max(float(np.median(spreads)) if spreads else 0, 1e-9)
    protected = {label: {person for person, seconds in support[label].items()
                         if seconds >= MIN_CAPTION_OVERLAP and seconds > airtime[label] / 2}
                 for label in groups}
    mapping = {row["speaker"]: row["speaker"] for row in speakers}
    while len(groups) > 1:
        best = None
        norms = {label: np.linalg.norm(total) for label, (total, _) in groups.items()}
        for a, b in combinations(groups, 2):
            sa, na = groups[a]
            sb, nb = groups[b]
            aa, ab = norms[a], norms[b]
            pa, pb = protected[a], protected[b]
            if min(aa, ab) <= 1e-12 or (pa and pb and pa.isdisjoint(pb)):
                continue
            gap = max(0, 1 - (sa @ sb) / (aa * ab))
            radius_a = np.sqrt(max(1 - aa / na, floor))
            radius_b = np.sqrt(max(1 - ab / nb, floor))
            overlap = gap <= (radius_a + radius_b) ** 2
            shared_face = bool(pa & pb)
            short_fragment = (shared_face and min(airtime[a], airtime[b]) < min_speaker_seconds
                              and gap <= DISTANCE_THRESHOLD)
            if not overlap and not short_fragment:
                continue
            # Adjacent windows share half their audio. Compare the two-centroid
            # improvement against a BIC penalty per embedding dimension.
            n = max(2, (na + nb) / 2)
            separate = max(floor * (na + nb), na + nb - aa - ab)
            loss = max(0, aa + ab - np.linalg.norm(sa + sb))
            gain = n * np.log1p(loss / separate)
            penalty = np.log(n)
            # A shared, dominant visual anchor can resolve overlapping voice
            # models even when a channel or delivery change improves the fit.
            if shared_face or gain <= penalty:
                rank = (gain - penalty, gap, a, b)
                if best is None or rank < best:
                    best = rank
        if best is None:
            break
        _, _, a, b = best
        sa, na = groups[a]
        sb, nb = groups.pop(b)
        groups[a] = (sa + sb, na + nb)
        protected[a].update(protected.pop(b))
        airtime[a] += airtime[b]
        for original, merged in mapping.items():
            if merged == b:
                mapping[original] = a

    removed = sum(old != new for old, new in mapping.items())
    if not removed:
        return speakers, None
    totals = defaultdict(float)
    rows = {row["speaker"]: row for row in speakers}
    for span in spans:
        speaker = mapping[span["speaker"]]
        span["speaker"] = speaker
        totals[speaker] += max(0, span["end"] - span["start"])
    for speaker in rows:
        if mapping[speaker] == speaker:
            totals.setdefault(speaker, rows[speaker]["speaking_time"])
    return ([dict(rows[speaker], speaking_time=seconds) for speaker, seconds in totals.items()],
            f"Combined {removed} acoustically overlapping speaker clusters.")


def _proposal(people, seeds, anchored_time, durations, spans, windows, unit, owners):
    centroids = [seeds[person] for person in people]
    gaps = 1 - cosine_similarity(centroids)
    distance = min(gaps[i, j] for i, j in combinations(range(len(people)), 2))
    stats = {"anchors": list(people), "seed_distance": float(distance)}
    if distance < MIN_SEED_DISTANCE:
        return stats, "seed centroids too close", None

    similarities = cosine_similarity(unit, centroids)
    ranked = np.argsort(-similarities, axis=1, kind="stable")
    votes = ranked[:, 0].copy()
    best_two = np.take_along_axis(similarities, ranked[:, :2], axis=1)
    fallback = max(range(len(people)), key=lambda i: anchored_time[people[i]])
    votes[best_two[:, 0] - best_two[:, 1] < AMBIGUOUS_MARGIN] = fallback
    labels = np.asarray(_span_groups(spans, windows.tolist(), windows.mean(axis=1), votes))
    # Validate the final segment assignment, including ambiguous-window fallback.
    window_labels = labels[owners]
    seconds = np.bincount(labels, weights=durations, minlength=len(people))
    counts = np.bincount(window_labels, minlength=len(people))
    stats.update(seconds=seconds.tolist(), windows=counts.tolist())
    if min(seconds) < MIN_PART_SECONDS or min(counts) < MIN_WINDOW_SHARE * len(unit):
        return stats, "a proposed part was too small", None
    if len(unit) <= len(people):
        return stats, "too few voice windows", None

    silhouette = silhouette_score(unit, window_labels, metric="cosine")
    stats["silhouette"] = float(silhouette)
    if silhouette < MIN_SILHOUETTE:
        return stats, "weak voice separation", None
    if len(people) == 3:
        for i, j in combinations(range(len(people)), 2):
            mask = (window_labels == i) | (window_labels == j)
            if mask.sum() <= 2 or silhouette_score(unit[mask], window_labels[mask],
                                                   metric="cosine") < MIN_SILHOUETTE:
                return stats, "weak pairwise voice separation", None
    return stats, None, labels


def split_mixed_speakers(transcript, speakers, windows, vectors, detections, *,
                         observations=None, duration, caption_events=()):
    """Return transcript, speaker rows, note and diagnostics without mutating inputs."""
    if not speakers or not detections or not len(windows):
        return transcript, speakers, None, []
    order = sorted(range(len(transcript)), key=lambda i: (transcript[i]["start"], transcript[i]["end"]))
    spans = [transcript[i] for i in order]
    samples = np.array([(round(span["start"] * SAMPLE_RATE), round(span["end"] * SAMPLE_RATE))
                        for span in spans], dtype=int).reshape(-1, 2)
    durations = np.array([max(0, span["end"] - span["start"]) for span in spans])
    anchors = np.asarray(_anchors(spans, detections, observations, duration, caption_events), dtype=object)
    windows = np.asarray(windows)
    vectors = np.asarray(vectors)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    owners = _window_owners(windows, samples)
    voice_labels = np.array([span.get("speaker") for span in spans], dtype=object)
    notes, diagnostics, changes, totals = [], [], {}, {}
    used = {row["speaker"] for row in speakers} | set(voice_labels)
    next_label = 1
    for row in speakers:
        speaker = row["speaker"]
        indices = np.flatnonzero(voice_labels == speaker)
        if durations[indices].sum() < 2 * MIN_PART_SECONDS:
            continue
        times = {}
        for person in sorted(set(anchors[indices]) - {None}):
            anchored = indices[anchors[indices] == person]
            seconds = durations[anchored].sum()
            if len(anchored) >= MIN_ANCHOR_SEGMENTS and seconds >= MIN_ANCHOR_SECONDS:
                times[person] = seconds
        if len(times) < 2:
            continue

        mask = np.isin(owners, indices)
        local_windows, local_unit, local_owners = windows[mask], unit[mask], owners[mask]
        contained = ((local_windows[:, 0] >= samples[local_owners, 0])
                     & (local_windows[:, 1] <= samples[local_owners, 1]))
        seeds = {}
        for person in times:
            selected = local_unit[contained & (anchors[local_owners] == person)]
            if len(selected) and np.linalg.norm(mean := selected.mean(axis=0)) > 1e-12:
                seeds[person] = mean
        trials = []
        for size in (3, 2):
            for people in combinations(seeds, size):
                trials.append(_proposal(people, seeds, times, durations[indices], samples[indices],
                                        local_windows, local_unit, np.searchsorted(indices, local_owners)))
            if any(reason is None for _, reason, _ in trials):
                break
        accepted = [trial for trial in trials if trial[1] is None]
        chosen = max(accepted, key=lambda trial: (trial[0]["silhouette"], trial[0]["seed_distance"]),
                     default=None)
        for trial in trials:
            stats, reason, _ = trial
            diagnostics.append(dict(stats, speaker=speaker, reason=reason, selected=chosen is trial))
        if chosen is None:
            reason = (max(trials, key=lambda trial: trial[0]["seed_distance"])[1]
                      if trials else "too few contained voice windows")
            notes.append(f"{speaker} spans multiple on-screen people but was kept together ({reason}).")
            continue

        stats, _, labels = chosen
        ranked = sorted(range(len(stats["seconds"])), key=lambda i: -stats["seconds"][i])
        names = {ranked[0]: speaker}
        for group in ranked[1:]:
            while f"Speaker {next_label}" in used:
                next_label += 1
            name = f"Speaker {next_label}"
            used.add(name)
            names[group] = name
        for group, name in names.items():
            totals[name] = stats["seconds"][group]
        changes.update((order[index], names[label]) for index, label in zip(indices, labels))
        joined = " and ".join(names.values()) if len(names) == 2 else (
            ", ".join(list(names.values())[:-1]) + " and " + list(names.values())[-1])
        notes.append(f"{speaker} was split into {joined} using on-screen anchors and voice embeddings.")

    if not changes:
        return transcript, speakers, " ".join(notes) or None, diagnostics
    updated = [dict(span, speaker=changes[i]) if i in changes else span for i, span in enumerate(transcript)]
    rows = {row["speaker"]: row for row in speakers}
    rows.update((name, {**rows.get(name, {}), "speaker": name, "speaking_time": seconds})
                for name, seconds in totals.items())
    # Diarization orders labels by their first transcript appearance.
    ordered_names = dict.fromkeys(updated[i].get("speaker") for i in order)
    ordered_names.update(dict.fromkeys(rows))
    return updated, [rows[name] for name in ordered_names if name in rows], " ".join(notes), diagnostics
