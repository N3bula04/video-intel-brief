"""Estimate anonymous within-video associations from timing and mouth activity."""

from collections import defaultdict

import numpy as np

from .visual import _box_area, prominent_faces

MIN_MARGIN = 0.1
SMOOTH_RADIUS = 0.375
MIN_SPEECH = 10
MIN_DOMINANT_SECONDS = 8
MAIN_FACE_AREA_RATIO = 0.35
ON_SCREEN_WEIGHT = 0.70
CAPTION_WEIGHT = 0.55
INTRO_WEIGHT = 0.90
MIN_LIFT = 1.2
FULL_PRESENCE_ADVANTAGE = 0.50
MIN_CAPTION_OVERLAP = 1.25
FULL_CAPTION_OVERLAP = 2.5
CAPTION_ONSET_WINDOW = 2.0
VOICEOVER_DISCOUNT = 0.25


def _change(first, second):
    return float(np.abs(second.astype(float) - first).mean())


def _robust_z(values, noise_floor):
    centered = values - np.median(values)
    scale = max(1.4826 * np.median(np.abs(centered)), noise_floor)
    return np.clip(centered / scale, -8, 8)


def _mouth_features(detections):
    by_stamp = {}
    for row in detections:
        # A group with two detections in one frame has no unique mouth sample there.
        by_stamp[row.stamp] = None if row.stamp in by_stamp else row
    samples = sorted((row for row in by_stamp.values() if row is not None and row.mouth is not None),
                     key=lambda row: row.stamp)
    intervals, changes, profiles = [], [], []
    for first, second in zip(samples, samples[1:]):
        if not 0 < second.stamp - first.stamp <= 0.52:
            continue
        change = _change(first.mouth, second.mouth)
        reference = getattr(first, "reference", None)
        following = getattr(second, "reference", None)
        if reference is not None and following is not None:
            change = max(0, change - _change(reference, following))
        intervals.append((first.stamp, second.stamp))
        changes.append(change)
        # The central columns capture the lip opening with less cheek motion.
        columns = second.mouth.shape[1]
        center = second.mouth[:, columns // 4:columns - columns // 4]
        profiles.append((np.var(second.mouth.mean(axis=1)) + np.var(center.mean(axis=1))) / 2)
    if not intervals:
        return []
    activity = (0.5 * _robust_z(np.array(changes), 0.015)
                + 0.5 * _robust_z(np.array(profiles), 0.001))
    return [(start, end, float(value), change)
            for (start, end), value, change in zip(intervals, activity, changes)]


def mouth_motion(detections):
    return [(start, end, activity) for start, end, activity, _ in _mouth_features(detections)]


def _speech_mask(midpoints, speech):
    mask = np.zeros(len(midpoints), dtype=bool)
    for start, end in speech:
        mask |= (start <= midpoints) & (midpoints < end)
    return mask


def _smooth(starts, ends, activity):
    # Average adjacent pairs at the dense sampling rate, without crossing gaps.
    smoothed = activity.copy()
    weights = np.ones(len(activity))
    adjacent = ((starts[1:] == ends[:-1])
                & ((starts[1:] + ends[1:] - starts[:-1] - ends[:-1]) / 2 <= SMOOTH_RADIUS))
    smoothed[1:] += activity[:-1] * adjacent
    smoothed[:-1] += activity[1:] * adjacent
    weights[1:] += adjacent
    weights[:-1] += adjacent
    return smoothed / weights


def _evidence(motion, speech, other_speech):
    starts, ends, activity, changes = np.asarray(motion, dtype=float).reshape(-1, 4).T
    midpoint = (starts + ends) / 2
    target = _speech_mask(midpoint, speech)
    other = _speech_mask(midpoint, other_speech)
    active = target & ~other
    comparison = other & ~target if other_speech else ~target
    selected = active | comparison
    overlap = float((ends - starts)[active].sum())
    baseline = float((ends - starts)[comparison].sum())
    result = {"correlation": 0.0, "p_value": None, "score": 0.0,
              "sample_count": int(selected.sum()), "active_samples": int(active.sum()),
              "overlap_seconds": overlap, "baseline_seconds": baseline, "motion_ratio": None,
              "reason": "insufficient overlap or comparison samples"}
    if overlap < 3 or baseline < 1 or active.sum() < 6 or comparison.sum() < 4:
        if not active.any() and (target & other).any():
            result["reason"] = "ambiguous face or speaker"
        return result
    result["motion_ratio"] = float((changes[active].mean() + 0.01) / (changes[comparison].mean() + 0.01))
    activity = _smooth(starts, ends, activity)
    if np.ptp(activity[selected]) < 0.5:
        result["reason"] = "insufficient mouth activity"
        return result

    # Shift activity over all observed samples, retaining pauses and the spacing
    # between turns. Recompute the variance on the selected samples at each shift.
    centered = activity - activity.mean()
    labels = active.astype(float) - selected * active.sum() / selected.sum()

    def shifted_sum(values, weights):
        return np.fft.irfft(np.fft.rfft(values) * np.fft.rfft(weights).conj(), n=len(values))

    sums = shifted_sum(centered, selected)
    variance = shifted_sum(centered ** 2, selected) - sums ** 2 / selected.sum()
    denominator = np.sqrt(np.maximum(0, variance)) * np.linalg.norm(labels)
    numerator = shifted_sum(centered, labels)
    correlations = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                             where=denominator > 1e-12)
    correlation = float(np.clip(correlations[0], -1, 1))
    offsets = np.arange(1, len(labels))
    if len(offsets) > 499:
        offsets = np.random.default_rng(0).choice(offsets, 499, replace=False)
    p_value = float((1 + np.count_nonzero(correlations[offsets] >= correlation - 1e-12)) / (1 + len(offsets)))
    result.update(correlation=correlation, p_value=p_value,
                  score=max(0, correlation) * (1 - p_value),
                  reason=None if correlation > 0 and p_value <= 0.05
                  else "positive mouth correlation not significant")
    return result


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + 1e-8:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _overlap(starts, ends, intervals):
    seconds = np.zeros(len(starts))
    for start, end in intervals:
        seconds += np.maximum(0, np.minimum(ends, end) - np.maximum(starts, start))
    return seconds


def _dominant_frames(detections, observations, duration):
    labels = defaultdict(set)
    for person, rows in detections.items():
        for row in rows:
            if _box_area(getattr(row, "bbox", None)):
                labels[row.stamp, tuple(row.bbox)].add(person)
    frames = defaultdict(list)
    rows = observations if observations is not None else (
        row for group in detections.values() for row in group
    )
    for row in rows:
        if _box_area(getattr(row, "bbox", None)):
            frames[row.stamp].append(row)
    stamps = np.array(sorted(frames), dtype=float)
    if len(stamps) < 2:
        return stamps[:0], stamps[:0], np.array([], dtype=object)
    interval = np.median(np.diff(stamps))
    prominent = [prominent_faces(frames[stamp]) for stamp in stamps]
    areas = np.array([max(_box_area(row.bbox) for row in rows) for rows in prominent])
    minimum = MAIN_FACE_AREA_RATIO * np.percentile(areas, 75)
    # A hit represents at most one sampling interval, even across long gaps.
    ends = np.maximum(stamps, np.minimum(stamps + interval, np.r_[stamps[1:], duration]))
    keep = areas >= minimum
    owners = []
    for rows in prominent:
        first = rows[0]
        people = labels[first.stamp, tuple(first.bbox)]
        owners.append(next(iter(people)) if len(people) == len(rows) == 1 else None)
    return stamps[keep], ends[keep], np.array(owners, dtype=object)[keep]


def _caption_evidence(events, speech, others):
    seconds = at_onset = during_turn = 0.0
    for start, end in events:
        starts, ends = np.array([start]), np.array([end])
        own = float(_overlap(starts, ends, speech)[0])
        competing = float(_overlap(starts, ends, others)[0])
        if own < MIN_CAPTION_OVERLAP or own <= competing or own < (end - start) / 2:
            continue
        seconds += own
        # Lower thirds introduced near a turn boundary carry more weight.
        # During an ongoing turn, the caption can be introducing someone else.
        onset = any(start - CAPTION_ONSET_WINDOW <= left < end and right > start
                    for left, right in speech)
        support = own * (1 - competing / (end - start))
        if onset:
            at_onset += support
        else:
            during_turn += support
    weighted = at_onset + VOICEOVER_DISCOUNT * min(during_turn, FULL_CAPTION_OVERLAP)
    return seconds, CAPTION_WEIGHT * min(1, weighted / FULL_CAPTION_OVERLAP)


def link_speakers(transcript, speakers, detections_by_person, threshold=0.5, *,
                  caption_events=(), intro_matches=(), signoff_matches=(), observations=None, duration=None):
    people = sorted(detections_by_person)
    motion = {person: _mouth_features(detections_by_person[person]) for person in people}
    speech = {entry["speaker"]: [] for entry in speakers or []}
    for span in transcript:
        if span.get("speaker") in speech:
            speech[span["speaker"]].append((span["start"], span["end"]))
    speech = {speaker: _union(spans) for speaker, spans in speech.items()}
    speech_seconds = {speaker: sum(end - start for start, end in spans)
                      for speaker, spans in speech.items()}
    if duration is None:
        duration = max(max((span["end"] for span in transcript), default=0),
                       max((row.stamp for rows in detections_by_person.values() for row in rows), default=0))
    duration = float(duration)
    starts, ends, owners = _dominant_frames(detections_by_person, observations, duration)
    masks = {person: owners == person for person in people}
    visible = {person: float((ends - starts)[mask].sum()) for person, mask in masks.items()}
    captions = defaultdict(list)
    for person, start, end in caption_events:
        captions[person].append((start, end))
    intro_matches = set(intro_matches)
    signoff_matches = set(signoff_matches)
    evidence = {}
    for speaker, turns in speech.items():
        others = _union(interval for name, spans in speech.items() if name != speaker for interval in spans)
        shared = _union((max(start, left), min(end, right)) for start, end in turns
                        for left, right in others if start < right and left < end)
        overlaps = np.maximum(0, _overlap(starts, ends, turns) - _overlap(starts, ends, shared))
        seconds = float(overlaps.sum())
        coverage = seconds / max(speech_seconds[speaker], 1e-8)
        candidates = evidence[speaker] = {}
        for person, mask in masks.items():
            dominant = float(overlaps[mask].sum())
            presence = dominant / seconds if seconds else 0.0
            rate = visible[person] / max(duration, 1e-8)
            lift = presence / rate if rate else 0.0
            caption_seconds, caption_score = _caption_evidence(_union(captions[person]), turns, others)
            candidates[person] = {**_evidence(motion[person], turns, others), "signals": {
                "presence": presence, "coverage": coverage, "lift": lift,
                "caption_seconds": caption_seconds, "intro_match": (speaker, person) in intro_matches,
                "mouth_confidence": 0.0, "dominant_seconds": dominant,
            }, "caption_score": caption_score}

    for speaker, candidates in evidence.items():
        for person, row in candidates.items():
            signals = row["signals"]
            others = [other[person] for name, other in evidence.items() if name != speaker]
            motion_runner_up = max([0] + [other["correlation"] for other in others]
                                   + [other["correlation"] for name, other in candidates.items() if name != person])
            if row["reason"] is None:
                # Preserve the original mouth effect size, significance and separation formula.
                signals["mouth_confidence"] = float(np.sqrt(max(0, row["correlation"])) * (1 - row["p_value"])
                    * np.clip((row["correlation"] - motion_runner_up) / (2 * MIN_MARGIN), 0, 1))
            comparison_seconds = sum(other[person]["signals"]["coverage"] * speech_seconds[name]
                                     for name, other in evidence.items() if name != speaker)
            comparison = sum(other["signals"]["dominant_seconds"] for other in others)
            if not comparison_seconds and not others:
                comparison_seconds = float((ends - starts).sum()) - signals["coverage"] * speech_seconds[speaker]
                comparison = visible[person] - signals["dominant_seconds"]
            other_share = comparison / comparison_seconds if comparison_seconds > 1e-8 else (
                visible[person] / max(duration, 1e-8)
            )
            advantage = signals["presence"] - other_share
            on_screen = 0.0
            majority_visible = signals["dominant_seconds"] >= speech_seconds[speaker] / 2
            short_captioned_turn = (majority_visible
                                    and row["caption_score"] > CAPTION_WEIGHT * VOICEOVER_DISCOUNT)
            if (signals["lift"] >= MIN_LIFT
                    and (signals["dominant_seconds"] >= MIN_DOMINANT_SECONDS or short_captioned_turn)):
                on_screen = ON_SCREEN_WEIGHT * float(np.clip(advantage / FULL_PRESENCE_ADVANTAGE, 0, 1))
            # A transient close-up can boost presence among sampled frames while
            # accounting for very little of the speaker's actual airtime.
            if captions[person] and not majority_visible:
                on_screen *= min(1, 2 * signals["dominant_seconds"] / speech_seconds[speaker])
            signoff = ((speaker, person) in signoff_matches
                       and (on_screen > 0 or signals["mouth_confidence"] > 0))
            strengths = {
                "on_screen": on_screen, "caption": row.pop("caption_score"),
                "self_intro": INTRO_WEIGHT if signals["intro_match"] else 0.0,
                "mouth_motion": signals["mouth_confidence"],
                "sign_off": CAPTION_WEIGHT / 2 if signoff else 0.0,
            }
            row["method"] = [method for method, weight in strengths.items() if weight > 0]
            # Noisy-or combines capped evidence into a ranking score.
            row["confidence"] = float(1 - np.prod([1 - weight for weight in strengths.values()]))

    eligible = {}
    competitors = {}
    for speaker, candidates in evidence.items():
        for person, row in candidates.items():
            confidence = row["confidence"]
            face_margin = confidence - max((other["confidence"] for name, other in candidates.items()
                                            if name != person), default=0)
            speaker_margin = confidence - max((other[person]["confidence"] for name, other in evidence.items()
                                               if name != speaker), default=0)
            if speech_seconds[speaker] < MIN_SPEECH and not (
                row["signals"]["intro_match"] or row["signals"]["caption_seconds"]
            ):
                reason = "too little speech"
            elif not row["method"]:
                reason = ("ambiguous face or speaker" if row["reason"] == "ambiguous face or speaker"
                          else "insufficient on-screen timing or mouth-motion evidence")
            elif row["method"] == ["caption"]:
                reason = "caption timing has no corroboration"
            else:
                competitors[speaker, person] = confidence
                reason = "confidence below threshold" if confidence < threshold else "ambiguous face or speaker"
                if confidence >= threshold:
                    eligible[speaker, person] = row
            row.update(reason=reason, face_margin=face_margin, speaker_margin=speaker_margin)

    # Resolve clear pairs first. Their endpoints cannot compete for later pairs.
    assigned = {}
    claimed = set()
    while eligible:
        by_speaker = defaultdict(list)
        by_person = defaultdict(list)
        for (speaker, person), score in competitors.items():
            by_speaker[speaker].append((person, score))
            by_person[person].append((speaker, score))
        accepted = []
        for (speaker, person), row in eligible.items():
            confidence = row["confidence"]
            face_margin = confidence - max((score for face, score in by_speaker[speaker]
                                            if face != person), default=0)
            speaker_margin = confidence - max((score for voice, score in by_person[person]
                                               if voice != speaker), default=0)
            if min(face_margin, speaker_margin) >= MIN_MARGIN:
                row.update(reason=None, face_margin=face_margin, speaker_margin=speaker_margin)
                accepted.append((speaker, person))
        if not accepted:
            break
        assigned.update(accepted)
        claimed.update(person for _, person in accepted)
        eligible = {pair: row for pair, row in eligible.items()
                    if pair[0] not in assigned and pair[1] not in claimed}
        competitors = {pair: score for pair, score in competitors.items()
                       if pair[0] not in assigned and pair[1] not in claimed}
    links = []
    for speaker, candidates in evidence.items():
        person = assigned.get(speaker)
        best_person = person or max(candidates, key=lambda face: (
            candidates[face]["confidence"], candidates[face]["score"], candidates[face]["overlap_seconds"]
        ), default=None)
        best = candidates.get(best_person,
            {"confidence": 0.0, "overlap_seconds": 0.0, "correlation": 0.0, "p_value": None,
                     "motion_ratio": None, "method": [], "signals": {
                         "presence": 0.0, "coverage": 0.0, "lift": 0.0, "caption_seconds": 0.0,
                         "intro_match": False, "mouth_confidence": 0.0, "dominant_seconds": 0.0,
                     }, "face_margin": 0.0, "speaker_margin": 0.0,
                     "reason": "no retained face observations"})
        if person is None and best_person in claimed and best["method"] != ["caption"]:
            best = {**best, "reason": "face assigned to another speaker"}
        tentative = (best["method"] == ["caption"] or
                     ("caption" in best["method"] and best["reason"] == "confidence below threshold"))
        status = "linked" if person else "possible" if tentative else "unlinked"
        links.append({"speaker": speaker, "person": person, "status": status,
                      **({"possible_person": best_person} if status == "possible" else {}),
                      "candidates": candidates, **best})
    return links
