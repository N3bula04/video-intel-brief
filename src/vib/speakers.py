"""Cluster voice embeddings locally, using anonymous labels scoped to one run."""
import os
import tempfile
from bisect import bisect_left, bisect_right
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from .names import introduction_pair

SAMPLE_RATE = 16000
MIN_AUDIO = int(0.8 * SAMPLE_RATE)
DISTANCE_THRESHOLD = 0.55
MIN_SPEAKER_SECONDS = 10.0
MERGE_DISTANCE = 0.7


def load_embedder():
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    np.random.seed(0)
    torch.manual_seed(0)
    root = Path(os.environ.get("VIB_MODEL_DIR") or Path.home() / ".cache" / "vib").expanduser()
    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(root / "ecapa"),
        run_opts={"device": "cpu"},
        # Windows refuses symlinks without Developer Mode or admin rights.
        local_strategy=LocalStrategy.COPY if os.name == "nt" else LocalStrategy.SYMLINK,
    )

    def embed(samples):
        with torch.inference_mode():
            return model.encode_batch(torch.from_numpy(samples).unsqueeze(0)).cpu().numpy()

    return embed


def _speaker_merges(groups, durations, vectors, min_speaker_seconds, distance):
    totals = {}
    for group, duration in zip(groups, durations):
        totals[group] = totals.get(group, 0.0) + duration
    share_cutoff = 0.05 * sum(totals.values())
    cutoff = max(min_speaker_seconds, share_cutoff)
    anchors = [group for group in totals if totals[group] >= cutoff]
    if not anchors:
        anchors = [max(totals, key=totals.get)]
    tiny = sorted((group for group in totals if group not in anchors), key=totals.get, reverse=True)
    members = {group: [] for group in totals}
    for index, vector in vectors.items():
        members[groups[index]].append(vector / np.linalg.norm(vector))
    centroids = {group: np.mean(embeddings, axis=0) for group, embeddings in members.items()}
    established = tuple(anchors)
    merges = {}
    retained = []
    for group in tiny:
        distances = 1 - cosine_similarity([centroids[group]], [centroids[item] for item in anchors])[0]
        nearest = int(distances.argmin())
        if distances[nearest] < distance:
            merges[group] = anchors[nearest]
            continue
        if totals[group] < min(min_speaker_seconds, share_cutoff):
            # A centroid can obscure a recurring voice in a varied recording.
            # Require every short-cluster window to match an actual window
            # from the same established cluster under the usual distance cap.
            exemplar_distances = [
                (1 - cosine_similarity(members[group], members[anchor])).min(axis=1).max()
                for anchor in established
            ]
            nearest = int(np.argmin(exemplar_distances))
            if exemplar_distances[nearest] < distance:
                merges[group] = established[nearest]
                continue
        retained.append(group)
        anchors.append(group)
    return merges, retained


def _speech_ranges(spans):
    ranges = []
    for start, end in spans:
        if end <= start:
            continue
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
        else:
            ranges.append((start, end))
    return ranges


def _overlaps(start, end, ranges, starts, ends):
    for i in range(bisect_right(ends, start), bisect_left(starts, end)):
        left, right = ranges[i]
        yield i, max(0, min(end, right) - max(start, left))


def _cluster(matrix, count):
    if len(matrix) == 1 or count == 1:
        return np.zeros(len(matrix), dtype=int)
    return AgglomerativeClustering(
        n_clusters=count, metric="cosine", linkage="average",
        distance_threshold=DISTANCE_THRESHOLD if count is None else None,
    ).fit_predict(matrix)


def _span_groups(spans, windows, centers, labels):
    starts, ends = zip(*windows)
    groups = []
    for start, end in spans:
        votes = {}
        for i, overlap in _overlaps(start, end, windows, starts, ends):
            if overlap:
                label = labels[i]
                votes[label] = votes.get(label, 0) + overlap
        if votes:
            groups.append(max(votes, key=votes.get))
        else:
            center = (start + end) / 2
            i = bisect_left(centers, center)
            nearest = min(range(max(0, i - 1), min(len(centers), i + 1)),
                          key=lambda j: abs(centers[j] - center))
            groups.append(labels[nearest])
    return groups


def _intro_seeded_labels(unit, windows, introductions):
    seeds = []
    for stamp in introductions:
        rows = [vector for (start, end), vector in zip(windows, unit)
                if start >= stamp * SAMPLE_RATE and end <= (stamp + 5) * SAMPLE_RATE]
        if not rows:
            return None
        seed = np.mean(rows, axis=0)
        seeds.append(seed / max(np.linalg.norm(seed), 1e-12))
    if 1 - seeds[0] @ seeds[1] < 0.15:
        return None
    return (unit @ np.stack(seeds).T).argmax(axis=1)


def _rescue_labels(matrix, labels, windows, introductions):
    shares = np.bincount(labels) / len(labels)
    if (not introductions and shares.max() <= 0.85) or np.count_nonzero(shares >= 0.12) >= 3:
        return None
    unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    trial = _cluster(matrix, 2)
    candidates = [trial]
    if introductions:
        seeded = _intro_seeded_labels(unit, windows, introductions)
        if seeded is not None:
            candidates.append(seeded)
    minimum_share, minimum_gap, minimum_silhouette = (
        (0.05, 0.16, 0.15) if introductions else (0.07, 0.20, 0.25))
    for trial in candidates:
        counts = np.bincount(trial, minlength=2)
        if counts.min() < minimum_share * len(trial):
            continue
        means = [unit[trial == group].mean(axis=0) for group in range(2)]
        gap = 1 - cosine_similarity(means)[0, 1]
        if gap >= minimum_gap and silhouette_score(unit, trial, metric="cosine") >= minimum_silhouette:
            return trial
    return None


def save_voices(path, *, windows, vectors):
    """Atomically save private, video-local voice observations."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            if hasattr(os, "fchmod"):  # not available on Windows
                os.fchmod(output.fileno(), 0o600)
            np.savez_compressed(output, windows=np.asarray(windows, dtype=np.int64), vectors=vectors)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_voices(path):
    with np.load(path, allow_pickle=False) as archive:
        return {"windows": archive["windows"], "vectors": archive["vectors"]}


def diarize(segments, audio, *, embedder=None, count=None, max_speakers=None,
            min_speaker_seconds=MIN_SPEAKER_SECONDS, merge_distance=MERGE_DISTANCE,
            intro_hints=True, window_sink=None):
    """Return speaker totals and a status note, updating successfully clustered segments.

    An optional window_sink receives the usable sample intervals and embedding matrix.
    """
    if window_sink is not None:
        window_sink.clear()
    if not segments:
        return [], None
    ordered = sorted(segments, key=lambda span: (
        span["start"], span["end"], span.get("text") or "", span.get("english") or ""))
    spans = [(max(0, round(span["start"] * SAMPLE_RATE)), max(0, round(span["end"] * SAMPLE_RATE)))
             for span in ordered]
    audio = np.asarray(audio if audio is not None else [], dtype=np.float32).reshape(-1)
    speech = _speech_ranges(spans)
    starts, ends = zip(*speech) if speech else ((), ())
    windows = []
    for start in range(0, len(audio), 3 * SAMPLE_RATE // 4):
        end = min(len(audio), start + 3 * SAMPLE_RATE // 2)
        if end - start >= MIN_AUDIO and sum(
            overlap for _, overlap in _overlaps(start, end, speech, starts, ends)
        ) >= MIN_AUDIO:
            windows.append((start, end))
    if not windows:
        # Combine adjacent short spans until there is enough audio for an embedding.
        start = end = None
        for left, right in speech:
            if end is None or left - end > SAMPLE_RATE // 4:
                start, end = left, right
            end = min(len(audio), max(end, right))
            if end - start >= MIN_AUDIO:
                windows.append((start, end))
                start = end = None
    if not windows:
        return None, "Speaker diarization unavailable because speech segments were too short."

    try:
        embed = embedder if embedder is not None else load_embedder()
        usable, vectors = [], []
        for start, end in windows:
            vector = np.asarray(embed(audio[start:end]), dtype=float).reshape(-1)
            if np.isfinite(vector).all() and np.linalg.norm(vector) > 0:
                usable.append((start, end))
                vectors.append(vector)
        if not vectors:
            return None, "Speaker diarization produced no usable voice embeddings."
        matrix = np.stack(vectors)
        if window_sink is not None:
            window_sink.update(windows=usable, vectors=matrix)
        labels = _cluster(matrix, min(count, len(vectors)) if count is not None else None)
        retained = []
        centers = [(start + end) / 2 for start, end in usable]
        durations = [max(0, span["end"] - span["start"]) for span in ordered]
        if count is None:
            if max_speakers is not None and len(np.unique(labels)) > max_speakers:
                labels = _cluster(matrix, max_speakers)
            # Divide overlapping windows at their center midpoints to count speech once.
            cuts = [0, *((a + b) / 2 for a, b in zip(centers, centers[1:])), len(audio)]
            weights = [
                sum(overlap for _, overlap in _overlaps(max(start, left), min(end, right),
                                                        speech, starts, ends)) / SAMPLE_RATE
                for (start, end), left, right in zip(usable, cuts, cuts[1:])
            ]
            merges, retained = _speaker_merges(labels, weights, dict(enumerate(vectors)),
                                               min_speaker_seconds, merge_distance)
            labels = np.array([merges.get(label, label) for label in labels])
        rescued = False
        if count is None and (max_speakers is None or max_speakers >= 2) and len(audio) > 120 * SAMPLE_RATE and len(vectors) > 2:
            introductions = introduction_pair(ordered) if intro_hints else None
            trial = _rescue_labels(matrix, labels, usable, introductions)
            if trial is not None:
                labels, retained, rescued = trial, [], True
        groups = _span_groups(spans, usable, centers, labels)
    except Exception:
        return None, "Speaker diarization unavailable. Install the speakers extra and check model access."

    names = {}
    totals = {}
    for span, group, duration in zip(ordered, groups, durations):
        speaker = names.setdefault(group, f"Speaker {len(names) + 1}")
        span["speaker"] = speaker
        totals[speaker] = totals.get(speaker, 0.0) + duration
    note = None
    if rescued and len(names) < 2:
        missing = next(group for group in np.unique(labels) if group not in names)
        minority = sum(weight for label, weight in zip(labels, weights) if label == missing)
        totals[next(iter(totals))] = max(0, next(iter(totals.values())) - minority)
        totals["Speaker 2"] = minority
        note = "A second voice was detected in audio windows without a dominant transcript segment."
    if retained_names := [names[group] for group in retained if group in names]:
        note = f"Short speaker clusters retained because their embeddings were too distant: {', '.join(retained_names)}."
    if count is not None and count > len(vectors):
        note = f"Only {len(vectors)} usable speech windows were available for {count} requested speakers."
    return [{"speaker": name, "speaking_time": seconds} for name, seconds in totals.items()], note
