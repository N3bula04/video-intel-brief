"""Sample frames and group similar face crops anonymously within one run."""
import math
import os
import string
import tempfile
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering

MODEL_ROOT = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face_detection_yunet": "face_detection_yunet_2023mar.onnx",
    "face_recognition_sface": "face_recognition_sface_2021dec.onnx",
}


def keyframes(media: Path, interval=5.0, scenes=False, *, selected=None, nearest=False):
    """Yield sampled frames, optionally taking the first frame at or after each target."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("Frame interval must be positive and finite.")
    pending = iter(sorted(selected)) if nearest and selected is not None else iter(())
    target = next(pending, None)
    end_sample = max(selected, default=0) if selected is not None else None
    capture = cv2.VideoCapture(str(media))
    try:
        if not capture.isOpened():
            return
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if not math.isfinite(fps) or fps < 0:
            fps = 25.0
        next_sample = 0.0
        previous = None
        index = 0
        last_time = -1.0
        while capture.grab():
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(stamp) or stamp <= last_time:
                stamp = max(index / fps, last_time + 1 / fps)
            index += 1
            last_time = stamp
            if selected is not None:
                if nearest:
                    sample = target is not None and stamp + 1e-6 >= target
                    while target is not None and stamp + 1e-6 >= target:
                        target = next(pending, None)
                else:
                    sample = round(stamp, 9) in selected
                if sample:
                    ok, frame = capture.retrieve()
                    if ok:
                        yield round(stamp, 9), frame
                if stamp >= end_sample:
                    break
            elif scenes:
                ok, frame = capture.retrieve()
                if not ok:
                    continue
                hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
                histogram = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8],
                                         [0, 180, 0, 256, 0, 256])
                cv2.normalize(histogram, histogram, norm_type=cv2.NORM_L1)
                changed = previous is None or cv2.compareHist(
                    previous, histogram, cv2.HISTCMP_BHATTACHARYYA) >= 0.45
                previous = histogram
                if changed:
                    yield round(stamp, 9), frame
            elif stamp + 1e-6 >= next_sample:
                ok, frame = capture.retrieve()
                if not ok:
                    continue
                yield round(stamp, 9), frame
                adjusted = stamp + 1e-6
                next_sample = adjusted - adjusted % interval + interval
    finally:
        capture.release()


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Model downloads require HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _model_path(folder: str) -> Path:
    configured = os.environ.get("VIB_MODEL_DIR")
    directory = Path(configured).expanduser() if configured else Path.home() / ".cache" / "vib"
    name = MODELS[folder]
    destination = directory / name
    if destination.is_file():
        return destination
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        opener = urllib.request.build_opener(HTTPSOnly())
        urls = (
            f"{MODEL_ROOT}{folder}/{name}",
            f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{folder}/{name}",
        )
        for url in urls:
            try:
                with opener.open(url, timeout=30) as response:
                    data = response.read()
            except urllib.error.HTTPError as exc:
                exc.close()
                if url == urls[0]:
                    continue
                raise
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                continue
            if len(data) < 10000:
                raise ValueError("Invalid model download.")
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
                temporary = Path(output.name)
                output.write(data)
            temporary.replace(destination)
            return destination
        raise ValueError("Model file unavailable.")
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Could not download {name}. Check your connection or place the ONNX file in VIB_MODEL_DIR."
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _label(index: int) -> str:
    letters = ""
    while index >= 0:
        index, remainder = divmod(index, 26)
        letters = string.ascii_uppercase[remainder] + letters
        index -= 1
    return f"Person {letters}"


@dataclass
class Detection:
    stamp: float
    embedding: np.ndarray
    crop: np.ndarray | None
    bbox: tuple
    mouth: np.ndarray | None
    landmarks: np.ndarray | None = None
    reference: np.ndarray | None = None


MAX_FACE_FRAMES = 3600
TRACKLET_MAX_GAP = 0.5
TRACKLET_MIN_IOU = 0.30
TRACKLET_MAX_DISTANCE = 0.45
TRACKLET_CLUSTER_DISTANCE = 0.45
GROUP_MERGE_DISTANCE = 0.83
PROMINENT_MERGE_DISTANCE = 0.85
PROMINENT_AREA_RATIO = 0.60
BACKGROUND_MAX_FRAMES = 24
BACKGROUND_MIN_PROMINENT_SHARE = 0.20
FACE_MEDOID_DISTANCE = 0.60
MIN_MAIN_DETECTIONS = 5
THUMBNAIL_MIN_FACE_SIZE = 48
THUMBNAIL_FRONTAL_TIERS = (0.90, 0.75)
# In the fallback, a half-point pose advantage offsets the full 0–4 quality range.
THUMBNAIL_FRONTAL_WEIGHT = 8.0


def _frontal_score(detection) -> float:
    points = np.asarray(detection.landmarks, dtype=float)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return 0.5

    if _box_area(detection.bbox):
        origin = np.asarray(detection.bbox[:2])
        size = np.asarray(detection.bbox[2:])
        if np.any(points < origin - 0.05 * size) or np.any(points > origin + 1.05 * size):
            return 0.0

    right_eye, left_eye, nose, right_mouth, left_mouth = points
    eye_line = left_eye - right_eye
    eye_span = np.linalg.norm(eye_line)
    if eye_span == 0:
        return 0.0
    axis = eye_line / eye_span
    eye_midpoint = (right_eye + left_eye) / 2
    mouth_midpoint = (right_mouth + left_mouth) / 2
    nose_offset = abs((nose - eye_midpoint) @ axis) / eye_span
    mouth_offset = abs((mouth_midpoint - eye_midpoint) @ axis) / eye_span
    mouth_span = abs((left_mouth - right_mouth) @ axis) / eye_span
    roll = np.degrees(np.arctan2(abs(eye_line[1]), abs(eye_line[0])))

    # Ramp each cue from typical frontal geometry to a strong profile or tilt.
    cues = [
        (0.40 - nose_offset) / 0.30,
        (45 - roll) / 35,
        (0.35 - mouth_offset) / 0.25,
        (mouth_span - 0.20) / 0.30,
    ]
    if _box_area(detection.bbox):
        cues.append((eye_span / detection.bbox[2] - 0.15) / 0.15)
    return float(np.prod(np.clip(cues, 0, 1)))


def _crop_quality(detection):
    crop = detection.crop
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    brightness = 1 - abs(grey.mean() - 128) / 128
    sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
    area = grey.size
    if detection.bbox is not None and len(detection.bbox) == 4:
        width, height = detection.bbox[2:]
        if width > 0 and height > 0:
            area = float(width) * height
    return 2 * brightness + sharpness / (sharpness + 100) + area / (area + 64**2)


def _best_crop_detection(group):
    usable = [row for row in group if row.crop is not None and row.crop.size]
    full_size = [
        row for row in usable
        if min(row.bbox[2:] if _box_area(row.bbox) else row.crop.shape[:2]) >= THUMBNAIL_MIN_FACE_SIZE
    ]
    scored = [(row, _frontal_score(row)) for row in (full_size or usable)]
    for threshold in THUMBNAIL_FRONTAL_TIERS:
        eligible = [row for row, frontal in scored if frontal >= threshold]
        if eligible:
            return max(eligible, key=_crop_quality)

    best = max(scored, key=lambda item: _crop_quality(item[0]) + THUMBNAIL_FRONTAL_WEIGHT * item[1],
               default=None)
    return best[0] if best is not None else None


def _best_crop(group):
    best = _best_crop_detection(group)
    return best.crop if best is not None else None


def _enhance_thumbnail(crop):
    lightness, a, b = cv2.split(cv2.cvtColor(crop.copy(), cv2.COLOR_BGR2LAB))
    height, width = lightness.shape
    grid = (max(1, min(4, width // 8)), max(1, min(4, height // 8)))
    adjusted = cv2.createCLAHE(clipLimit=2.0, tileGridSize=grid).apply(lightness)
    lightness = cv2.addWeighted(lightness, 0.5, adjusted, 0.5, 0)
    thumbnail = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
    level = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY).mean()
    if level < 100:
        gamma = np.rint(255 * (np.arange(256) / 255) ** 0.85).astype(np.uint8)
        thumbnail = cv2.LUT(thumbnail, gamma)
    return thumbnail


def _box_area(box):
    return max(0, box[2]) * max(0, box[3]) if box is not None and len(box) == 4 else 0


def _box_iou(left, right):
    left_area, right_area = _box_area(left), _box_area(right)
    if not left_area or not right_area:
        return 0
    x, y, w, h = left
    a, b, u, v = right
    overlap = max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))
    return overlap / (left_area + right_area - overlap)


def _unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _medoid_distances(vectors):
    # Minimizing total cosine distance is equivalent to maximizing this dot product.
    medoid = vectors[np.argmax(vectors @ vectors.mean(axis=0))]
    return 1 - vectors @ medoid


def dominant_faces(group):
    usable = [row for row in group if row.embedding is not None]
    if not usable:
        return group
    vectors = np.stack([_unit(row.embedding) for row in usable])
    return [row for row, distance in zip(usable, _medoid_distances(vectors))
            if distance <= FACE_MEDOID_DISTANCE]


def _split_face_group(members, vectors):
    vectors = vectors[members]
    distant = _medoid_distances(vectors) > FACE_MEDOID_DISTANCE
    if distant.sum() < max(MIN_MAIN_DETECTIONS, 0.22 * len(members)):
        return [members], []
    distances = np.clip(1 - vectors @ vectors.T, 0, 2)
    labels = AgglomerativeClustering(n_clusters=None, linkage="average", metric="precomputed",
                                     distance_threshold=0.65).fit_predict(distances)
    partitions = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    cohesive = [part for part in partitions if len(part) >= max(MIN_MAIN_DETECTIONS, 0.12 * len(members))
                and np.mean(_medoid_distances(vectors[part]) <= FACE_MEDOID_DISTANCE) >= 0.85]
    # Require coherent subgroups to explain most observations before splitting.
    if (len(cohesive) < 2 or sum(map(len, cohesive)) < 0.75 * len(members)
            or (len(cohesive) > 2 and max(map(len, cohesive)) < 0.5 * len(members))):
        return [members], []
    promoted = {id(part) for part in cohesive}
    return ([[members[index] for index in part] for part in cohesive],
            [[members[index] for index in part] for part in partitions if id(part) not in promoted])


def _face_tracklets(rows, embeddings):
    tracklets, recent = [], []
    for stamp, frame in groupby(range(len(rows)), key=lambda index: rows[index].stamp):
        frame = list(frame)
        recent = [track for track in recent if stamp - rows[track[-1]].stamp <= TRACKLET_MAX_GAP]
        matches = []
        for track_index, track in enumerate(recent):
            previous = track[-1]
            for index in frame:
                iou = _box_iou(rows[previous].bbox, rows[index].bbox)
                if iou >= TRACKLET_MIN_IOU:
                    distance = 1 - embeddings[previous] @ embeddings[index]
                    if distance <= TRACKLET_MAX_DISTANCE:
                        matches.append((distance, -iou, track_index, index))
        matched_tracks, matched_faces = set(), set()
        for _, _, track_index, index in sorted(matches):
            if track_index not in matched_tracks and index not in matched_faces:
                recent[track_index].append(index)
                matched_tracks.add(track_index)
                matched_faces.add(index)
        for index in frame:
            if index not in matched_faces:
                track = [index]
                tracklets.append(track)
                recent.append(track)
    return tracklets


def _cluster_tracklets(tracklets, vectors, rows):
    centers = []
    for track in tracklets:
        center = _unit(vectors[track].mean(axis=0))
        centers.append(center if center.any() else _unit(vectors[track[0]]))
    labels = [0]
    if len(centers) > 1:
        centers = np.stack(centers)
        if centers.shape[0] == centers.shape[1]:
            # Avoid SciPy's square distance-matrix check without affecting cosine distances.
            centers = np.pad(centers, ((0, 0), (0, 1)))
        labels = AgglomerativeClustering(
            n_clusters=None, linkage="average", metric="cosine",
            distance_threshold=TRACKLET_CLUSTER_DISTANCE,
        ).fit_predict(centers)
    partitions = {}
    for label, track in zip(labels, tracklets):
        stamps = {rows[index].stamp for index in track}
        candidates = partitions.setdefault(label, [])
        # A proposed cluster can include faces that share a frame.
        for members, occupied in candidates:
            if occupied.isdisjoint(stamps):
                members.extend(track)
                occupied.update(stamps)
                break
        else:
            candidates.append((track.copy(), stamps))
    return [group for candidates in partitions.values() for group in candidates]


def _merge_face_groups(groups, vectors, threshold=GROUP_MERGE_DISTANCE):
    if len(groups) < 2:
        return [members for members, _ in groups]
    sums = np.stack([vectors[members].sum(axis=0) for members, _ in groups])
    centers = np.stack([_unit(total) for total in sums])
    distances = 1 - centers @ centers.T
    np.fill_diagonal(distances, np.inf)
    for i, (_, stamps) in enumerate(groups):
        for j in range(i):
            if not stamps.isdisjoint(groups[j][1]):
                distances[i, j] = distances[j, i] = np.inf
    while True:
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        if distances[i, j] >= threshold:
            break
        groups[i][0].extend(groups[j][0])
        groups[j][0].clear()
        sums[i] += sums[j]
        centers[i] = _unit(sums[i])
        # The merged group inherits both groups' co-occurrence exclusions.
        allowed = np.isfinite(distances[i]) & np.isfinite(distances[j])
        updated = np.where(allowed, 1 - centers @ centers[i], np.inf)
        distances[i] = distances[:, i] = updated
        distances[j] = distances[:, j] = np.inf
    return [members for members, _ in groups if members]


def prominent_faces(frame):
    areas = [_box_area(row.bbox) for row in frame]
    minimum = max(areas, default=0) * PROMINENT_AREA_RATIO
    return [row for row, area in zip(frame, areas) if area >= minimum]


def _face_weight(row):
    area = _box_area(row.bbox) or 1
    if row.crop is None or not row.crop.size:
        return area
    grey = cv2.cvtColor(row.crop, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
    return area * (0.5 + 0.5 * sharpness / (sharpness + 100))


def cluster_appearances(observations, faces_dir: Path, min_detections=3):
    if not observations:
        return [], {}, []
    observations = sorted(observations, key=lambda observation: observation.stamp)
    vectors = np.asarray([row.embedding for row in observations], dtype=float)
    tracklets = _face_tracklets(observations, [_unit(vector) for vector in vectors])
    groups = _merge_face_groups(_cluster_tracklets(tracklets, vectors, observations), vectors)

    prominent = {id(row) for _, frame in groupby(observations, key=lambda row: row.stamp)
                 for row in prominent_faces(list(frame))}
    # Keep brief groups with no prominent observations from skewing the second pass.
    background = [members for members in groups
                  if len(members) < BACKGROUND_MAX_FRAMES and all(id(observations[i]) not in prominent for i in members)]
    excluded = {id(members) for members in background}
    weights = np.array([_face_weight(row) for row in observations])
    weighted = np.stack([_unit(vector) for vector in vectors]) * weights[:, None]
    groups = _merge_face_groups(
        [(members, {observations[i].stamp for i in members if id(observations[i]) in prominent})
         for members in groups if id(members) not in excluded], weighted, PROMINENT_MERGE_DISTANCE,
    )

    people, detections, brief_appearances = [], {}, []
    unit = np.stack([_unit(vector) for vector in vectors])
    split = []
    for members in groups:
        retained, fragments = _split_face_group(sorted(members), unit)
        split.extend((part, False) for part in retained)
        split.extend((part, True) for part in fragments)
    split.extend((part, False) for part in background)
    for members, fragment in sorted(split, key=lambda item: min(item[0])):
        group = [observations[index] for index in sorted(members)]
        stamps = list(dict.fromkeys(float(row.stamp) for row in group))
        prominent_count = len({row.stamp for row in group if id(row) in prominent})
        mostly_background = (len(stamps) < BACKGROUND_MAX_FRAMES
                             and prominent_count < BACKGROUND_MIN_PROMINENT_SHARE * len(stamps))
        if fragment or len(group) < max(MIN_MAIN_DETECTIONS, min_detections) or mostly_background:
            brief_appearances.append({"count": len(group), "timestamps": stamps})
            continue
        person = _label(len(people))
        entry = face_group_entry(person, group, faces_dir)
        people.append(entry)
        detections[person] = group
    return people, detections, brief_appearances


CAPTION_SEED_DISTANCE = 0.45
CAPTION_MIN_SHARE = 0.10


def split_by_face_seeds(group, seeds):
    """Partition detections with unit centroids from disjoint caption windows."""
    if any(row.embedding is None for row in group):
        return None, None
    vectors = np.stack([_unit(row.embedding) for row in group])
    masks = [np.array([(row.stamp, tuple(row.bbox)) in anchors for row in group]) for anchors in seeds]
    centers = np.stack([_unit(vectors[mask].mean(axis=0)) for mask in masks])
    distances = 1 - centers @ centers.T
    separation = float(distances[np.triu_indices(len(centers), 1)].min())
    if separation <= CAPTION_SEED_DISTANCE:
        return None, separation
    assignment = np.argmax(vectors @ centers.T, axis=1)
    minimum = max(MIN_MAIN_DETECTIONS, CAPTION_MIN_SHARE * len(group))
    parts = []
    for index, mask in enumerate(masks):
        members = assignment == index
        if members.sum() < minimum or not members[mask].all():
            return None, separation
        parts.append([row for row, keep in zip(group, members) if keep])
    return parts, separation


def face_group_entry(person, group, faces_dir):
    stamps = sorted({float(row.stamp) for row in group})
    filename = person.lower().replace(" ", "-") + ".jpg"
    entry = {"label": person, "first_seen": stamps[0], "last_seen": stamps[-1],
             "appearances": stamps, "count": len(group), "thumbnail": f"faces/{filename}"}
    row = _best_crop_detection(dominant_faces(group))
    if row is not None:
        ok, jpeg = cv2.imencode(".jpg", _enhance_thumbnail(row.crop))
        if not ok:
            raise RuntimeError("Could not write face thumbnail.")
        faces_dir.mkdir(parents=True, exist_ok=True)
        (faces_dir / filename).write_bytes(jpeg.tobytes())
        entry.update(thumbnail=f"faces/{filename}",
                     thumbnail_sample=[float(row.stamp), [int(coord) for coord in row.bbox]])
    return entry


def _thumbnail_crop(crop):
    scale = min(1.0, 160 / max(crop.shape[:2]))
    height, width = crop.shape[:2]
    return cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))))


def restore_face_crops(media, groups):
    """Recover crops for split-group thumbnail scoring from the local replay media."""
    by_stamp = defaultdict(list)
    for group in groups:
        for row in dominant_faces(group):
            by_stamp[row.stamp].append(row)
    for stamp, frame in keyframes(media, selected=set(by_stamp)):
        for row in by_stamp[stamp]:
            x, y, width, height = row.bbox
            crop = frame[y:y + height, x:x + width]
            if crop.size:
                row.crop = _thumbnail_crop(crop)


PATCH_SHAPE = (16, 24)


def _aligned_patches(frame, face):
    if len(face) < 15:
        return None, None
    corners = face[10:14].reshape(2, 2)
    center = corners.mean(axis=0)
    x, y, w, h = face[:4]
    width = float(np.linalg.norm(corners[1] - corners[0]))
    if width < 2 or not (x <= center[0] <= x + w and y <= center[1] <= y + h):
        return None, None
    along = (corners[1] - corners[0]) / width
    down = np.array([-along[1], along[0]])

    def sample(origin, top, bottom):
        left = origin - .65 * width * along
        right = origin + .65 * width * along
        source = np.float32([left + top * width * down, right + top * width * down,
                             left + bottom * width * down])
        fourth = source[1] + source[2] - source[0]
        bounds = np.vstack((source, fourth))
        if (bounds.min() < 0 or bounds[:, 0].max() >= frame.shape[1]
                or bounds[:, 1].max() >= frame.shape[0]):
            return None
        transform = cv2.getAffineTransform(source, np.float32([[0, 0], [23, 0], [0, 15]]))
        patch = cv2.warpAffine(frame, transform, PATCH_SHAPE[::-1])
        return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255

    mouth = sample(center, -.48, .48)
    nose = face[8:10]
    reference = (sample(nose, -.45, -.15)
                 if x <= nose[0] <= x + w and y <= nose[1] <= y + h
                 and (center - nose) @ down >= .4 * width else None)
    return mouth, reference


def mouth_patch(frame, face):
    return _aligned_patches(frame, face)[0]


def save_observations(path, rows, min_detections):
    def patches(field, shape):
        return np.array([getattr(row, field) if getattr(row, field) is not None
                         else np.full(shape, np.nan) for row in rows],
                        dtype=np.float32).reshape((-1, *shape))

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            np.savez_compressed(output, timestamps=np.array([row.stamp for row in rows]),
                                embeddings=np.array([row.embedding for row in rows]),
                                bboxes=np.array([row.bbox for row in rows]).reshape(-1, 4),
                                landmarks=patches("landmarks", (5, 2)), mouths=patches("mouth", PATCH_SHAPE),
                                references=patches("reference", PATCH_SHAPE), min_detections=min_detections)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_observations(path):
    def optional(value):
        return value if np.isfinite(value).all() else None

    with np.load(path, allow_pickle=False) as archive:
        rows = [Detection(float(stamp), embedding, None, tuple(bbox), optional(mouth),
                          optional(landmarks), optional(reference))
                for stamp, embedding, bbox, mouth, landmarks, reference in zip(
                    archive["timestamps"], archive["embeddings"], archive["bboxes"],
                    archive["mouths"], archive["landmarks"], archive["references"], strict=True)]
        return rows, int(archive["min_detections"])


def analyze_visual(media: Path, faces_dir: Path, interval=5.0, scenes=False,
                   faces=True, detector=None, embedder=None, *, speech=False,
                   face_fps=4.0, duration=0.0, min_detections=3, observations_path=None, timings=None):
    started = perf_counter()
    moments = []
    observations = []
    def record_moment(stamp):
        description = "Scene change" if scenes else "Sampled keyframe"
        moments.append({"start": stamp, "text": description if moments else "Opening frame"})

    separate = faces and speech
    if separate or not faces:
        for stamp, _ in keyframes(media, interval, scenes):
            record_moment(stamp)
    if not faces:
        if observations_path is not None:
            save_observations(observations_path, observations, min_detections)
        if timings is not None:
            timings.update(face_detection_embedding=perf_counter() - started, face_clustering=0.0)
        return moments, [], {}, []
    rate = min(face_fps, 2 if duration > 600 else 8)
    face_interval = max(1 / rate, duration / MAX_FACE_FRAMES) if separate else interval
    frames = keyframes(media, face_interval, scenes=scenes and not separate)
    for index, (stamp, frame) in enumerate(frames):
        if not separate:
            record_moment(stamp)
        if index >= MAX_FACE_FRAMES:
            if separate:
                break
            continue
        if detector is None:
            detector = cv2.FaceDetectorYN.create(str(_model_path("face_detection_yunet")), "",
                                                 (320, 320), 0.85)
        if embedder is None:
            embedder = cv2.FaceRecognizerSF.create(str(_model_path("face_recognition_sface")), "")
        height, width = frame.shape[:2]
        detector.setInputSize((width, height))
        _, detections = detector.detect(frame)
        if detections is None:
            continue
        for face in detections:
            if not np.isfinite(face).all() or face[-1] < 0.85:
                continue
            x, y, w, h = face[:4]
            left, top = max(0, math.floor(x)), max(0, math.floor(y))
            right, bottom = min(width, math.ceil(x + w)), min(height, math.ceil(y + h))
            if left >= right or top >= bottom:
                continue
            embedding = np.asarray(embedder.feature(embedder.alignCrop(frame, face))).reshape(-1)
            if np.isfinite(embedding).all() and np.linalg.norm(embedding) > 0:
                crop = _thumbnail_crop(frame[top:bottom, left:right])
                mouth, reference = _aligned_patches(frame, face)
                observations.append(Detection(
                    stamp, embedding.copy(), crop, (left, top, right - left, bottom - top),
                    mouth, face[4:14].reshape(5, 2).copy() if len(face) >= 15 else None, reference,
                ))
    if observations_path is not None:
        save_observations(observations_path, observations, min_detections)
    clustering_started = perf_counter()
    people, detections, brief_appearances = cluster_appearances(observations, faces_dir, min_detections)
    if timings is not None:
        timings.update(face_detection_embedding=clustering_started - started,
                       face_clustering=perf_counter() - clustering_started)
    return moments, people, detections, brief_appearances
