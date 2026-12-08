from dataclasses import replace

import cv2
import numpy as np
import pytest

from vib.visual import Detection, _best_crop, _crop_quality, _enhance_thumbnail, _frontal_score, cluster_appearances


@pytest.fixture
def frontal_detection():
    points = np.array([[30, 35], [70, 35], [50, 55], [36, 73], [64, 73]], dtype=float)
    crop = np.full((100, 100, 3), 35, dtype=np.uint8)
    return Detection(1, np.array([1.0, 0.0]), crop, (0, 0, 100, 100), None, points)


@pytest.mark.parametrize("landmarks", [None, np.zeros((4, 2)), np.full((5, 2), np.nan)])
def test_unknown_landmarks_have_neutral_score(frontal_detection, landmarks):
    assert _frontal_score(replace(frontal_detection, landmarks=landmarks)) == 0.5


@pytest.mark.parametrize("features, points", [
    ([2], [[66, 55]]),
    ([0, 1], [[35, 20], [65, 50]]),
    ([0, 1], [[44, 35], [56, 35]]),
    ([3, 4], [[51, 73], [79, 73]]),
    ([3, 4], [[48, 73], [52, 73]]),
    ([4], [[110, 73]]),
])
def test_frontal_score_penalizes_pose_and_out_of_box_features(frontal_detection, features, points):
    landmarks = frontal_detection.landmarks.copy()
    landmarks[features] = points
    assert _frontal_score(frontal_detection) == 1
    assert _frontal_score(replace(frontal_detection, landmarks=landmarks)) < 0.5


@pytest.mark.parametrize("bbox", [(0, 0, 64, 64), None])
def test_thumbnail_size_floor_prefers_larger_nearly_frontal_crop(frontal_detection, bbox):
    sharp = np.full((24, 24, 3), 96, dtype=np.uint8)
    sharp[:, ::2] = 160
    tiny = replace(frontal_detection, crop=sharp, bbox=(0, 0, 24, 24),
                   landmarks=frontal_detection.landmarks * 0.24)
    landmarks = frontal_detection.landmarks.copy()
    landmarks[2, 0] += 4.6
    larger = replace(frontal_detection, crop=frontal_detection.crop[:64, :64], bbox=bbox,
                     landmarks=landmarks * 0.64)

    assert _frontal_score(tiny) == 1.0
    assert _frontal_score(larger) == pytest.approx(0.95)
    assert _crop_quality(tiny) > _crop_quality(larger)
    assert _best_crop([tiny, larger]) is larger.crop


def test_thumbnail_size_floor_falls_back_to_small_crops(frontal_detection):
    tiny = replace(frontal_detection, crop=frontal_detection.crop[:24, :24], bbox=(0, 0, 24, 24),
                   landmarks=frontal_detection.landmarks * 0.24)
    brighter = replace(tiny, crop=np.full_like(tiny.crop, 128))

    assert _best_crop([tiny, brighter]) is brighter.crop


@pytest.mark.parametrize("darker_shift, brighter_shift, brighter_wins", [
    (0, 4.6, True),   # 1.00 vs. 0.95
    (5.8, 6.4, True),  # 0.85 vs. 0.80
    (0, 6.4, False),  # 1.00 vs. 0.80
])
def test_thumbnail_uses_quality_within_frontal_tier(
    frontal_detection, darker_shift, brighter_shift, brighter_wins,
):
    landmarks = frontal_detection.landmarks.copy()
    landmarks[2, 0] += darker_shift
    darker = replace(frontal_detection, landmarks=landmarks)
    landmarks = frontal_detection.landmarks.copy()
    landmarks[2, 0] += brighter_shift
    brighter = replace(frontal_detection, crop=np.full_like(frontal_detection.crop, 128),
                       landmarks=landmarks)

    assert _best_crop([darker, brighter]) is (brighter.crop if brighter_wins else darker.crop)


def test_frontal_thumbnail_beats_sharper_larger_profile(tmp_path, frontal_detection):
    sharper = np.full((160, 160, 3), 96, dtype=np.uint8)
    sharper[:, ::2] = 160
    landmarks = np.array([[65, 56], [82, 56], [81, 88], [65, 116], [77, 116]])
    profile = replace(frontal_detection, stamp=2, crop=sharper, bbox=(0, 0, 160, 160),
                      landmarks=landmarks)
    assert _frontal_score(profile) < 0.5
    assert _crop_quality(profile) > _crop_quality(frontal_detection)
    other_profiles = [replace(profile, stamp=i, crop=frontal_detection.crop.copy())
                      for i in (0, 3, 4)]
    assert _best_crop([*other_profiles, profile]) is sharper
    rows = [*other_profiles, profile, frontal_detection]
    assert _best_crop(rows) is frontal_detection.crop

    people, _, _ = cluster_appearances(rows, tmp_path / "faces")

    assert people[0]["thumbnail_sample"] == [1, [0, 0, 100, 100]]
    saved = cv2.imread(str(tmp_path / people[0]["thumbnail"]))
    np.testing.assert_allclose(saved, _enhance_thumbnail(frontal_detection.crop), atol=2)
    assert saved.mean() > frontal_detection.crop.mean()


def test_thumbnail_uses_best_crop_in_cluster(tmp_path):
    embedding = np.array([1.0, 0.0])
    dark = np.full((16, 16, 3), 30, dtype=np.uint8)
    better = np.full((32, 32, 3), 96, dtype=np.uint8)
    better[:, ::2] = 160
    rows = [
        Detection(0, embedding, dark, (0, 0, 16, 16), None),
        Detection(1, embedding, np.empty((0, 0, 3), dtype=np.uint8), (), None),
        Detection(2, embedding, better, (0, 0, 32, 32), None),
        Detection(3, _direction(70), better.copy(), (0, 0, 64, 64), None),
        Detection(4, embedding, dark, (0, 0, 16, 16), None),
    ]

    people, groups, brief = cluster_appearances(rows, tmp_path / "faces")

    assert len(people) == 1
    assert people[0]["appearances"] == [0, 1, 2, 3, 4]
    assert not brief
    assert _best_crop(groups[people[0]["label"]]) is rows[3].crop
    assert people[0]["thumbnail_sample"][0] == 2
    saved = cv2.imread(str(tmp_path / people[0]["thumbnail"]))
    assert saved.shape == better.shape
    assert [path.name for path in (tmp_path / "faces").iterdir()] == ["person-a.jpg"]


def test_enhancement_brightens_dark_crop_without_mutating_it():
    crop = np.full((32, 48, 3), 30, dtype=np.uint8)
    crop[:, 24:] = 50
    original = crop.copy()

    enhanced = _enhance_thumbnail(crop)

    assert enhanced.shape == crop.shape
    assert enhanced.dtype == np.uint8
    assert cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY).mean() > 40
    assert not np.all(enhanced == 255)
    np.testing.assert_array_equal(crop, original)


def test_thumbnail_path_is_preserved_without_usable_crops(tmp_path):
    embedding = np.array([1.0, 0.0])
    rows = [
        *(Detection(stamp, embedding, None, (), None) for stamp in (0, 2, 3, 4)),
        Detection(1, embedding, np.empty((0, 0, 3), dtype=np.uint8), (), None),
    ]

    people, _, _ = cluster_appearances(rows, tmp_path / "faces", min_detections=2)

    assert people[0]["thumbnail"] == "faces/person-a.jpg"
    assert not (tmp_path / people[0]["thumbnail"]).exists()


def _direction(degrees):
    radians = np.deg2rad(degrees)
    return np.array([np.cos(radians), np.sin(radians)])


def test_tracklet_links_overlapping_faces_through_pose_change(tmp_path):
    rows = [Detection(i / 4, _direction(angle), None, (i, 0, 12, 16), None)
            for i, angle in enumerate((0, 30, 54, 82, 110))]
    original = [row.embedding.copy() for row in rows]

    people, groups, brief = cluster_appearances(rows[::-1], tmp_path)

    assert [person["appearances"] for person in people] == [[0, 0.25, 0.5, 0.75, 1]]
    assert [row.stamp for row in groups["Person A"]] == [0, 0.25, 0.5, 0.75, 1]
    assert not brief
    for row, embedding in zip(rows, original):
        np.testing.assert_array_equal(row.embedding, embedding)


def test_montage_merges_face_tracklets_across_shots(tmp_path):
    rows = [Detection(start + i / 4, _direction(angle + noise), None, (x, 0, 30, 34), None)
            for start, angle, x in [(0, 0, 0), (4, 74, 50)]
            for i, noise in enumerate((-2, 0, 2))]

    people, _, brief = cluster_appearances(rows, tmp_path)

    assert [person["appearances"] for person in people] == [[0, 0.25, 0.5, 4, 4.25, 4.5]]
    assert not brief


@pytest.mark.parametrize("angle", [45, 75])
def test_similar_faces_that_share_frames_remain_separate(tmp_path, angle):
    rows = [Detection(i / 4, _direction(degrees + i), None, (x, 0, 30, 34), None)
            for i in range(5) for degrees, x in [(0, 0), (angle, 40)]]

    people, groups, brief = cluster_appearances(rows, tmp_path)

    assert [person["appearances"] for person in people] == [[0, 0.25, 0.5, 0.75, 1]] * 2
    assert [[row.bbox[0] for row in group] for group in groups.values()] == [[0] * 5, [40] * 5]
    assert not brief


def test_tiny_faces_in_a_crowded_frame_do_not_create_people(tmp_path):
    rows = [Detection(stamp, np.eye(3)[i], None, box, None)
            for stamp in range(5) for i, box in enumerate(((0, 0, 30, 34), (40, 0, 6, 7), (50, 0, 4, 5)))]

    people, _, _ = cluster_appearances(rows, tmp_path, min_detections=1)

    assert [person["count"] for person in people] == [5]
    assert len(rows) == 15


def test_second_pass_merges_groups_sharing_only_a_background_frame(tmp_path):
    rows = [Detection(stamp, _direction(0), None, (0, 0, 60, 60), None)
            for stamp in (0, 1, 2)]
    rows += [Detection(stamp, _direction(65), None, (80, 0, size, size), None)
             for stamp, size in [(0, 35), (3, 60), (4, 60)]]

    people, _, brief = cluster_appearances(rows, tmp_path)

    assert [person["appearances"] for person in people] == [[0, 1, 2, 3, 4]]
    assert not brief


def test_background_group_with_enough_detections_is_still_brief(tmp_path):
    rows = [Detection(stamp, _direction(angle), None, (x, 0, size, size), None)
            for stamp in range(5)
            for angle, x, size in [(0, 0, 60), (110, 80, 10)]]

    people, _, brief = cluster_appearances(rows, tmp_path)

    assert [person["label"] for person in people] == ["Person A"]
    assert brief == [{"count": 5, "timestamps": list(range(5))}]


@pytest.mark.parametrize("angle, counts", [(70, [7, 5]), (15, [12])])
def test_split_requires_coherent_distant_faces(tmp_path, angle, counts):
    rows = [Detection(i, _direction(0 if i < 7 else angle), None, (0, 0, 30, 30), None)
            for i in range(12)]
    people, _, brief = cluster_appearances(rows, tmp_path)
    assert [person["count"] for person in people] == counts
    assert not brief
    assert cluster_appearances(rows[::-1], tmp_path)[0] == people


def test_four_detections_are_brief_even_with_a_lower_requested_minimum(tmp_path):
    rows = [Detection(i, _direction(0), None, (0, 0, 30, 30), None) for i in range(4)]
    assert cluster_appearances(rows, tmp_path, min_detections=1) == (
        [], {}, [{"count": 4, "timestamps": [0, 1, 2, 3]}])


def test_nearby_keyframes_keep_real_frame_timestamps(synthetic_media):
    from vib.visual import keyframes

    _, video = synthetic_media
    assert [stamp for stamp, _ in keyframes(video, selected={0.15, 0.16, 0.28}, nearest=True)] == [0.2, 0.3]
