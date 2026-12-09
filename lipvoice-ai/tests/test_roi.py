import numpy as np

from lipvoice.roi import (LIPS, LIPS_MIRROR_PERM, LM_DIM, MOUTH_LEFT, MOUTH_RIGHT, extract_mouth,
                          fill_missing, mouth_aspect_ratio)


def fake_face(angle_deg=0.0, cx=320, cy=300, mouth_w=60):
    """Landmark sintetis: mata & bibir pada posisi wajar, diputar angle_deg."""
    pts = np.zeros((478, 2))
    pts[33] = [cx - 60, cy - 100]
    pts[263] = [cx + 60, cy - 100]
    rng = np.random.default_rng(0)
    for i in LIPS:
        pts[i] = [cx + rng.uniform(-mouth_w / 2, mouth_w / 2), cy + rng.uniform(-12, 12)]
    pts[MOUTH_LEFT] = [cx - mouth_w / 2, cy]
    pts[MOUTH_RIGHT] = [cx + mouth_w / 2, cy]
    pts[13], pts[14] = [cx, cy - 5], [cx, cy + 5]
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (pts - [cx, cy]) @ R.T + [cx, cy]


def test_extract_shapes_and_rotation_invariance():
    frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    roi, lm0 = extract_mouth(frame, fake_face(0), 96)
    assert roi.shape == (96, 96) and roi.dtype == np.uint8 and lm0.shape == (LM_DIM,)
    _, lm1 = extract_mouth(frame, fake_face(20), 96)
    assert np.allclose(lm0, lm1, atol=1e-6)  # landmark sejajar mata -> invarian rotasi kepala
    _, lm2 = extract_mouth(frame, fake_face(0, mouth_w=120), 96)
    assert np.abs(lm2).max() < 1.0  # ternormalisasi oleh lebar mulut


def test_mar_and_mirror():
    pts = fake_face()
    assert abs(mouth_aspect_ratio(pts) - 10 / 60) < 1e-6
    assert sorted(LIPS_MIRROR_PERM.tolist()) == list(range(len(LIPS)))
    assert (LIPS_MIRROR_PERM[LIPS_MIRROR_PERM] == np.arange(len(LIPS))).all()


def test_fill_missing():
    r = np.ones((96, 96), np.uint8)
    l = np.zeros(LM_DIM, np.float32)
    rois, lms, v = fill_missing([None, r, None, r * 2], [None, l, None, l], 96)
    assert rois.shape == (4, 96, 96) and v == 0.5 and rois[0, 0, 0] == 1 and rois[2, 0, 0] in (1, 2)
