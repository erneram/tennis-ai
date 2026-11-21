import numpy as np

from strokes.serve import dataset, gate

FRAMES = dataset.BEFORE + 1 + dataset.AFTER


def test_the_gate_reads_the_heights_the_camera_angle_and_the_points_seen():
    x = np.zeros((2, FRAMES, len(dataset.JOINTS), 2), np.float32)
    x[:, :, 1, 0], x[:, :, 2, 0] = 0.3, -0.3  # shoulders 0.6 apart across the image
    gx, gm = gate.features(x, np.ones(x.shape[:3], bool))
    assert gx.shape == (2, FRAMES, 7, 1) and gm.all()
    assert np.allclose(gx[:, :, 4, 0], 0.6) and np.allclose(gx[:, :, 6, 0], 1)


def test_no_toss_when_the_tossing_wrist_never_rises_above_its_shoulder():
    x = np.zeros((FRAMES, len(dataset.JOINTS), 2), np.float32)
    x[:, 5, 1], x[:, 6, 1] = 0.5, -2  # left wrist under the shoulders (y 0), right one up: racket
    assert not gate.tossed(x)
    x[20:41, 5, 1] = -1  # the left wrist goes up and drops 0.27 s before contact
    assert gate.tossed(x)


def test_the_app_gate_has_every_seed_and_a_threshold():
    loaded = gate.load()
    assert len(loaded["models"]) == gate.SEEDS and 0 < loaded["threshold"] < 1
