from types import SimpleNamespace

import numpy as np

from core import pose


def test_to_frame_maps_landmarks_from_the_box_to_the_frame():
    point = SimpleNamespace(x=0.5, y=0.25, z=-0.1, visibility=0.9)
    keypoints = pose.to_frame([point] * len(pose.LANDMARKS), (100, 200, 300, 600))
    assert keypoints.shape == (33, 4)
    assert np.allclose(keypoints[0], (200, 300, -20, 0.9))


def test_draw_skips_missing_landmarks():
    frame = np.zeros((64, 96, 3), np.uint8)
    keypoints = np.full((33, 4), np.nan, np.float32)
    assert np.array_equal(pose.draw(frame, keypoints), frame)
    keypoints[[11, 13]] = [(10, 10, 0, 0.9), (50, 40, 0, 0.9)]  # left shoulder, left elbow
    assert pose.draw(frame, keypoints).any()


def test_player_square_follows_the_moving_person_and_skips_a_stray_frame():
    player = np.array([[900, 400, 1000, 700, 0.6]])  # 300 px tall, inside what moves
    bystander = np.array([[100, 300, 250, 750, 0.9]])  # surer, outside what moves
    behind = np.array([[1100, 300, 1130, 360, 0.95]])  # surer, inside, far behind: small
    found = [np.vstack([player, bystander, behind])] * 39 + [np.empty((0, 5))]
    found.append(np.array([[1500, 0, 1900, 1000, 0.5]]))  # one wrong frame
    x0, y0, x1, y1 = pose.player_square(found, (700, 200, 1300, 800), (1920, 1080), margin=0.3)
    assert (x0, y0, x1, y1) == (710, 310, 1190, 790)  # side 300 + 2 * 0.3 * 300 around the player
    assert pose.player_square([np.empty((0, 5))], (0, 0, 10, 10), (10, 10)) is None
