import numpy as np
import pytest

from core import analysis, video
from core.analysis import InsufficientEvidence, check_video
from core.video import VideoInfo


def clip(path, n=10):
    frames = [np.full((64, 96, 3), i % 10 * 20, dtype=np.uint8) for i in range(n)]
    assert video.write_video(path, frames, fps=30) == n
    return path


def test_video_roundtrip_and_step(tmp_path):
    path = clip(tmp_path / "clip.mp4")
    info = video.probe(path)
    assert (info.frame_count, info.width, info.height) == (10, 96, 64)
    assert round(info.fps) == 30
    assert [i for i, _ in video.iter_frames(path, step=3)] == [0, 3, 6, 9]


def test_sample_spreads_frames_over_the_whole_video(tmp_path):
    path = clip(tmp_path / "clip.mp4", n=40)
    assert [i for i, _ in video.sample(path, 4)] == [0, 13, 26, 39]
    assert len(video.sample(path, 100)) == 40
    assert [i for i, _ in video.sample(path, 4, first=10, last=19)] == [10, 13, 16, 19]


def test_motion_finds_the_moving_part(tmp_path):
    frames = []
    for i in range(60):  # a white square that moves only in frames 30 to 36
        frame = np.zeros((240, 320, 3), np.uint8)
        x = 200 + 8 * min(max(i - 30, 0), 6)
        frame[100:140, x : x + 40] = 255
        frames.append(frame)
    path = tmp_path / "moving.mp4"
    video.write_video(path, frames, fps=30)
    m = video.motion(path, before=0.5, after=0.5)
    assert 30 <= m.peak <= 36 and (m.first, m.last) == (m.peak - 15, m.peak + 15)
    x0, y0, x1, y1 = m.box
    assert x0 <= 210 and x1 >= 280 and y0 <= 100 and y1 >= 140 and x1 - x0 < 200


def test_motion_in_a_still_video_is_the_whole_frame(tmp_path):
    path = tmp_path / "still.mp4"
    video.write_video(path, [np.zeros((240, 320, 3), np.uint8)] * 20, fps=30)
    assert video.motion(path, before=0.5, after=0.5).box == (0, 0, 320, 240)


def test_check_video_rejects_short_low_fps_video():
    with pytest.raises(InsufficientEvidence) as error:
        check_video(VideoInfo(fps=15, frame_count=10, width=64, height=64), 20)
    assert "15 cuadros" in str(error.value) and "menos de 1 segundo" in str(error.value)


def test_slow_motion_labels_each_frame_after_its_phase(tmp_path):
    path = clip(tmp_path / "clip.mp4", n=40)
    frames = analysis.Frames(str(path), 30, [0, 13, 26, 39], [])
    out = analysis.write_slow_motion(frames, {"toss": 1, "contact": 2}, {}, tmp_path / "slow.mp4")
    written = [frame for _, frame in video.iter_frames(out)]
    assert len(written) == 40
    original = [frame for _, frame in video.iter_frames(path)]
    assert np.abs(written[5].astype(int) - original[5]).max() < 20  # before toss: no label
    assert np.abs(written[20].astype(int) - original[20]).max() > 100  # label drawn


def test_crop_keeps_the_part_inside_the_box():
    image = np.zeros((100, 200, 3), np.uint8)
    assert analysis.crop(image, (0.25, 0.5, 0.75, 1.0)).shape == (50, 100, 3)
    assert analysis.crop(image, None) is image
