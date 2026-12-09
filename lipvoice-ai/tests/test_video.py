import numpy as np

from lipvoice.video import read_video, write_video


def test_resample_to_25fps(tmp_path):
    frames = [np.full((64, 64, 3), i, np.uint8) for i in range(30)]  # 1 detik @30fps
    p = str(tmp_path / "v.mp4")
    write_video(p, frames, fps=30)
    out, ts = read_video(p, 25)
    assert len(out) == 25 and ts[1] == 40
