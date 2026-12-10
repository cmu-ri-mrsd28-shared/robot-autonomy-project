import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vision_preview_recording import PreviewRecorder


def test_recording_saves_annotated_frames_and_timestamps(tmp_path):
    class Writer:
        def __init__(self):
            self.frames = []
            self.released = False
        def isOpened(self):
            return True
        def write(self, frame):
            self.frames.append(frame.copy())
        def release(self):
            self.released = True

    class CV:
        def VideoWriter_fourcc(self, *args):
            return 123
        def VideoWriter(self, path, codec, fps, size):
            self.details = (path, fps, size)
            self.writer = Writer()
            return self.writer

    cv = CV()
    recorder = PreviewRecorder(cv, tmp_path, 30)
    video = recorder.start()
    frame = np.full((8, 12, 3), 23, dtype=np.uint8)
    recorder.add(frame, 1234.5)
    frame[:] = 0
    recorder.add(frame, 1234.6)
    recorder.close()
    assert recorder.error is None
    assert cv.writer.released
    assert cv.details == (str(video), 30, (12, 8))
    assert cv.writer.frames[0][0, 0, 0] == 23
    assert cv.writer.frames[1][0, 0, 0] == 0
    with video.with_suffix(".csv").open() as f:
        assert list(csv.reader(f)) == [["frame", "capture_time_s"],
                                       ["0", "1234.500000000"], ["1", "1234.600000000"]]
