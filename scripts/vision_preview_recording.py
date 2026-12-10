"""Write annotated preview frames without blocking the vision loop on encoding."""
import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path


class PreviewRecorder:
    def __init__(self, cv2, directory, fps):
        self.cv2, self.directory, self.fps = cv2, Path(directory), fps
        self.active = False
        self.thread = None
        self.error = None

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError('Previous recording is still finishing')
        self.directory.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime('vision_%Y%m%d_%H%M%S_%f')
        self.path = self.directory / (name + '.mp4')
        self.frames = queue.Queue(maxsize=64)
        self.dropped = 0
        self.error = None
        self.active = True
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()
        return self.path

    def add(self, frame, timestamp):
        if not self.active:
            return
        try:
            self.frames.put_nowait((frame.copy(), float(timestamp)))
        except queue.Full:
            self.dropped += 1

    def stop(self):
        self.active = False

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=10)

    def _write(self):
        writer = None
        try:
            with self.path.with_suffix('.csv').open('w', newline='') as handle:
                timestamps = csv.writer(handle)
                timestamps.writerow(['frame', 'capture_time_s'])
                index = 0
                while self.active or not self.frames.empty():
                    try:
                        frame, timestamp = self.frames.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = self.cv2.VideoWriter(str(self.path), self.cv2.VideoWriter_fourcc(*'mp4v'),
                                                      self.fps, (width, height))
                        if not writer.isOpened():
                            raise RuntimeError('Could not open video writer for ' + str(self.path))
                        size = frame.shape
                    if frame.shape != size:
                        raise ValueError('Preview frame dimensions changed while recording')
                    writer.write(frame)
                    timestamps.writerow([index, '%.9f' % timestamp])
                    index += 1
        except Exception as exc:
            self.error = str(exc)
            self.active = False
        finally:
            if writer is not None:
                writer.release()
            print(('Recording failed: ' + self.error) if self.error else
                  ('Saved preview recording %s (dropped %d frames)' % (self.path, self.dropped)), flush=True)
