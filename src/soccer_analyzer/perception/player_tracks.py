"""Camera-local player IDs using the installed Ultralytics ByteTrack API."""
from types import SimpleNamespace
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker


class PlayerTracks:
    def __init__(self, frame_rate=25, activation=.4):
        self.tracker=BYTETracker(SimpleNamespace(track_high_thresh=activation,
            track_low_thresh=.1,new_track_thresh=activation,track_buffer=30,
            match_thresh=.8,fuse_score=True),frame_rate=frame_rate)

    def update(self,detections,camera_id):
        data=np.asarray([list(d['box'])+[d['score'],1.] for d in detections],dtype=np.float32).reshape(-1,6)
        boxes=Boxes(data,orig_shape=(2160,3840))
        tracks=self.tracker.update(boxes)
        return [dict(camera_id=camera_id,track_id=int(row[4]),bbox=row[:4].tolist(),
                     confidence=float(row[5]),observed=True) for row in tracks]
