"""Separate player and ball YOLO inference, preserving original-frame coordinates."""
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results

class SplitYoloDetector:
    def __init__(self, player_model, ball_model_path, *, ball_imgsz=3072, ball_conf=0.4, ball_model=None):
        self.player_model = player_model
        self.names = dict(enumerate(player_model.names)) if isinstance(player_model.names, list) else dict(player_model.names)
        ball_ids = [k for k,v in self.names.items() if str(v).strip().lower() == 'ball']
        if len(ball_ids) != 1:
            raise ValueError('Player detector metadata must contain exactly one ball class for output remapping')
        self.output_ball_id = ball_ids[0]
        self.ball_model_path = str(ball_model_path)
        if ball_model is None:
            if not Path(ball_model_path).is_file():
                raise FileNotFoundError(f'Ball checkpoint missing: {ball_model_path}')
            ball_model = YOLO(str(ball_model_path))
        self.ball_model = ball_model
        names = dict(enumerate(ball_model.names)) if isinstance(ball_model.names,list) else ball_model.names
        self.ball_ids = [k for k,v in names.items() if str(v).strip().lower() == 'ball']
        if not self.ball_ids:
            raise ValueError('Ball checkpoint has no ball class')
        self.ball_imgsz = int(ball_imgsz)
        self.ball_conf = float(ball_conf)
        if self.ball_imgsz <= 0 or not 0 <= self.ball_conf <= 1:
            raise ValueError('Invalid ball image size or confidence')

    def to(self, device):
        self.player_model.to(device)
        self.ball_model.to(device)
        return self

    def predict(self, frames, **kwargs):
        frames = list(frames)
        if not frames:
            return []
        # Player output retains its original IDs and score threshold. Ball output from this model is discarded.
        players = self.player_model.predict(frames, **kwargs)
        if len(players) != len(frames):
            raise RuntimeError('Player detector frame count mismatch')
        merged = []
        for frame, player in zip(frames, players):
            # Single-image inference bounds 3072 memory independently of the video/player batch size.
            options = {k:v for k,v in kwargs.items() if k not in {'conf','imgsz','classes','max_det','batch','rect'}}
            ball_results = self.ball_model.predict([frame], imgsz=self.ball_imgsz, conf=self.ball_conf,
                                                   classes=self.ball_ids, max_det=10, batch=1, rect=True, **options)
            if len(ball_results) != 1:
                raise RuntimeError('Ball detector frame count mismatch')
            people = self._array(player)
            people = people[people[:,5] != self.output_ball_id]
            balls = self._array(ball_results[0])
            balls = balls[(np.isin(balls[:,5], self.ball_ids)) & (balls[:,4] >= self.ball_conf)]
            if len(balls):
                balls = balls[[int(np.argmax(balls[:,4]))]].copy()
                balls[:,5] = self.output_ball_id
            boxes = np.concatenate([people, balls],axis=0).astype(np.float32)
            merged.append(Results(orig_img=frame, path=getattr(player,'path',''), names=self.names, boxes=torch.from_numpy(boxes)))
        return merged

    @staticmethod
    def _array(result):
        if result.boxes is None:
            return np.empty((0,6), dtype=np.float32)
        data = result.boxes.data
        return data.detach().cpu().numpy() if hasattr(data, 'detach') else np.asarray(data)
