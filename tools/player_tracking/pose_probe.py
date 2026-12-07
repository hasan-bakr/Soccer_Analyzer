"""Inspect pretrained pose on native player crops from the local match."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def iou(box, predictions):
    inter = np.maximum(0, np.minimum(box[2:], predictions[:, 2:])
                       - np.maximum(box[:2], predictions[:, :2])).prod(axis=1)
    return inter / (np.prod(box[2:] - box[:2])
                    + np.prod(predictions[:, 2:] - predictions[:, :2], axis=1) - inter)


def sheet(path, samples):
    tiles = []
    for row, crop, offset in samples:
        tile = np.full((224, 200, 3), 25, np.uint8)
        scale = min(185 / crop.shape[1], 174 / crop.shape[0])
        thumbnail = cv2.resize(crop, None, fx=scale, fy=scale)
        left = (200 - thumbnail.shape[1]) // 2
        tile[46:46+thumbnail.shape[0], left:left+thumbnail.shape[1]] = thumbnail
        if row["points"]:
            for k in (5, 6, 11, 12, 13, 14, 15, 16):
                x, y, conf = row["points"][k]
                if conf >= .15:
                    xy = (round(left + (x-offset[0])*scale), round(46 + (y-offset[1])*scale))
                    color = (90, 250, 90) if k >= 15 and conf >= .55 else (90, 180, 250)
                    cv2.circle(tile, xy, 4 if k >= 15 else 2, color, -1)
        scores = " / ".join(f"{s:.2f}" for s in row["ankles"]) or "no match"
        cv2.putText(tile, f"{row['cam']} {row['time']:.3f} #{row['id']}", (5, 16), 0, .42, (240,)*3, 1)
        cv2.putText(tile, f"{row['posture']} | {scores}", (5, 34), 0, .42, (240,)*3, 1)
        tiles.append(tile)
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)]))


def main():
    out = Path("outputs/player_pose_probe")
    model = YOLO(out/"yolo26n-pose.pt")
    samples = []
    timings = []
    for camera in ("cam1", "cam2"):
        path = Path(f"outputs/player_unknown_crouch_1500_1530/{camera}.jsonl")
        frames = [json.loads(line) for line in path.open()]
        selected = {min(range(len(frames)), key=lambda i: abs(frames[i]["timestamp_s"]-time))
                    for time in (1502.411, 1506.931, 1508.571)}
        selected.update(range(0, len(frames), 100))
        ranked = sorted(range(len(frames)), key=lambda i: -sum(
            p["posture"] == "CROUCH" for p in frames[i]["players"]))
        for i in ranked:
            if all(abs(i-j) > 18 for j in selected):
                selected.add(i)
            if len(selected) >= 16:
                break
        video = cv2.VideoCapture(f"data/input_videos/legacy_4k/full_match_{camera}.mp4")
        for i in sorted(selected):
            stamp = frames[i]["timestamp_s"]
            video.set(cv2.CAP_PROP_POS_MSEC, stamp*1000-150)
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Decode failed for {camera} {stamp}")
            actual = video.get(cv2.CAP_PROP_POS_MSEC)/1000
            if abs(actual-stamp) > .002:
                # Seek rounding differs across OpenCV backends. Read forward to the target.
                while actual < stamp-.002 and ok:
                    ok, frame = video.read()
                    actual = video.get(cv2.CAP_PROP_POS_MSEC)/1000
                if not ok or abs(actual-stamp) > .002:
                    raise RuntimeError(f"PTS mismatch {camera} {stamp} {actual}")
            players = [p for p in frames[i]["players"] if p["observed"]]
            if not players:
                continue
            boxes = np.array([p["bbox_xyxy_px"] for p in players])
            crops, offsets = [], []
            for x,y,r,b in boxes:
                dx,dy = .16*(r-x), .09*(b-y)
                a,c = max(0,int(x-dx)), max(0,int(y-dy))
                crops.append(frame[c:int(b+dy+1), a:int(r+dx+1)].copy())
                offsets.append((a,c))
            params = dict(device=0, quantize=16, imgsz=(256,192), rect=False, conf=.15, verbose=False)
            if not timings:
                model.predict(crops, **params)
            torch.cuda.synchronize()
            start = perf_counter()
            results = model.predict(crops, **params)
            torch.cuda.synchronize()
            timings.append(1000*(perf_counter()-start))
            for p,box,crop,offset,result in zip(players,boxes,crops,offsets,results,strict=True):
                pts = None
                if len(result.boxes):
                    candidates = result.boxes.xyxy.cpu().numpy() + list(offset)*2
                    overlaps = iou(box,candidates)
                    best = int(overlaps.argmax())
                    if overlaps[best] >= .30:
                        pts = result.keypoints.data[best].cpu().numpy().astype(float)
                        pts[:,:2] += offset
                row = dict(cam=camera,time=stamp,id=p["track_id"],posture=p["posture"],
                           h=float(box[3]-box[1]), overlap=int(np.count_nonzero(iou(box,boxes)>.08))>1,
                           points=pts.tolist() if pts is not None else None,
                           ankles=pts[15:17,2].tolist() if pts is not None else [])
                samples.append((row,crop,offset))
        video.release()
        print(camera,len(selected),"frames",flush=True)

    groups = {"all":samples, "overlap":[s for s in samples if s[0]["overlap"]],
              "crouch":[s for s in samples if s[0]["posture"]=="CROUCH"],
              "small":[s for s in samples if s[0]["h"]<115]}
    summary = {}
    for name, rows in groups.items():
        summary[name] = dict(crops=len(rows), matched=sum(bool(r["points"]) for r,_,_ in rows),
                             ankles_over_055=dict(Counter(sum(a>=.55 for a in r["ankles"]) for r,_,_ in rows)))
        if name != "all":
            sheet(out/f"{name}.jpg", sorted(rows,key=lambda e: (e[0]["time"],e[0]["cam"]))[:24])
    summary["median_batch_ms"] = float(np.median(timings))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    (out/"poses.json").write_text(json.dumps([r for r,_,_ in samples]))
    print(summary)


if __name__ == "__main__":
    main()
