"""Suppress a detection that encloses two distinct player candidates."""

from itertools import combinations
from math import dist


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1])))


def remove_merged_boxes(detections, *, project=None, other_ground=(), stereo_tolerance_m=1.4):
    """Keep distinct child boxes and remove their enclosing parent."""
    boxes = [d["box"] for d in detections]
    areas = [_area(box) for box in boxes]
    removed = set()
    for i in sorted(range(len(boxes)), key=areas.__getitem__):
        parent = boxes[i]
        if areas[i] <= 0:
            continue
        children = [
            j for j, box in enumerate(boxes)
            if j != i and j not in removed and 0 < areas[j] <= .75 * areas[i]
            and _intersection(parent, box) >= .80 * areas[j]
        ]
        for j, k in combinations(children, 2):
            a, b = boxes[j], boxes[k]
            common = _intersection(a, b)
            if common / min(areas[j], areas[k]) > .45:
                continue
            separation = abs((a[0] + a[2] - b[0] - b[2]) / 2)
            if separation < .28 * (parent[2] - parent[0]):
                continue
            if (areas[j] + areas[k] - common) < .65 * areas[i]:
                continue
            if project is not None and len(other_ground) >= 2:
                try:
                    feet = [project(((box[0] + box[2]) / 2, box[3])) for box in (a, b)]
                except ValueError:
                    continue
                if not any(
                    dist(feet[0], p) <= stereo_tolerance_m and dist(feet[1], q) <= stereo_tolerance_m
                    or dist(feet[0], q) <= stereo_tolerance_m and dist(feet[1], p) <= stereo_tolerance_m
                    for p, q in combinations(other_ground, 2)
                ):
                    continue
            removed.add(i)
            break
    return [d for i, d in enumerate(detections) if i not in removed]
