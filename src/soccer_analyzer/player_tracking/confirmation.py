"""Offline confirmation of candidate global player tracks after fusion."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusionFrame:
    frame_index: int
    measurement_accepted: bool


def confirmed_track_starts(
    tracks: Mapping[int, Sequence[FusionFrame]], *, required_frames: int = 5,
) -> dict[int, int]:
    """Return the first frame in each track's first confirmed run.

    Each frame represents a single fusion tick, even if both cameras supplied
    measurements. Missing ticks and prediction-only ticks break the run.
    Returning the start of the run exposes the supporting frames offline.
    """
    if required_frames < 1:
        raise ValueError("required_frames must be positive")

    confirmed = {}
    for track_id, frames in tracks.items():
        previous = None
        consecutive = 0
        for frame in frames:
            index = frame.frame_index
            if previous is not None and index <= previous:
                raise ValueError("Fusion frame indices must be strictly increasing")
            if not frame.measurement_accepted:
                consecutive = 0
            elif previous is None or index != previous + 1:
                consecutive = 1
            else:
                consecutive += 1
            if consecutive == required_frames:
                confirmed[track_id] = index - required_frames + 1
                break
            previous = index
    return confirmed
