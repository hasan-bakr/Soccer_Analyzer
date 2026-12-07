"""Confirm cross-camera identities from consecutive one-to-one assignments."""

from collections.abc import Iterable


class StereoIdentities:
    """Maintain confirmed identities for a fixed, ordered camera pair.

    Local IDs must be unique for the lifetime of each camera tracker.
    An existing confirmed identity wins over later conflicting candidates.
    """

    def __init__(self, *, required_frames: int = 5):
        if required_frames < 1:
            raise ValueError("required_frames must be positive")
        self.required_frames = required_frames
        self._last_frame = None
        self._pending: dict[tuple[int, int], int] = {}
        self._reattach_last: dict[int, int | None] = {0: None, 1: None}
        self._reattach_pending: dict[int, dict[tuple[int, int], int]] = {0: {}, 1: {}}
        self._left: dict[int, int] = {}
        self._right: dict[int, int] = {}
        self._next_id = 1

    def update(
        self, frame_index: int, pairs: Iterable[tuple[int, int, float]],
    ) -> dict[tuple[int, int], int]:
        """Return newly confirmed pairs and their global IDs."""
        if self._last_frame is not None and frame_index <= self._last_frame:
            raise ValueError("Fusion frame indices must be strictly increasing")

        candidates = [(left, right) for left, right, _ in pairs]
        if (len({left for left, _ in candidates}) != len(candidates)
                or len({right for _, right in candidates}) != len(candidates)):
            raise ValueError("Candidate pairs must be one-to-one")

        previous = self._pending if self._last_frame == frame_index - 1 else {}
        self._last_frame = frame_index
        self._pending = {}
        confirmed = {}
        for left, right in sorted(candidates):
            if left in self._left or right in self._right:
                continue
            pair = (left, right)
            count = previous.get(pair, 0) + 1
            if count < self.required_frames:
                self._pending[pair] = count
                continue
            self._left[left] = self._right[right] = confirmed[pair] = self._next_id
            self._next_id += 1
        return confirmed

    def update_reattach(
        self, frame_index: int, camera_index: int, pairs: Iterable[tuple[int, int]],
    ) -> dict[int, int]:
        """Re-attach unbound local IDs on one camera to an existing global ID."""
        if camera_index not in (0, 1):
            raise ValueError("Camera index must be 0 or 1")
        previous = (
            self._reattach_pending[camera_index]
            if self._reattach_last[camera_index] == frame_index - 1
            else {}
        )
        self._reattach_last[camera_index] = frame_index
        self._reattach_pending[camera_index] = {}
        target_map = self._left if camera_index == 0 else self._right
        confirmed: dict[int, int] = {}
        for local_id, global_id in sorted(pairs):
            if local_id in target_map:
                continue
            key = (local_id, global_id)
            count = previous.get(key, 0) + 1
            if count < self.required_frames:
                self._reattach_pending[camera_index][key] = count
                continue
            target_map[local_id] = global_id
            confirmed[local_id] = global_id
        return confirmed

    def global_id(self, camera_index: int, local_id: int) -> int | None:
        if camera_index not in (0, 1):
            raise ValueError("Camera index must be 0 or 1")
        return (self._left if camera_index == 0 else self._right).get(local_id)
