"""5-minute match sharding with ±10s overlap and frame-accurate synced ffmpeg chunk cutting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class ChunkSpec:
    """Temporal bounds for one overlapped match chunk (in global match seconds and frames)."""

    chunk_id: int
    start_s: float        # actual video start including left overlap
    end_s: float          # actual video end including right overlap
    core_start_s: float   # owned non-overlapping core start
    core_end_s: float     # owned non-overlapping core end
    fps: float = 25.0

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def start_frame(self) -> int:
        return int(round(self.start_s * self.fps))

    @property
    def end_frame(self) -> int:
        return int(round(self.end_s * self.fps))

    @property
    def core_start_frame(self) -> int:
        return int(round(self.core_start_s * self.fps))

    @property
    def core_end_frame(self) -> int:
        return int(round(self.core_end_s * self.fps))

    @property
    def n_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame)


def plan_chunks(
    duration_s: float,
    *,
    chunk_s: float = 300.0,
    overlap_s: float = 10.0,
    fps: float = 25.0,
) -> list[ChunkSpec]:
    """Partition a match of ``duration_s`` seconds into ``chunk_s`` chunks with ``±overlap_s`` boundaries."""
    if duration_s <= 0.0:
        return []
    if chunk_s <= 0.0:
        raise ValueError("chunk_s must be positive")
    if overlap_s < 0.0 or overlap_s >= chunk_s * 0.5:
        raise ValueError("overlap_s must be in [0, chunk_s / 2)")

    chunks: list[ChunkSpec] = []
    core_start = 0.0
    cid = 0
    while core_start < duration_s - 1e-6:
        core_end = min(duration_s, core_start + chunk_s)
        start = max(0.0, core_start - overlap_s)
        end = min(duration_s, core_end + overlap_s)
        chunks.append(ChunkSpec(
            chunk_id=cid,
            start_s=round(start, 4),
            end_s=round(end, 4),
            core_start_s=round(core_start, 4),
            core_end_s=round(core_end, 4),
            fps=fps,
        ))
        core_start = core_end
        cid += 1
    return chunks


def cut_synced_chunk_ffmpeg(
    cam1_src: str | Path,
    cam2_src: str | Path,
    out_dir: str | Path,
    spec: ChunkSpec,
    *,
    cam2_offset_s: float = -0.020,
    crf: int = 18,
    preset: str = "fast",
) -> tuple[Path, Path]:
    """Cut frame-accurate synchronized ``cam1.mp4`` and ``cam2.mp4`` for one ``ChunkSpec``."""
    out_path = Path(out_dir) / f"chunk_{spec.chunk_id:02d}"
    out_path.mkdir(parents=True, exist_ok=True)
    cam1_out = out_path / "cam1.mp4"
    cam2_out = out_path / "cam2.mp4"
    n_frames = spec.n_frames

    for src, dst, offset in (
        (cam1_src, cam1_out, 0.0),
        (cam2_src, cam2_out, cam2_offset_s),
    ):
        ss = max(0.0, spec.start_s + offset)
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{ss:.3f}",
            "-i", str(src),
            "-frames:v", str(n_frames),
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
            "-an",
            str(dst),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return cam1_out, cam2_out
