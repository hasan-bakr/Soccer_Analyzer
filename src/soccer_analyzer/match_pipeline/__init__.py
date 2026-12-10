"""Canonical match pipeline data structures, crop sampling, appearance, chunking, and stitching."""

from .appearance import (
    CropObservation,
    aggregate_track_lab,
    box_iou,
    crop_sharpness_score,
    extract_padded_player_crop,
    extract_torso_lab,
    lab_distance,
    select_stratified_crops,
)
from .chunking import ChunkSpec, cut_synced_chunk_ffmpeg, plan_chunks
from .schema import (
    AppearanceSample,
    BallFrame,
    GoalPlane,
    MatchBundle,
    MatchEvent,
    OffsideCheck,
    PitchGeometry,
    PlayerTrack,
    load_pitch_geometry,
)
from .stitcher import stitch_ball_chunks, stitch_match_chunks, stitch_player_chunks

__all__ = [
    "AppearanceSample",
    "BallFrame",
    "ChunkSpec",
    "CropObservation",
    "GoalPlane",
    "MatchBundle",
    "MatchEvent",
    "OffsideCheck",
    "PitchGeometry",
    "PlayerTrack",
    "aggregate_track_lab",
    "box_iou",
    "crop_sharpness_score",
    "cut_synced_chunk_ffmpeg",
    "extract_padded_player_crop",
    "extract_torso_lab",
    "lab_distance",
    "load_pitch_geometry",
    "plan_chunks",
    "select_stratified_crops",
    "stitch_ball_chunks",
    "stitch_match_chunks",
    "stitch_player_chunks",
]
