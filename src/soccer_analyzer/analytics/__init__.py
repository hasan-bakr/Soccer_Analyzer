"""Match analytics: progressive VLM identity, teams/GK, 3D events, SAOT offside, live metrics."""

from .events import EventConfig, detect_events, detect_goal_crossings, detect_touches
from .identity_vlm import (
    ProgressiveIdentityResolver,
    QwenIdentityBackend,
    ResolutionAudit,
    SiglipTorsoEmbedder,
    VLMIdentityAnswer,
    normalize_bib_color,
    normalize_jersey_number,
    parse_vlm_identity_json,
)
from .metrics import MetricsConfig, compute_match_metrics
from .offside import detect_offside_checks, evaluate_offside_at_frame
from .teams import (
    assign_goalkeepers,
    canonical_team,
    classify_teams,
    discover_dominant_team_colors,
    infer_team_attack_directions,
    merge_fragmented_tracks,
    split_team_swaps,
)

__all__ = [
    "EventConfig",
    "MetricsConfig",
    "ProgressiveIdentityResolver",
    "QwenIdentityBackend",
    "ResolutionAudit",
    "SiglipTorsoEmbedder",
    "VLMIdentityAnswer",
    "assign_goalkeepers",
    "canonical_team",
    "classify_teams",
    "compute_match_metrics",
    "detect_events",
    "detect_goal_crossings",
    "detect_offside_checks",
    "detect_touches",
    "evaluate_offside_at_frame",
    "infer_team_attack_directions",
    "merge_fragmented_tracks",
    "normalize_bib_color",
    "normalize_jersey_number",
    "parse_vlm_identity_json",
]
