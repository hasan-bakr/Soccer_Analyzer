"""Classify the geometry of observed boxes before camera association."""

from dataclasses import dataclass
from enum import StrEnum


class Posture(StrEnum):
    NONE = "NONE"
    BOT_OCCLUDED = "BOT_OCCLUDED"
    TOP_OCCLUDED = "TOP_OCCLUDED"
    TORSO_ONLY = "TORSO_ONLY"
    CROUCH = "CROUCH"
    PRONE = "PRONE"
    JUMP = "JUMP"


@dataclass(frozen=True)
class GeometryEvidence:
    # Edge displacements after compensating for player motion in the image.
    top_delta_px: float
    bottom_delta_px: float
    height_to_width: float
    top_occluder: bool = False
    bottom_occluder: bool = False
    ground_contact: bool = False
    ground_width_m: float | None = None
    elevated_bottom: bool = False


@dataclass(frozen=True)
class Measurement:
    posture: Posture
    has_valid_bot: bool
    has_valid_top: bool
    rows: tuple[str, ...]
    learn_height: bool


def classify(
    evidence: GeometryEvidence, *, edge_tolerance_px: float,
    prone_max_ratio: float, prone_min_width_m: float, standing_min_ratio: float,
) -> Measurement | None:
    """Select measurement rows from observed geometry.

    Ground and elevation evidence are supplied by calibrated scene geometry.
    With insufficient or conflicting evidence, return no measurement decision.
    Thresholds are supplied by the caller for calibration on project footage.
    """
    e = evidence
    if e.ground_contact and e.elevated_bottom:
        return None
    if e.top_occluder and e.bottom_occluder:
        return Measurement(Posture.TORSO_ONLY, False, False, ("u_c",), False)
    if e.top_occluder:
        if e.ground_contact:
            return Measurement(Posture.TOP_OCCLUDED, True, False, ("u_c", "v_bot"), False)
        return None
    if e.bottom_occluder:
        if abs(e.top_delta_px) <= edge_tolerance_px:
            return Measurement(Posture.BOT_OCCLUDED, False, True, ("u_c", "v_top"), False)
        return None

    if e.elevated_bottom and (
        max(e.top_delta_px, e.bottom_delta_px) < -edge_tolerance_px
        and abs(e.top_delta_px - e.bottom_delta_px) <= edge_tolerance_px
    ):
        return Measurement(Posture.JUMP, False, False, ("u_c", "v_top", "v_bot"), False)

    if not e.ground_contact:
        return None
    if (e.height_to_width < prone_max_ratio and e.ground_width_m is not None
            and e.ground_width_m >= prone_min_width_m):
        return Measurement(Posture.PRONE, True, False, ("u_c", "v_bot"), False)
    # A player can hold a low stance after the initial downward motion stops.
    if (prone_max_ratio <= e.height_to_width <= standing_min_ratio
            and e.top_delta_px >= -edge_tolerance_px):
        return Measurement(Posture.CROUCH, True, False, ("u_c", "v_bot"), False)
    if e.height_to_width > standing_min_ratio and abs(e.top_delta_px) <= edge_tolerance_px:
        return Measurement(Posture.NONE, True, True, ("u_c", "v_top", "v_bot"), True)
    return None
