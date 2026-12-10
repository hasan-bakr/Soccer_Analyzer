"""Broadcast AR overlays, anime flame VFX, 3D goal-plane CV flash, pass ripples, and kinetic stats board."""

from .broadcast_ar import (
    TEAM_COLORS_BGR,
    compose_broadcast_quad,
    draw_broadcast_ar_camera,
    draw_tactical_3d_panel,
    draw_var_offside_overlay,
    grass_mask,
    render_stats_panel,
)
from .pitch_control import (
    PassingLane,
    PitchControlGrid,
    compute_passing_lanes,
    compute_pitch_control_grid,
)
from .vfx_engine import (
    FONTS,
    BoardAnimationState,
    FlameParticleSystem,
    draw_goal_plane_cv_flash,
    draw_pass_kinetic_arc,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
)

__all__ = [
    "FONTS",
    "TEAM_COLORS_BGR",
    "BoardAnimationState",
    "FlameParticleSystem",
    "PassingLane",
    "PitchControlGrid",
    "compose_broadcast_quad",
    "compute_passing_lanes",
    "compute_pitch_control_grid",
    "draw_broadcast_ar_camera",
    "draw_goal_plane_cv_flash",
    "draw_pass_kinetic_arc",
    "draw_tactical_3d_panel",
    "draw_var_offside_overlay",
    "ease_in_out_cubic",
    "ease_out_back",
    "ease_out_cubic",
    "grass_mask",
    "render_stats_panel",
]
