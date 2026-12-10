"""Automated event clip cutting and 4K-to-1080p Virtual PTZ camera."""

from .cutter import VirtualPTZCamera, select_best_camera

__all__ = ["VirtualPTZCamera", "select_best_camera"]
