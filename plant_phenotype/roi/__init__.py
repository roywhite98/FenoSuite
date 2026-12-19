"""Rectangular regions in original image pixels, with exclusive right and bottom edges."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Roi:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float | None = None
    class_id: int | None = None
    edited: bool = False

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    def iou(self, other: Roi) -> float:
        dx = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        dy = max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        area = (self.x2 - self.x1) * (self.y2 - self.y1)
        other_area = (other.x2 - other.x1) * (other.y2 - other.y1)
        return dx * dy / (area + other_area - dx * dy)
