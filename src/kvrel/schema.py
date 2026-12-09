"""Core data model: blocks, relations and documents."""
from __future__ import annotations

from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]  # x, y, width, height in image pixels


@dataclass(frozen=True)
class Block:
    """An axis-aligned rectangle around one line of text with one role."""

    id: str
    bbox: BBox
    text: str | None = None


@dataclass(frozen=True)
class OcrBox:
    """One element returned by the OCR engine: text (may span several lines,
    separated by "\\n") and its rectangle in image pixels. OCR boxes do not follow
    the block unit; the block builder turns them into blocks."""

    text: str
    box: BBox
    category: str = "Text"


@dataclass(frozen=True)
class Relation:
    """Joins a set of label blocks to a set of value blocks (by block id)."""

    labels: frozenset[str]
    values: frozenset[str]


@dataclass
class Document:
    doc_id: str
    blocks: list[Block] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    template: str | None = None          # ground truth only (needed for averaging)
    width: float | None = None           # image size in pixels
    height: float | None = None

    @classmethod
    def empty(cls, doc_id: str) -> "Document":
        return cls(doc_id=doc_id)
