"""Text normalization and multi-source transcript alignment without fabricating timestamps."""
from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
import unicodedata

from opencc import OpenCC

from .loaders import Segment, TranscriptSource

ESTIMATED_CONFIDENCE_THRESHOLD = 0.35


def get_project_opencc_config() -> str:
    """Read OPENCC_CONFIG from app.config without mutating or overriding user settings."""
    try:
        from app.config import OPENCC_CONFIG  # type: ignore

        if isinstance(OPENCC_CONFIG, str) and OPENCC_CONFIG.strip():
            return OPENCC_CONFIG.strip()
    except Exception:
        pass
    return "s2t"


class TextNormalizer:
    """Normalizes temporary comparison copies only; original transcripts are never mutated."""

    def __init__(self, opencc_config: str | None = None):
        self.opencc_config = opencc_config or get_project_opencc_config()
        self._cc = OpenCC(self.opencc_config)

    @property
    def rules_description(self) -> list[str]:
        return [
            f"OpenCC({self.opencc_config}) for comparison copy only",
            "Unicode NFKC normalization",
            "Lowercase ASCII letters for comparison matching",
            "Strip whitespace and Unicode punctuation (category P) for comparison matching",
            "Original transcripts are preserved unmodified",
        ]

    def normalize(self, text: str) -> str:
        if not text:
            return ""
        converted = self._cc.convert(text)
        nfkc = unicodedata.normalize("NFKC", converted)
        chars: list[str] = []
        for ch in nfkc:
            if ch.isspace():
                continue
            if unicodedata.category(ch).startswith("P"):
                continue
            chars.append(ch.lower() if "A" <= ch <= "Z" else ch)
        return "".join(chars)

    def normalize_with_index_map(self, text: str) -> tuple[str, list[int]]:
        """Return (normalized_text, orig_index_per_norm_char) to slice original text cleanly."""
        norm_chars: list[str] = []
        index_map: list[int] = []
        for idx, ch in enumerate(text):
            converted = self._cc.convert(ch)
            nfkc = unicodedata.normalize("NFKC", converted)
            for c in nfkc:
                if c.isspace() or unicodedata.category(c).startswith("P"):
                    continue
                norm_chars.append(c.lower() if "A" <= c <= "Z" else c)
                index_map.append(idx)
        return "".join(norm_chars), index_map


@dataclass
class AlignedSourceSlot:
    text: str
    start: float | None = None
    end: float | None = None
    timestamp_status: str = "none"  # exact | estimated | invalid | none
    alignment_confidence: float | None = None


@dataclass
class AlignedUnit:
    unit_id: int
    start: float | None
    end: float | None
    timestamp_status: str  # exact | estimated | invalid | none
    alignment_confidence: float | None
    slots: dict[str, AlignedSourceSlot] = field(default_factory=dict)


def _split_into_sentences(text: str) -> list[str]:
    """Fallback splitter when no source has segments/timestamps."""
    if not text.strip():
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?.\n])", text) if p.strip()]
    if len(parts) > 1:
        return parts
    # If there is no punctuation at all, chunk into ~35-char readable units
    cleaned = text.strip()
    chunk_size = 35
    return [cleaned[i : i + chunk_size].strip() for i in range(0, len(cleaned), chunk_size) if cleaned[i : i + chunk_size].strip()]


def _align_full_text_to_anchor_segments(
    anchor_segments: list[Segment],
    target_text: str,
    normalizer: TextNormalizer,
) -> list[AlignedSourceSlot]:
    """Align an unsegmented/full-text source to anchor segments via SequenceMatcher."""
    if not target_text.strip():
        return [AlignedSourceSlot(text="", timestamp_status="none", alignment_confidence=0.0) for _ in anchor_segments]

    anchor_norm_parts: list[str] = []
    anchor_spans: list[tuple[int, int]] = []
    cursor = 0
    for seg in anchor_segments:
        norm = normalizer.normalize(seg.text)
        start_pos = cursor
        cursor += len(norm)
        anchor_norm_parts.append(norm)
        anchor_spans.append((start_pos, cursor))

    anchor_norm = "".join(anchor_norm_parts)
    target_norm, target_index_map = normalizer.normalize_with_index_map(target_text)

    if not anchor_norm or not target_norm:
        return [AlignedSourceSlot(text="", timestamp_status="none", alignment_confidence=0.0) for _ in anchor_segments]

    matcher = difflib.SequenceMatcher(None, anchor_norm, target_norm, autojunk=False)
    opcodes = matcher.get_opcodes()

    # Build monotonic mapping from each anchor normalized char position to target normalized char position
    pos_map = [0] * (len(anchor_norm) + 1)
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                pos_map[i1 + offset] = j1 + offset
            pos_map[i2] = j2
        elif tag in ("replace", "delete"):
            span_a = max(1, i2 - i1)
            span_b = j2 - j1
            for offset in range(i2 - i1 + 1):
                pos_map[i1 + offset] = j1 + round((offset / span_a) * span_b)
        elif tag == "insert":
            pos_map[i2] = j2

    slots: list[AlignedSourceSlot] = []
    for seg, (a_start, a_end) in zip(anchor_segments, anchor_spans):
        b_start = pos_map[a_start]
        b_end = pos_map[a_end]
        if b_end < b_start:
            b_end = b_start

        if b_start < b_end and b_start < len(target_index_map):
            raw_start = target_index_map[b_start]
            raw_end = target_index_map[min(b_end - 1, len(target_index_map) - 1)] + 1
            next_raw_start = (
                target_index_map[b_end] if b_end < len(target_index_map) else len(target_text)
            )
            # Keep trailing punctuation attached to this segment without overlapping the next segment
            while raw_end < next_raw_start and unicodedata.category(target_text[raw_end]).startswith("P"):
                raw_end += 1
            sliced_text = target_text[raw_start:raw_end].strip()
        else:
            sliced_text = ""

        seg_norm = anchor_norm[a_start:a_end]
        slice_norm = target_norm[b_start:b_end]
        conf = round(difflib.SequenceMatcher(None, seg_norm, slice_norm, autojunk=False).ratio(), 3) if (seg_norm or slice_norm) else 0.0

        # Timestamp inheritance: ONLY mark as estimated if anchor has a valid timestamp AND confidence >= threshold.
        if seg.timestamp_status == "exact" and seg.start is not None and seg.end is not None and conf >= ESTIMATED_CONFIDENCE_THRESHOLD:
            ts_start, ts_end, ts_status = seg.start, seg.end, "estimated"
        else:
            ts_start, ts_end, ts_status = None, None, "none"

        slots.append(
            AlignedSourceSlot(
                text=sliced_text,
                start=ts_start,
                end=ts_end,
                timestamp_status=ts_status,
                alignment_confidence=conf,
            )
        )

    return slots


def _align_timestamped_to_anchor(
    anchor_segments: list[Segment],
    other_source: TranscriptSource,
    normalizer: TextNormalizer,
) -> list[AlignedSourceSlot]:
    """Align another timestamped source by time overlap first, falling back to text alignment."""
    valid_other = [s for s in other_source.segments if s.timestamp_status == "exact" and s.start is not None and s.end is not None]
    if not valid_other:
        return _align_full_text_to_anchor_segments(anchor_segments, other_source.full_text, normalizer)

    slots: list[AlignedSourceSlot] = []
    for seg in anchor_segments:
        if seg.timestamp_status != "exact" or seg.start is None or seg.end is None:
            slots.append(AlignedSourceSlot(text="", timestamp_status="none", alignment_confidence=0.0))
            continue

        overlapping: list[Segment] = []
        for cand in valid_other:
            assert cand.start is not None and cand.end is not None
            overlap = min(seg.end, cand.end) - max(seg.start, cand.start)
            if overlap > 0:
                overlapping.append(cand)

        if not overlapping:
            slots.append(AlignedSourceSlot(text="", timestamp_status="none", alignment_confidence=0.0))
            continue

        merged_text = " ".join(c.text for c in overlapping).strip()
        conf = round(
            difflib.SequenceMatcher(
                None,
                normalizer.normalize(seg.text),
                normalizer.normalize(merged_text),
                autojunk=False,
            ).ratio(),
            3,
        )
        slots.append(
            AlignedSourceSlot(
                text=merged_text,
                start=overlapping[0].start,
                end=overlapping[-1].end,
                timestamp_status="exact",
                alignment_confidence=conf,
            )
        )
    return slots


def align_sources(
    sources: dict[str, TranscriptSource],
    normalizer: TextNormalizer,
) -> tuple[list[AlignedUnit], str | None]:
    """Align up to 3 sources (notebooklm, breeze, paraformer) onto a shared segment sequence."""
    if not sources:
        return [], None

    # Choose anchor: prefer timestamped breeze -> any timestamped source -> segmented source -> first source
    anchor_key: str | None = None
    if "breeze" in sources and sources["breeze"].segments:
        anchor_key = "breeze"
    else:
        for key, src in sources.items():
            if src.has_timestamps and src.segments:
                anchor_key = key
                break
        if anchor_key is None:
            for key, src in sources.items():
                if src.segments:
                    anchor_key = key
                    break
        if anchor_key is None:
            anchor_key = next(iter(sources.keys()))

    anchor_src = sources[anchor_key]
    if anchor_src.segments:
        anchor_segments = anchor_src.segments
    else:
        # No timestamps or segments in any source: split into readable units with NO timestamps
        sentences = _split_into_sentences(anchor_src.full_text)
        anchor_segments = [
            Segment(index=i, text=s, start=None, end=None, timestamp_status="none")
            for i, s in enumerate(sentences)
        ]

    aligned_by_source: dict[str, list[AlignedSourceSlot]] = {}
    aligned_by_source[anchor_key] = [
        AlignedSourceSlot(
            text=seg.text,
            start=seg.start,
            end=seg.end,
            timestamp_status=seg.timestamp_status,
            alignment_confidence=1.0,
        )
        for seg in anchor_segments
    ]

    for key, src in sources.items():
        if key == anchor_key:
            continue
        if src.has_timestamps and anchor_src.has_timestamps:
            aligned_by_source[key] = _align_timestamped_to_anchor(anchor_segments, src, normalizer)
        else:
            aligned_by_source[key] = _align_full_text_to_anchor_segments(anchor_segments, src.full_text, normalizer)

    units: list[AlignedUnit] = []
    for idx, seg in enumerate(anchor_segments):
        slots = {key: aligned_by_source[key][idx] for key in sources}
        conf_values = [
            slot.alignment_confidence
            for k, slot in slots.items()
            if k != anchor_key and slot.alignment_confidence is not None
        ]
        unit_conf = round(sum(conf_values) / len(conf_values), 3) if conf_values else 1.0

        units.append(
            AlignedUnit(
                unit_id=idx + 1,
                start=seg.start if seg.timestamp_status == "exact" else None,
                end=seg.end if seg.timestamp_status == "exact" else None,
                timestamp_status=seg.timestamp_status,
                alignment_confidence=unit_conf,
                slots=slots,
            )
        )

    return units, anchor_key
