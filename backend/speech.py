"""From the Thinker's streamed text to speakable segments: emotion tags and sentence boundaries.

The Thinker is asked to start every sentence with a tag such as ``[happy]``. A segment is one
sentence (or a long sentence's piece) with the emotion that was in force when it was written;
the emotion becomes the TTS ``instructions`` for that segment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EMOTIONS: dict[str, str | None] = {
    "neutral": None,
    "happy": "Speak in a cheerful, warm and upbeat tone.",
    "excited": "Speak in an excited, energetic and enthusiastic tone.",
    "sad": "Speak slowly in a sad, subdued voice.",
    "empathetic": "Speak in a soft, caring and empathetic tone.",
    "calm": "Speak in a calm, gentle and reassuring voice.",
    "surprised": "Speak in a surprised, astonished tone.",
    "serious": "Speak in a serious, focused and steady tone.",
    "whisper": "Whisper softly, as if telling a secret.",
}
DEFAULT_EMOTION = "neutral"
TAG_LIST = " ".join(f"[{name}]" for name in EMOTIONS)

SENTENCE_END = ".!?…"
CLOSERS = "\"')]”’"
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "jr", "sr", "prof", "approx", "no"}
MAX_TAG_CHARS = 16
MAX_SEGMENT_CHARS = 240
WORD = re.compile(r"[A-Za-z0-9]")


@dataclass
class Segment:
    index: int
    emotion: str
    text: str

    @property
    def instructions(self) -> str | None:
        return EMOTIONS.get(self.emotion)

    @property
    def tagged(self) -> str:
        """The segment as the Thinker wrote it, for the conversation history."""
        return f"[{self.emotion}] {self.text}"


class SegmentBuilder:
    """Feed text deltas in order; collect finished segments."""

    def __init__(self) -> None:
        self.emotion = DEFAULT_EMOTION
        self.pending = ""  # text of the current segment, not yet emitted
        self.tag: str | None = None  # characters after an unclosed '['
        self.count = 0

    def feed(self, delta: str) -> list[Segment]:
        out: list[Segment] = []
        for ch in delta:
            if self.tag is not None:
                if ch == "]":
                    self._close_tag(out)
                elif len(self.tag) >= MAX_TAG_CHARS or ch in "[\n":
                    self.pending += "[" + self.tag  # not a tag after all
                    self.tag = None
                    self._take(ch, out)
                else:
                    self.tag += ch
                continue
            if ch == "[":
                self.tag = ""
                continue
            self._take(ch, out)
        return out

    def finish(self) -> list[Segment]:
        out: list[Segment] = []
        if self.tag is not None:
            self.pending += "[" + self.tag
            self.tag = None
        self._emit(out)
        return out

    def _close_tag(self, out: list[Segment]) -> None:
        name = self.tag.strip().lower()
        self.tag = None
        if name in EMOTIONS:
            if name != self.emotion:
                self._emit(out)  # a new emotion starts a new segment
                self.emotion = name
        # an unknown tag is dropped: it must not be spoken

    def _take(self, ch: str, out: list[Segment]) -> None:
        # A sentence ends at terminal punctuation (and closing quotes) followed by whitespace.
        if ch.isspace() and self._ends_sentence():
            self._emit(out)
            return
        self.pending += ch
        if len(self.pending) >= MAX_SEGMENT_CHARS:
            self._split_long(out)

    def _ends_sentence(self) -> bool:
        text = self.pending.rstrip(CLOSERS)
        if not text or text[-1] not in SENTENCE_END:
            return False
        if text[-1] == ".":
            word = text[:-1].rsplit(None, 1)[-1].lower() if text[:-1].split() else ""
            if word.lstrip("(\"'") in ABBREVIATIONS or (len(word) == 1 and word.isalpha()):
                return False
        return True

    def _split_long(self, out: list[Segment]) -> None:
        """Cut an overlong sentence at its last clause break (or space) so TTS can start."""
        text = self.pending
        for breaks in (",;:", " "):
            cut = max(text.rfind(b) for b in breaks)
            if cut > MAX_SEGMENT_CHARS // 3:
                self.pending = text[: cut + 1]
                rest = text[cut + 1 :]
                self._emit(out)
                self.pending = rest.lstrip()
                return

    def _emit(self, out: list[Segment]) -> None:
        text = " ".join(self.pending.split())
        self.pending = ""
        if WORD.search(text):
            out.append(Segment(self.count, self.emotion, text))
            self.count += 1
