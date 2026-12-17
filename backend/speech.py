"""From the Thinker's streamed text to speakable segments: emotion tags and sentence boundaries.

The Thinker is asked to start the reply with a tag such as ``[happy]``. The reply streams
one sentence or clause at a time, using the same TTS style for every segment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EMOTIONS: dict[str, str | None] = {
    "neutral": None,
    "happy": "Speak with a little warmth and brightness at a natural conversational pace.",
    "excited": "Sound a little excited while keeping a natural conversational pace.",
    "sad": "Sound gently sad at a natural conversational pace.",
    "empathetic": "Speak in a warm, empathetic voice at a natural conversational pace.",
    "calm": "Speak in a calm, warm and steady conversational voice at your usual pace and pitch.",
    "surprised": "Sound a little surprised in a natural conversational voice.",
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

    def history_text(self, text: str | None = None) -> str:
        """Serialize this segment with the reply's tag on its first segment."""
        prefix = f"[{self.emotion}] " if self.index == 0 else ""
        return prefix + (self.text if text is None else text)


class SegmentBuilder:
    """Feed text deltas in order; collect finished segments."""

    def __init__(self) -> None:
        self.emotion: str | None = None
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
            if self.emotion is None and not WORD.search(self.pending):
                self.emotion = name
            if self._ends_sentence():
                self._emit(out)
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
            if self.emotion is None:
                self.emotion = DEFAULT_EMOTION
            out.append(Segment(self.count, self.emotion, text))
            self.count += 1


class LiveText:
    """Strip bracketed controls across delta boundaries and keep the leading style."""
    def __init__(self):
        self.pending = ""
        self.emotion = None

    def feed(self, delta: str, final: bool = False) -> str:
        self.pending += delta
        output = []
        while self.pending:
            before, opening, tail = self.pending.partition("[")
            output.append(before)
            if before.strip() and self.emotion is None:
                self.emotion = DEFAULT_EMOTION
            self.pending = ""
            if not opening:
                break
            name, close, rest = tail.partition("]")
            if len(name) <= MAX_TAG_CHARS and "[" not in name and "\n" not in name:
                if close:
                    if self.emotion is None and name.strip().lower() in EMOTIONS:
                        self.emotion = name.strip().lower()
                    self.pending = rest
                    continue
                if not final:
                    self.pending = opening + tail
                    break
            output.append(opening)
            self.pending = tail
        return "".join(output)
