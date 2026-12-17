import random

from backend.audio import CALLER_RATE, CallerAudio
from backend.speech import MAX_SEGMENT_CHARS, SegmentBuilder


def segments_of(text: str, pieces: int | None = None, seed: int = 0) -> list[tuple[str, str]]:
    """Feed ``text`` in random-sized deltas (as a token stream would) and return (emotion, text) pairs."""
    builder, out, rng, i = SegmentBuilder(), [], random.Random(seed), 0
    while i < len(text):
        n = rng.randint(1, 6) if pieces is None else max(1, len(text) // pieces)
        out += builder.feed(text[i : i + n])
        i += n
    out += builder.finish()
    return [(s.emotion, s.text) for s in out]


def test_tags_and_sentences():
    text = "[happy] That's amazing news, congratulations! [excited] I can tell how thrilled you are, and you deserve it."
    for seed in range(20):
        assert segments_of(text, seed=seed) == [
            ("happy", "That's amazing news, congratulations!"),
            ("happy", "I can tell how thrilled you are, and you deserve it."),
        ]


def test_same_emotion_splits_by_sentence():
    text = "[calm] First sentence. Second one? Third!"
    assert segments_of(text) == [("calm", "First sentence."), ("calm", "Second one?"), ("calm", "Third!")]


def test_abbreviations_numbers_and_quotes():
    text = '[neutral] Mr. Smith paid 3.5 dollars. He said "Hi." Then he left.'
    assert segments_of(text) == [
        ("neutral", "Mr. Smith paid 3.5 dollars."),
        ("neutral", 'He said "Hi."'),
        ("neutral", "Then he left."),
    ]


def test_untagged_and_unknown_tags():
    assert segments_of("Hello there. [weird] Bye.") == [("neutral", "Hello there."), ("neutral", "Bye.")]


def test_bracket_that_is_not_a_tag_is_kept():
    text = "[neutral] Use the [square bracket notation for arrays] here."
    assert segments_of(text) == [("neutral", "Use the [square bracket notation for arrays] here.")]


def test_later_tags_do_not_change_the_reply_emotion():
    text = ("[calm]Yes, I know Osaka.[happy]Dotonbori is a famous place there, with lots of lights and food."
            "[calm]Is there a place you like?")
    for seed in range(20):
        assert segments_of(text, seed=seed) == [
            ("calm", "Yes, I know Osaka."),
            ("calm", "Dotonbori is a famous place there, with lots of lights and food."),
            ("calm", "Is there a place you like?"),
        ]
    assert segments_of("[happy] Great, [serious] but careful.") == [("happy", "Great, but careful.")]
    assert segments_of("Hello there. [happy] Bye.") == [("neutral", "Hello there."), ("neutral", "Bye.")]


def test_long_sentence_is_split_at_clause():
    clause = "and then the keeper climbed the stairs, "
    text = "[calm] " + clause * 12 + "finally."
    segs = segments_of(text)
    assert len(segs) > 1
    assert all(len(t) <= MAX_SEGMENT_CHARS for _, t in segs)
    assert " ".join(t for _, t in segs) == " ".join((clause * 12 + "finally.").split())


def test_no_empty_or_punctuation_only_segments():
    assert segments_of("[happy] ... [sad] !") == []


def test_caller_audio_slicing():
    audio = CallerAudio(keep_s=1.0)
    one_second = b"\x01\x00" * CALLER_RATE
    audio.push(one_second)
    audio.push(b"\x02\x00" * CALLER_RATE)
    assert audio.end_ms == 2000
    assert audio.slice(0, 1000) == b""  # dropped
    assert audio.slice(1000, 1500) == b"\x02\x00" * (CALLER_RATE // 2)
