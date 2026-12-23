"""Transcript ingestion.

Accepts the formats teams actually have and normalises them into a
``Transcript``. Format is sniffed from content, not the file extension, because
in practice ``.json`` covers at least four incompatible shapes.

Supported:
  * AWS Transcribe JSON (with or without speaker labels)
  * OpenAI Whisper JSON (``segments`` array)
  * CallSense native JSON (a serialised ``Transcript``)
  * Generic ``{"segments": [...]}`` / ``{"turns": [...]}`` shapes
  * WebVTT and SRT subtitles
  * Diarised plain text (``Speaker 1: hello``)
  * Unlabelled plain text
"""

from __future__ import annotations

import codecs
import json
import re
from bisect import bisect
from collections import Counter
from typing import Any

from app.analysis.diarization import role_from_label
from app.analysis.lexicons import STOPWORDS
from app.analysis.text import clean_transcript_text, split_sentences
from app.core.errors import EmptyTranscriptError, UnsupportedFormatError
from app.domain.models import SpeakerRole, Transcript, TranscriptSegment

# A speaker name starts with a letter of any script ("Élodie", "Прия") and does not
# end a sentence, or it is a phone number. Its length is bounded, which bounds
# backtracking. `_reads_as_name` is stricter about what it accepts.
_NAME = r"(?P<speaker>[^\W\d_][^:<>\[\]{}?!;*\t]{0,80}?|\+\d[\d ().-]{5,20})"
_SPEAKER_LINE_RE = re.compile(
    # "[00:12] Rep: hi", "00:12 Rep: hi" and, in Markdown, "**Rep:** hi".
    r"^\s*(?:\[?(?P<ts>(?<=\[)[\d:.,]+|\d{1,3}(?::\d{2}){1,2})(?:\]\s*|\s+))?(?:\*\*)?"
    # The colon in "10:30" or "https://" does not end a name.
    + _NAME + r"\s*(?:\*\*)?(?!(?<=\d):\d|://)[:>](?:\*\*)?\s*"
    r"(?P<text>.*)$"
)
# "Dana Lee  0:12" or "Dana Lee (00:12):", with the speech on the lines below.
_SPEAKER_HEADER_RE = re.compile(
    "^" + _NAME + r"\s+[\[(]?(?P<ts>\d{1,2}(?::\d{2}){1,2})[\])]?(?:\s*:)?(?P<text>)$"
)
_VTT_CUE_RE = re.compile(
    r"(?P<start>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
)
# Tag and annotation patterns exclude their own opening character, here and in
# text.py: a match never scans past the next opener, which keeps parsing linear.
_VTT_VOICE_RE = re.compile(r"<v(?:\.[^\s<>]+)?\s([^<>]+)>", re.IGNORECASE)
_VTT_TAG_RE = re.compile(r"</?[a-z][^<>]*>")
_VTT_COMMENT_RE = re.compile(r"(?:WEBVTT|NOTE|STYLE|REGION)(?:\s|$)")


# Control characters no text file contains. NUL is handled separately.
_CONTROL_RE = re.compile(r"[\x01-\x08\x0e-\x19]")

# What other tools call the two sides of a sales call.
_ROLES: dict[str, SpeakerRole] = {
    **dict.fromkeys(
        ("rep", "agent", "assistant", "sales", "salesperson", "seller"),
        SpeakerRole.REP,
    ),
    **dict.fromkeys(
        ("prospect", "customer", "user", "client", "buyer", "lead"),
        SpeakerRole.PROSPECT,
    ),
}

# Beyond any clock a transcript could use, epoch milliseconds included.
_MAX_OFFSET = 1e13

# Where other tools put the words of a segment.
_TEXT_KEYS = ("text", "content", "transcript", "message", "utterance", "sentence")


def _timestamp_to_seconds(value: str) -> float | None:
    """Parse ``HH:MM:SS.mmm`` / ``MM:SS.mmm`` into seconds, if it is a time."""
    seconds = 0.0
    try:
        for part in value.replace(",", ".").split(":"):
            seconds = seconds * 60 + float(part)
    except ValueError:
        return None
    return seconds


def _coerce_offset(value: Any) -> float | None:
    """A usable time offset, or None: NaN, infinite and negative ones are not."""
    try:
        offset = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return offset if 0 <= offset < _MAX_OFFSET else None


def _storable(value: Any) -> str:
    """Text without the NULs and lone surrogates that JSON escapes can carry.

    Neither can be stored in PostgreSQL or encoded in a response.
    """
    text = str(value).replace("\x00", "")
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _finalise(
    raw_segments: list[dict[str, Any]],
    source_format: str,
    language: str = "en",
) -> Transcript:
    """Clean, drop empties and index a list of raw segment dicts."""
    segments: list[TranscriptSegment] = []
    for item in raw_segments:
        text = clean_transcript_text(_storable(item.get("text", "")))
        if not text:
            continue
        start = _coerce_offset(item.get("start_s"))
        end = _coerce_offset(item.get("end_s"))
        if start is not None and end is not None and end < start:
            start = end = None
        segments.append(
            TranscriptSegment(
                index=len(segments),
                speaker=_storable(item.get("speaker") or "unknown"),
                role=item.get("role", SpeakerRole.UNKNOWN),
                text=text,
                start_s=start,
                end_s=end,
            )
        )
    if not segments:
        raise EmptyTranscriptError(
            "Transcript contains no usable text after cleaning",
            source_format=source_format,
        )
    return Transcript(
        source_format=source_format,
        segments=segments,
        language=_storable(language or "en"),
    )


# --------------------------------------------------------------------------
# JSON dialects
# --------------------------------------------------------------------------


def _parse_aws_transcribe(payload: dict[str, Any]) -> Transcript:
    """AWS Transcribe output.

    When speaker labels are present, items are grouped into turns by the
    ``speaker_labels`` segment list. Otherwise the flat transcript string is
    split into sentences so downstream timeline analysis still has structure.
    """
    results = payload["results"]
    language = (payload.get("LanguageCode") or "en").split("-")[0]

    items = results.get("items") or []
    labels = (results.get("speaker_labels") or {}).get("segments") or []

    if labels and items:
        # Labels say which segment each start time belongs to. Walking the items
        # themselves keeps every word, and the punctuation that follows it:
        # punctuation carries no timing, so no label refers to it.
        segment_at = {
            entry["start_time"]: index
            for index, seg in enumerate(labels)
            for entry in seg.get("items", [])
        }
        words: list[list[str]] = [[] for _ in labels]
        current = 0
        for item in items if segment_at else []:
            content = item["alternatives"][0]["content"]
            if item.get("type") != "punctuation":
                current = segment_at.get(item.get("start_time"), current)
                words[current].append(" " + content)
            elif words[current]:
                words[current].append(content)
        raw: list[dict[str, Any]] = [
            {
                "speaker": seg.get("speaker_label", "unknown"),
                "text": "".join(spoken),
                "start_s": seg.get("start_time"),
                "end_s": seg.get("end_time"),
            }
            for seg, spoken in zip(labels, words, strict=True)
            if spoken
        ]
        if raw:
            return _finalise(raw, "aws_transcribe", language)

    transcripts = results.get("transcripts", [])
    if not transcripts:
        raise UnsupportedFormatError("AWS Transcribe payload has no transcripts")
    text = transcripts[0].get("transcript", "")
    raw = [{"speaker": "unknown", "text": sentence} for sentence in split_sentences(text)]
    return _finalise(raw or [{"speaker": "unknown", "text": text}],
                     "aws_transcribe", language)


def _in_milliseconds(raw: list[dict[str, Any]]) -> bool:
    """True when whole-number timings only make sense as milliseconds.

    Tools disagree on the unit under the same key: AssemblyAI ``utterances`` are
    in milliseconds, Deepgram's in seconds. The words settle it. People speak
    several characters a second in any language, while milliseconds read as
    seconds give one character a minute.
    """
    spoken = 0
    length = 0
    for item in raw:
        start, end = item["start_s"], item["end_s"]
        if type(start) is not int or type(end) is not int:
            return False
        spoken += len(str(item["text"]))
        length += max(0, end - start)
    return length > 10 * spoken


def _parse_segment_list(
    payload: dict[str, Any], key: str, source_format: str
) -> Transcript:
    """Whisper-style and generic ``{key: [{start, end, text, speaker}]}``."""
    raw: list[dict[str, Any]] = []
    for number, item in enumerate(payload[key], start=1):
        if isinstance(item, str):
            item = {"text": item}
        if not isinstance(item, dict):
            raise UnsupportedFormatError(f"Cannot read segment {number}")
        text = next(filter(None, map(item.get, _TEXT_KEYS)), "")
        if isinstance(text, (dict, list)):
            raise UnsupportedFormatError("Segment text must be a string")
        label = str(item.get("role") or "")
        role = (
            _ROLES.get(label.strip().lower())
            or role_from_label(label)
            or SpeakerRole.UNKNOWN
        )
        # Chat-style exports name nobody: the role is what tells turns apart.
        nameless = label if role is SpeakerRole.UNKNOWN else role.value
        raw.append({
            "speaker": item.get("speaker") or item.get("speaker_label") or nameless,
            "role": role,
            "text": text,
            "start_s": item.get("start", item.get("start_s")),
            "end_s": item.get("end", item.get("end_s")),
        })
    if key == "utterances" and _in_milliseconds(raw):
        for turn in raw:
            turn["start_s"] /= 1000
            turn["end_s"] /= 1000
    return _finalise(raw, source_format, payload.get("language", "en"))


def parse_json(payload: dict[str, Any]) -> Transcript:
    """Dispatch on the shape of a decoded JSON transcript."""
    if "results" in payload and isinstance(payload["results"], dict):
        return _parse_aws_transcribe(payload)

    # Native CallSense transcript round-trips exactly.
    if payload.get("source_format") and isinstance(payload.get("segments"), list):
        # The database column holds 32 characters.
        source_format = _storable(payload["source_format"])[:32]
        return _parse_segment_list(payload, "segments", source_format)

    if isinstance(payload.get("segments"), list):
        is_whisper = "language" in payload or "duration" in payload
        fmt = "whisper" if is_whisper else "segments_json"
        return _parse_segment_list(payload, "segments", fmt)

    for key in ("turns", "utterances", "messages"):
        if isinstance(payload.get(key), list):
            return _parse_segment_list(payload, key, f"{key}_json")

    if isinstance(payload.get("transcript"), str):
        return parse_text(payload["transcript"])

    if isinstance(payload.get("text"), str):
        return parse_text(payload["text"])

    raise UnsupportedFormatError(
        "Unrecognised JSON transcript shape",
        top_level_keys=sorted(_storable(key) for key in payload)[:12],
    )


# --------------------------------------------------------------------------
# Speaker labels
# --------------------------------------------------------------------------


def _clean_lines(content: str) -> list[str]:
    return [" ".join(line.split()) for line in content.splitlines()]


def _reads_as_name(label: str) -> bool:
    """False for the start of a sentence, such as "and the thing is: price"."""
    if "+" in label:
        return label.startswith("+")
    words = [word.strip("\"\u201c\u201d',.()") or word for word in label.split()]
    opens_a_sentence = words[0].lower() in STOPWORDS
    if len(label) > 40 or any(mark in label for mark in ",\"\u201c\u201d"):
        # "Karel Novák, CFO" or "Ann Lee, head of ops", but not "We need three
        # things, honestly" or "Gong, Outreach and HubSpot".
        name = label.partition(",")[0].split()
        return not (
            opens_a_sentence
            or "and" in words
            or any(word[0].islower() for word in (words[0], name[-1]))
            or (words[-1][0].islower() and len(name) < 2)
        )
    return (
        len(words) == 1
        or not (words[0][0].islower() or words[-1][0].islower())
        or not (opens_a_sentence or STOPWORDS.intersection(words))
    )


def _find_turns(pattern: re.Pattern[str], lines: list[str]) -> dict[int, re.Match[str]]:
    """Lines that open a speaker's turn, by line number.

    A label that recurs is a speaker. One that appears once must also carry
    something and look like a name, with a capital where the recurring ones have
    one. Otherwise it is a line of speech that happens to contain a colon.
    """
    matches = {i: m for i, line in enumerate(lines) if (m := pattern.match(line))}
    seen = Counter(m["speaker"].lower() for m in matches.values())
    recurring = {i: m for i, m in matches.items() if seen[m["speaker"].lower()] > 1}
    capitalised = bool(recurring) and not any(
        m["speaker"][0].islower() for m in recurring.values()
    )

    on_own_line = any(not m["text"] for m in recurring.values())

    def is_speaker(i: int, match: re.Match[str]) -> bool:
        name = match["speaker"]
        return (
            bool(match["text"] or match["ts"] or on_own_line)
            and _reads_as_name(name)
            and not (capitalised and name[0].islower())
            # "Honestly, Dana: ..." may be the middle of a wrapped sentence.
            and not ("," in name and not match["ts"] and i and _runs_on(lines[i - 1]))
        )

    return {i: m for i, m in matches.items() if i in recurring or is_speaker(i, m)}


def _runs_on(line: str) -> bool:
    """Whether a line stops in the middle of a sentence."""
    return bool(line) and line[-1] not in ".?!:\u2026\"\u201d')-\u2014"


def _without_times_in_speech(
    headers: dict[int, re.Match[str]], line_count: int
) -> dict[int, re.Match[str]]:
    """Drop lines like "Let's meet Tuesday 10:30" from the "Name 0:12" headers.

    A label that appears once is speech when nothing is said under it, or when
    its time does not fit between the headers around it.
    """
    seen = Counter(m["speaker"].lower() for m in headers.values())
    numbers = [i for i in headers if seen[headers[i]["speaker"].lower()] > 1]
    times = [_timestamp_to_seconds(headers[i]["ts"]) or 0.0 for i in numbers]

    def is_header(i: int) -> bool:
        if seen[headers[i]["speaker"].lower()] > 1:
            return True
        time = _timestamp_to_seconds(headers[i]["ts"]) or 0.0
        after = bisect(numbers, i)
        return (
            i + 1 < line_count
            and i + 1 not in headers
            and (after == 0 or times[after - 1] <= time)
            and (after == len(times) or time <= times[after])
        )

    return {i: m for i, m in headers.items() if is_header(i)}


# --------------------------------------------------------------------------
# Subtitles
# --------------------------------------------------------------------------


def _subtitle_cues(
    content: str, is_vtt: bool
) -> list[tuple[re.Match[str], list[str]]]:
    """Each cue's timing with its lines of text, in order.

    Only headers, comments, cue numbers and cue identifiers are left out. Text
    separated from its cue by a blank line still belongs to that cue.
    """
    # Padded so that the lines around the first and last line can be inspected.
    lines = ["", *_clean_lines(content), "", ""]
    timings = [_VTT_CUE_RE.search(line) for line in lines]
    cues: list[tuple[re.Match[str], list[str]]] = []
    leading: list[str] = []
    is_comment = False
    for i in range(1, len(lines) - 2):
        line, timing = lines[i], timings[i]
        starts_block = not lines[i - 1]
        if starts_block:
            is_comment = is_vtt and _VTT_COMMENT_RE.match(line) is not None
        if timing:
            is_comment = False
            # Whisper's console output puts the text after a bracketed timing.
            # Anything else after a timing is cue settings.
            rest = line[timing.end():]
            text = rest[1:] if rest.startswith("]") else ""
            cues.append((timing, [*leading, text]))
            leading = []
            continue

        names_next_cue = timings[i + 1] and (starts_block or line.isdigit())
        # Double-spaced files put a blank line between the number and the timing.
        numbers_next_cue = (
            line == str(len(cues) + 1) and not lines[i + 1] and timings[i + 2]
        )
        if not line or is_comment or names_next_cue or numbers_next_cue:
            continue
        if cues:
            cues[-1][1].append(line)
        elif not is_vtt:
            leading.append(line)
    return cues


def parse_subtitles(content: str) -> Transcript:
    """WebVTT / SRT. Cue numbers and styling blocks are discarded."""
    is_vtt = "WEBVTT" in content[:64].upper()
    cues = _subtitle_cues(content, is_vtt)
    if not cues:
        raise UnsupportedFormatError("No subtitle cues found")

    # (cue number, voice tag or None, text): one per voice, or per line without one.
    said: list[tuple[int, str | None, str]] = []
    for number, (_, lines) in enumerate(cues):
        untagged, *voices = _VTT_VOICE_RE.split("\n".join(lines))
        said += [(number, None, line) for line in untagged.split("\n")]
        said += [
            (number, name.strip(), text.replace("\n", " "))
            for name, text in zip(voices[::2], voices[1::2], strict=True)
        ]
    said = [(cue, name, _VTT_TAG_RE.sub("", text).strip()) for cue, name, text in said]

    # A leading "Name:" inside the cue is a common diarisation convention.
    labels = _find_turns(
        _SPEAKER_LINE_RE, ["" if name else text for _, name, text in said]
    )
    turns: list[list[dict[str, Any]]] = [[] for _ in cues]
    for i, (number, name, text) in enumerate(said):
        if label := labels.get(i):
            name, text = label["speaker"], label["text"]
        if name or not turns[number]:
            turns[number].append({"speaker": name or "unknown", "text": text})
        else:
            turns[number][-1]["text"] += f" {text}"

    raw: list[dict[str, Any]] = []
    for (timing, _), spoken in zip(cues, turns, strict=True):
        raw += _share_time(timing, [turn for turn in spoken if turn["text"].strip()])
    return _finalise(raw, "vtt" if is_vtt else "srt")


def _share_time(
    timing: re.Match[str], turns: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Give each of a cue's turns its part of the cue, by length.

    The file says only when the cue starts and ends. With the full time for each,
    two speakers would seem to talk over each other.
    """
    start = _timestamp_to_seconds(timing.group("start"))
    end = _timestamp_to_seconds(timing.group("end"))
    if start is None or end is None or len(turns) < 2:
        return [turn | {"start_s": start, "end_s": end} for turn in turns]
    total = sum(len(turn["text"]) for turn in turns)
    shared = []
    for turn in turns:
        until = start + (end - start) * len(turn["text"]) / total
        total -= len(turn["text"])
        shared.append(turn | {"start_s": start, "end_s": until})
        start = until
    return shared


# --------------------------------------------------------------------------
# Plain text
# --------------------------------------------------------------------------


def parse_text(content: str) -> Transcript:
    """Diarised or undiarised plain text.

    A document counts as diarised when at least two distinct speakers appear and
    either a third of its non-empty lines open a turn or two speakers recur. The
    threshold avoids misreading prose containing a stray colon as a transcript.

    A line that opens no turn continues the one above it, as in a file wrapped
    at a fixed width. Text above the first label joins the first turn: nothing
    in the file is left out.
    """
    lines = [line for line in _clean_lines(content) if line]
    if not lines:
        raise EmptyTranscriptError("Transcript is empty")

    turns = max(
        _find_turns(_SPEAKER_LINE_RE, lines),
        _without_times_in_speech(_find_turns(_SPEAKER_HEADER_RE, lines), len(lines)),
        key=len,
    )
    speakers = Counter(m["speaker"].lower() for m in turns.values())
    recurring = sum(count > 1 for count in speakers.values())
    if len(speakers) >= 2 and (
        len(turns) >= max(2, len(lines) // 3) or recurring >= 2
    ):
        raw: list[dict[str, Any]] = []
        spoken = lines[: min(turns)]
        for i in range(min(turns), len(lines)):
            turn = turns.get(i)
            if turn is None:
                spoken.append(lines[i])
                continue
            if raw:
                spoken = []
            spoken.append(turn["text"])
            raw.append({
                "speaker": turn["speaker"],
                "text": spoken,
                "start_s": _timestamp_to_seconds(turn["ts"]) if turn["ts"] else None,
            })
        for item in raw:
            item["text"] = " ".join(item["text"])
        return _finalise(raw, "diarized_text")

    # Undiarised: split into sentences so the timeline still has resolution.
    sentences = split_sentences(content)
    raw = [{"speaker": "unknown", "text": s} for s in sentences]
    return _finalise(raw or [{"speaker": "unknown", "text": content}], "plain_text")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def _decode(content: bytes) -> str:
    """Bytes to text, honouring a byte-order mark. Never fails on a stray byte."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return content.decode("utf-16", errors="replace")
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        # No valid multi-byte sequence at all means a Windows "ANSI" file, whose
        # apostrophes and accents would otherwise be lost. Any other file is
        # UTF-8 with damage: replacement characters are recoverable, a rejected
        # transcript is not.
        legacy = content.decode("utf-8", errors="ignore").isascii()
        return content.decode("cp1252" if legacy else "utf-8", errors="replace")


def parse_transcript(content: str | bytes, filename: str | None = None) -> Transcript:
    """Parse any supported transcript. Format is detected from content.

    Args:
        content: Raw transcript bytes or text.
        filename: Optional, used only to improve error messages.

    Raises:
        EmptyTranscriptError: Nothing usable after cleaning.
        UnsupportedFormatError: Content matched no known dialect.
    """
    text = _decode(content) if isinstance(content, bytes) else content
    text = text.removeprefix("\ufeff").replace("\x00", "")

    if not text.strip():
        raise EmptyTranscriptError("Transcript is empty", filename=filename)

    if len(_CONTROL_RE.findall(text)) > len(text) / 100:
        raise UnsupportedFormatError(
            "Content looks like a binary file, not a text transcript",
            filename=filename,
        )

    stripped = text.lstrip()

    if stripped.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except RecursionError as exc:
            raise UnsupportedFormatError(
                "JSON is nested too deeply to be a transcript", filename=filename
            ) from exc
        except json.JSONDecodeError as exc:
            # A leading '{' means JSON was clearly intended, so report the
            # parse error. A leading '[' does not: transcripts routinely open
            # with an annotation like "[inaudible]" or "[00:01] Rep: ...", and
            # rejecting those as malformed JSON would be wrong.
            if stripped.startswith("{"):
                raise UnsupportedFormatError(
                    f"Content looks like JSON but failed to parse: {exc.msg}",
                    filename=filename, line=exc.lineno,
                ) from exc
            payload = None
        except ValueError as exc:  # A number too long to convert.
            raise UnsupportedFormatError(
                "Content looks like JSON but failed to parse: a number is too long",
                filename=filename,
            ) from exc

        if payload is not None:
            if isinstance(payload, list):
                payload = {"segments": payload}
            if not isinstance(payload, dict):
                raise UnsupportedFormatError(
                    "JSON transcript must be an object or array", filename=filename
                )
            try:
                return parse_json(payload)
            except (
                AttributeError, IndexError, KeyError, OverflowError, RecursionError,
                TypeError, ValueError,
            ) as exc:
                # The payload's structure is the caller's, so a field of the
                # wrong shape is their error to fix, not an internal one.
                raise UnsupportedFormatError(
                    "JSON transcript is malformed", filename=filename
                ) from exc

    if stripped.upper().startswith("WEBVTT") or _VTT_CUE_RE.search(text[:4000]):
        return parse_subtitles(text)

    return parse_text(text)
