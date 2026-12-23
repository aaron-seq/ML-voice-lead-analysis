"""Transcript parsing across every supported source format."""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import pytest

from app.analysis.parsing import parse_transcript
from app.core.errors import EmptyTranscriptError, UnsupportedFormatError
from app.domain.models import SpeakerRole

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "transcripts"


class TestPlainText:
    def test_diarised_text_splits_into_turns(self):
        transcript = parse_transcript(
            "Rep: Hello there.\nProspect: Hi, who is this?\nRep: Priya from Northwind."
        )
        assert transcript.source_format == "diarized_text"
        assert len(transcript.segments) == 3
        assert transcript.segments[0].speaker == "Rep"
        assert transcript.segments[1].text == "Hi, who is this?"

    @pytest.mark.parametrize(("line", "start"), [
        ("[00:12] {}: {}", 12.0), ("[12.5] {}: {}", 12.5), ("00:12 {}: {}", 12.0),
        ("01:00:12 {}: {}", 3612.0), ("**{}:** {}", None), ("**{}**: {}", None),
    ])
    def test_label_styles(self, line, start):
        transcript = parse_transcript("\n".join([
            line.format("Rep", "Hello at 10:30."),
            line.format("Dana Lee", "Hi, who is this?"),
            line.format("Rep", "Priya from Northwind."),
        ]))
        assert [(s.speaker, s.text, s.start_s) for s in transcript.segments] == [
            ("Rep", "Hello at 10:30.", start),
            ("Dana Lee", "Hi, who is this?", start),
            ("Rep", "Priya from Northwind.", start),
        ]

    def test_prose_is_not_mistaken_for_a_transcript(self):
        """A single stray colon must not turn prose into a diarised call."""
        transcript = parse_transcript(
            "The meeting covered three things: pricing, timeline and scope. "
            "It went well overall. We agreed to reconvene."
        )
        assert transcript.source_format == "plain_text"

    def test_undiarised_text_is_split_into_sentences(self):
        transcript = parse_transcript(
            "This is the first sentence. Here is a second one! And a third?"
        )
        assert transcript.source_format == "plain_text"
        assert len(transcript.segments) == 3

    def test_empty_input_is_rejected(self):
        with pytest.raises(EmptyTranscriptError):
            parse_transcript("   \n  \t ")

    def test_transcript_of_only_artifacts_is_rejected(self):
        """Cleaning must not silently produce a zero-content transcript."""
        with pytest.raises(EmptyTranscriptError):
            parse_transcript("[inaudible] [crosstalk] um uh [music]")


class TestAwsTranscribe:
    def test_speaker_labelled_output(self):
        payload = {
            "results": {
                "transcripts": [{"transcript": "hello there hi who is this"}],
                "speaker_labels": {
                    "segments": [
                        {
                            "speaker_label": "spk_0",
                            "start_time": "0.0",
                            "end_time": "1.5",
                            "items": [
                                {"start_time": "0.0"},
                                {"start_time": "0.5"},
                            ],
                        },
                        {
                            "speaker_label": "spk_1",
                            "start_time": "1.6",
                            "end_time": "3.0",
                            "items": [{"start_time": "1.6"}],
                        },
                    ]
                },
                "items": [
                    {"type": "pronunciation", "start_time": "0.0",
                     "alternatives": [{"content": "hello"}]},
                    {"type": "pronunciation", "start_time": "0.5",
                     "alternatives": [{"content": "there"}]},
                    {"type": "pronunciation", "start_time": "1.6",
                     "alternatives": [{"content": "hi"}]},
                ],
            }
        }
        transcript = parse_transcript(json.dumps(payload))
        assert transcript.source_format == "aws_transcribe"
        assert len(transcript.segments) == 2
        assert transcript.segments[0].text == "hello there"
        assert transcript.segments[0].start_s == 0.0
        assert transcript.duration_s == pytest.approx(3.0)

    def test_diarised_output_keeps_punctuation_and_every_word(self):
        """Punctuation has no start time; "well" has no label in this file."""
        def word(start: str, content: str) -> dict:
            return {"type": "pronunciation", "start_time": start,
                    "alternatives": [{"content": content}]}

        def mark(content: str) -> dict:
            return {"type": "punctuation", "alternatives": [{"content": content}]}

        payload = {"results": {
            "transcripts": [{"transcript": "Any budget? Yes, well, approved."}],
            "speaker_labels": {"segments": [
                {"speaker_label": "spk_0", "start_time": "0.0", "end_time": "1.0",
                 "items": [{"start_time": "0.0"}, {"start_time": "0.5"}]},
                {"speaker_label": "spk_1", "start_time": "1.6", "end_time": "3.0",
                 "items": [{"start_time": "1.6"}, {"start_time": "2.4"}]},
            ]},
            "items": [
                word("0.0", "Any"), word("0.5", "budget"), mark("?"),
                word("1.6", "Yes"), mark(","), word("2.0", "well"), mark(","),
                word("2.4", "approved"), mark("."),
            ],
        }}
        assert turns(json.dumps(payload)) == [
            ("spk_0", "Any budget?"), ("spk_1", "Yes, well, approved."),
        ]

    def test_falls_back_to_flat_transcript_without_labels(self):
        payload = {
            "results": {"transcripts": [{"transcript": "One sentence. Another one."}]}
        }
        transcript = parse_transcript(json.dumps(payload))
        assert transcript.source_format == "aws_transcribe"
        assert len(transcript.segments) == 2


class TestWhisperAndGenericJson:
    def test_whisper_segments(self):
        payload = {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "Hello there."},
                {"start": 2.0, "end": 4.0, "text": "Hi, who is this?"},
            ],
        }
        transcript = parse_transcript(json.dumps(payload))
        assert transcript.source_format == "whisper"
        assert transcript.segments[1].start_s == 2.0

    @pytest.mark.parametrize(
        ("scale", "texts"),
        [
            # AssemblyAI: whole milliseconds.
            (1000, ["Hello there, is there any budget for this?", "Yes."]),
            (1000, ["您好,请问这个项目有预算吗?", "有。"]),
            # The same call from a tool that rounds to whole seconds.
            (1, ["Hello there, is there any budget for this?", "Yes."]),
            (1, ["您好,请问这个项目有预算吗?", "有。"]),
        ],
    )
    def test_utterance_timings_come_out_in_seconds(self, scale, texts):
        payload = {"utterances": [
            {"speaker": "A", "text": texts[0], "start": 0, "end": 3 * scale},
            {"speaker": "B", "text": texts[1], "start": 4 * scale, "end": 5 * scale},
        ]}
        transcript = parse_transcript(json.dumps(payload))
        assert [(s.start_s, s.end_s) for s in transcript.segments] == [(0, 3), (4, 5)]

    def test_fractional_utterance_timings_are_seconds(self):
        payload = {"utterances": [
            {"speaker": "A", "text": "Hold on.", "start": 0.5, "end": 900.0},
        ]}
        assert parse_transcript(json.dumps(payload)).segments[0].end_s == 900.0

    def test_bare_array_is_treated_as_segments(self):
        payload = [{"speaker": "rep", "text": "Hello"}, {"speaker": "p", "text": "Hi"}]
        transcript = parse_transcript(json.dumps(payload))
        assert len(transcript.segments) == 2

    def test_unrecognised_json_shape_is_rejected(self):
        with pytest.raises(UnsupportedFormatError):
            parse_transcript(json.dumps({"foo": 1, "bar": [2]}))

    def test_malformed_json_reports_a_useful_error(self):
        with pytest.raises(UnsupportedFormatError) as exc:
            parse_transcript('{"segments": [')
        assert "failed to parse" in exc.value.message.lower()


class TestSubtitles:
    VTT = """WEBVTT

00:00:00.000 --> 00:00:02.500
<v Rep>Hello there, thanks for joining.

00:00:02.500 --> 00:00:05.000
<v Prospect>Happy to be here.
"""

    SRT = """1
00:00:00,000 --> 00:00:02,500
Rep: Hello there.

2
00:00:02,500 --> 00:00:05,000
Prospect: Hi.
"""

    def test_webvtt_with_voice_tags(self):
        transcript = parse_transcript(self.VTT)
        assert transcript.source_format == "vtt"
        assert transcript.segments[0].speaker == "Rep"
        assert transcript.segments[0].start_s == 0.0
        assert transcript.segments[1].end_s == 5.0

    def test_srt_with_inline_speakers(self):
        transcript = parse_transcript(self.SRT)
        assert transcript.source_format == "srt"
        assert transcript.segments[0].speaker == "Rep"
        # Cue numbers must not leak into the text.
        assert "1" not in transcript.segments[0].text


class TestNormalisation:
    def test_transcription_artifacts_are_stripped(self):
        transcript = parse_transcript(
            "Rep: So um [inaudible] the pricing is uh competitive.\n"
            "Prospect: Right, [crosstalk] understood."
        )
        text = transcript.text.lower()
        assert "inaudible" not in text
        assert "[" not in text
        assert "pricing" in text

    def test_bytes_input_is_accepted(self):
        transcript = parse_transcript(b"Rep: Hello.\nProspect: Hi there.")
        assert len(transcript.segments) == 2

    def test_duration_is_none_when_untimed(self):
        """Untimed transcripts must not fabricate a duration."""
        transcript = parse_transcript("Rep: Hello.\nProspect: Hi there.")
        assert transcript.duration_s is None
        assert transcript.estimated_duration_s() > 0


def turns(content: str) -> list[tuple[str, str]]:
    return [(s.speaker, s.text) for s in parse_transcript(content).segments]


class TestSpeechIsNeverDropped:
    """Every spoken word in the file is in the transcript, under some speaker."""

    @pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.txt")), ids=lambda p: p.name)
    @pytest.mark.parametrize("width", [30, 60, 80])
    def test_wrapped_files_read_like_unwrapped_ones(self, path, width):
        content = path.read_text(encoding="utf-8")
        wrapped = "\n".join(
            textwrap.fill(line, width) for line in content.splitlines()
        )
        assert turns(wrapped) == turns(content)

    def test_continuation_lines_belong_to_the_turn_above(self):
        assert turns(
            "Rep: Hi, thanks for joining.\n"
            "Prospect: We have a real problem\n"
            "and honestly we have budget approved\n\n"
            "for this quarter.\n"
            "Rep: Great.\n"
        ) == [
            ("Rep", "Hi, thanks for joining."),
            ("Prospect", "We have a real problem and honestly we have budget "
                         "approved for this quarter."),
            ("Rep", "Great."),
        ]

    def test_continuation_with_a_colon_is_not_a_speaker(self):
        assert turns(
            "Rep: When suits you?\n"
            "Prospect: Let's say\n"
            "at 10:30 on Monday, see\n"
            "https://example.com and\n"
            "the thing is: bring\n"
            "pricing: that matters\n"
            "Rep: Will do.\n"
        )[1] == (
            "Prospect",
            "Let's say at 10:30 on Monday, see https://example.com and "
            "the thing is: bring pricing: that matters",
        )

    def test_cue_text_with_a_colon_is_not_a_speaker(self):
        cue = "00:0{}.000 --> 00:0{}.500\n{}\n\n"
        said = ["<b>Rep:</b> When?", "at 10:30, and", "the thing is: price", "Rep: Ok."]
        content = "WEBVTT\n\n" + "".join(
            cue.format(i, i, text) for i, text in enumerate(said)
        )
        assert turns(content) == [
            ("Rep", "When?"), ("unknown", "at 10:30, and"),
            ("unknown", "the thing is: price"), ("Rep", "Ok."),
        ]

    def test_text_above_the_first_label_is_kept(self):
        assert turns("so we begin\nRep: Hello.\nProspect: Hi.\n") == [
            ("Rep", "so we begin Hello."), ("Prospect", "Hi."),
        ]

    @pytest.mark.parametrize(
        "header", ["{name}  {time}", "{name} ({time}):", "{name} [{time}]"]
    )
    def test_name_and_timestamp_on_their_own_line(self, header):
        content = "\n\n".join(
            header.format(name=name, time=time) + "\n" + text
            for name, time, text in [
                ("Dana Lee", "0:12", "Hi, two things: pricing\nand timing."),
                ("Sam Roy", "0:19", "We have budget approved."),
                ("Dana Lee", "1:02:03", "Great."),
            ]
        )
        transcript = parse_transcript(content)
        assert [(s.speaker, s.text, s.start_s) for s in transcript.segments] == [
            ("Dana Lee", "Hi, two things: pricing and timing.", 12.0),
            ("Sam Roy", "We have budget approved.", 19.0),
            ("Dana Lee", "Great.", 3723.0),
        ]

    def test_label_on_its_own_line(self):
        assert turns("Rep:\nHello.\nProspect:\nHi.\nRep:\nBye.\nProspect:\nBye.") == [
            ("Rep", "Hello."), ("Prospect", "Hi."), ("Rep", "Bye."), ("Prospect", "Bye."),
        ]

    @pytest.mark.parametrize(
        "name", ["Élodie", "Прия", "प्रिया", "O\u2019Brien", "Dana Lee (Rep)", "R&D"]
    )
    def test_speaker_names_in_any_script(self, name):
        assert turns(f"Rep: Who is on?\n{name}: We are.\nDana: Same.\n")[1] == (
            name, "We are.",
        )

    def test_numeric_cue_is_speech(self):
        content = (
            "1\n00:00:01,000 --> 00:00:03,000\nRep: How many seats?\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\n500\n\n"
            "3\n00:00:05,000 --> 00:00:06,000\nRep: Thanks.\n"
        )
        expected = ["How many seats?", "500", "Thanks."]
        assert [text for _, text in turns(content)] == expected
        # Without blank lines between cues, and with too many of them.
        assert [text for _, text in turns(content.replace("\n\n", "\n"))] == expected
        assert [text for _, text in turns(content.replace("\n", "\n\n"))] == expected

    def test_blank_line_inside_a_cue(self):
        assert turns(
            "WEBVTT\nKind: captions\n\nNOTE not speech\nat all\n\n"
            "intro\n00:01.000 --> 00:02.000\nWe have\n\nbudget approved.\n\n"
            "STYLE\n::cue {}\n\n00:03.000 --> 00:04.000 align:start\nGreat.\n"
        ) == [("unknown", "We have budget approved."), ("unknown", "Great.")]

    def test_whisper_console_output(self):
        transcript = parse_transcript(
            "[00:00:00.000 --> 00:00:02.500]   Is there budget?\n"
            "[00:00:02.500 --> 00:00:04.000]   Yes, approved.\n"
        )
        assert [s.text for s in transcript.segments] == [
            "Is there budget?", "Yes, approved.",
        ]
        assert transcript.duration_s == 4.0


class TestEncodings:
    """The same call must read the same however the file was saved."""

    TEXT = "Rep: Is there budget?\nClient: We don\u2019t have it, désolée."
    JSON = json.dumps({"segments": [
        {"speaker": "Rep", "text": "Is there budget?"},
        {"speaker": "Client", "text": "We don\u2019t have it, désolée."},
    ]}, ensure_ascii=False)

    @pytest.mark.parametrize("source", [TEXT, JSON], ids=["text", "json"])
    @pytest.mark.parametrize(
        "encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"]
    )
    def test_reads_the_same_in_every_encoding(self, source, encoding):
        transcript = parse_transcript(source.encode(encoding))
        assert transcript.segments[1].text == "We don\u2019t have it, désolée."
        assert len(transcript.segments) == 2

    def test_big_endian_utf16(self):
        content = b"\xfe\xff" + self.JSON.encode("utf-16-be")
        assert parse_transcript(content).segments[0].speaker == "Rep"

    def test_byte_order_mark_in_text_input(self):
        transcript = parse_transcript("\ufeff" + self.JSON)
        assert transcript.source_format == "segments_json"

    def test_damaged_utf8_is_still_read_as_utf8(self):
        content = "Rep: Café?\nClient: Oui ".encode() + b"\xff"
        assert parse_transcript(content).segments[0].text == "Café?"


def segments_json(**fields: object) -> dict:
    """Two turns, the first carrying ``fields``."""
    return {"segments": [
        {"speaker": "Rep", "text": "Is there budget?", **fields},
        {"speaker": "Client", "text": "Yes.", "start": 5, "end": 6},
    ]}


class TestUnexpectedInput:
    """Odd input parses or is refused by name; it is never an internal error."""

    @pytest.mark.parametrize(
        ("role", "expected"),
        [("agent", "rep"), ("Assistant", "rep"), ("customer", "prospect"),
         ("user", "prospect"), ("rep", "rep"), ("moderator", "unknown"),
         (None, "unknown"), (7, "unknown")],
    )
    def test_roles_from_other_tools(self, role, expected):
        transcript = parse_transcript(json.dumps(segments_json(role=role)))
        assert transcript.segments[0].role == expected

    def test_turns_with_a_role_and_no_name(self, engine):
        transcript, _ = engine.analyse_text(json.dumps({"messages": [
            {"role": "user", "content": "How much is it?"},
            {"role": "assistant", "content": "It depends."},
        ]}), "t")
        assert [s.role for s in transcript.segments] == ["prospect", "rep"]

    @pytest.mark.parametrize(
        ("start", "end", "expected"),
        [(1, 2, (1.0, 2.0)), ("1.5", "2", (1.5, 2.0)), (0, None, (0.0, None)),
         (float("nan"), 2, (None, 2.0)), (1, float("inf"), (1.0, None)),
         (1, "Infinity", (1.0, None)), (-1, 2, (None, 2.0)),
         (3, 2, (None, None)), (1, int("9" * 400), (1.0, None)), ("soon", 2, (None, 2.0))],
    )
    def test_impossible_timings_are_treated_as_missing(self, start, end, expected):
        transcript = parse_transcript(json.dumps(segments_json(start=start, end=end)))
        assert (transcript.segments[0].start_s, transcript.segments[0].end_s) == expected

    @pytest.mark.parametrize("stamp", ["1:2:..", "::::", "9" * 400, ",", "0:12"])
    def test_malformed_bracket_timestamps_do_not_lose_the_turn(self, stamp):
        transcript = parse_transcript(f"[{stamp}] Rep: Hello.\nClient: Hi.\nRep: Ok.")
        assert transcript.segments[0].text == "Hello."
        assert transcript.segments[0].start_s == (12.0 if stamp == "0:12" else None)

    def test_null_language(self):
        content = json.dumps({**segments_json(), "language": None})
        assert parse_transcript(content).language == "en"

    def test_strings_in_a_segment_list_are_speech(self):
        content = json.dumps({"segments": ["Hello.", {"text": "Hi."}]})
        assert [s.text for s in parse_transcript(content).segments] == ["Hello.", "Hi."]

    @pytest.mark.parametrize(
        "content",
        [
            "[" * 100_000,
            '{"a":' * 50_000 + "1" + "}" * 50_000,
            '{"segments": [{"text": "hi", "end": ' + "9" * 5000 + "}]}",
            '{"segments": [{"text": ' + "[" * 900 + "]" * 900 + "}]}",
            '{"results": {"items": [1], "speaker_labels": {"segments": [1]}}}',
            '{"results": {"speaker_labels": null, "transcripts": null}}',
            '{"results": {"transcripts": [{"transcript": 5}]}}',
            '{"\\ud800": 1}',
        ],
        ids=["open", "deep", "long-number", "deep-text", "aws-items", "aws-null",
             "aws-type", "surrogate-key"],
    )
    def test_malformed_json_is_refused(self, content):
        with pytest.raises(UnsupportedFormatError) as exc:
            parse_transcript(content)
        json.dumps(exc.value.to_dict(), ensure_ascii=False).encode()

    def test_nul_and_lone_surrogates_do_not_reach_the_result(self, engine):
        content = json.dumps(segments_json(
            speaker="R\0ep", text="Is there\0 budget \ud83d?"
        ) | {"source_format": "x\0" * 40, "language": "e\0n"})
        transcript, analysis = engine.analyse_text(content, "t")
        stored = transcript.model_dump_json() + analysis.model_dump_json()
        assert "\\u0000" not in stored
        stored.encode()
        assert transcript.segments[0].speaker == "Rep"
        assert len(transcript.source_format) <= 32

    def test_nul_in_text(self):
        assert turns("Rep: Hel\0lo.\nClient: Hi.") == [("Rep", "Hello."), ("Client", "Hi.")]

    def test_binary_files_are_refused(self):
        with pytest.raises(UnsupportedFormatError, match="binary"):
            parse_transcript(random.Random(0).randbytes(5000))


class TestEverySpeakerIsTheirOwn:
    """Words credited to somebody else can turn one person's refusal into
    another's to take back."""

    @pytest.mark.parametrize("label", [
        "Karel Novák, CFO",
        'Robert "Bob" Tables',
        "Robert “Bob” Tables",
        "+420 777 123 456",
        "Maria Fernanda de la Cruz Rodriguez Hernandez, VP Sales Operations",
    ])
    def test_a_label_that_appears_once(self, label):
        assert turns(
            "Tom: Hi all, this is Tom calling from Northwind.\n"
            "Zoë: Hi. We have budget and we need this.\n"
            f"{label}: I'm not interested.\n"
            "Tom: Understood. Zoë?\n"
            "Zoë: Tuesday works.\n"
        )[2] == (label, "I'm not interested.")

    @pytest.mark.parametrize("speech", [
        "We need three things, honestly: price, support and speed.",
        'He called it "the plan": nobody liked it.',
        "And, to be fair, one more thing: the deadline.",
    ])
    def test_speech_with_a_comma_or_quotes_before_a_colon(self, speech):
        parsed = turns(
            f"Rep: Go on.\nProspect: Well.\n{speech}\nRep: I see.\nProspect: Yes.\n"
        )
        assert parsed[1] == ("Prospect", f"Well. {speech}")

    def test_two_voices_in_one_cue(self):
        assert turns(
            "WEBVTT\n\n00:01.000 --> 00:04.000\n"
            "<v Rep>Would you like a demo?</v>\n"
            "<v Ana>We're not interested.</v>\n\n"
            "00:05.000 --> 00:06.000\n<v Bob>Tuesday works.</v>\n"
        ) == [
            ("Rep", "Would you like a demo?"),
            ("Ana", "We're not interested."),
            ("Bob", "Tuesday works."),
        ]

    def test_text_before_the_first_voice_is_kept(self):
        assert turns(
            "WEBVTT\n\n00:01.000 --> 00:04.000\nHello. <v Ana>Hi there.</v>\n"
        ) == [("unknown", "Hello."), ("Ana", "Hi there.")]

    def test_two_named_lines_in_one_srt_cue(self):
        assert turns(
            "1\n00:00:01,000 --> 00:00:04,000\n"
            "Rep: Would you like a demo?\nAna: We're not interested.\n\n"
            "2\n00:00:05,000 --> 00:00:06,000\nRep: Why is that?\n\n"
            "3\n00:00:07,000 --> 00:00:08,000\nAna: No need\nfor it.\n"
        ) == [
            ("Rep", "Would you like a demo?"),
            ("Ana", "We're not interested."),
            ("Rep", "Why is that?"),
            ("Ana", "No need for it."),
        ]


class TestNothingIsLeftOut:
    def test_speech_that_ends_in_a_time(self):
        assert turns(
            "Ravi Shah  0:12\nLet's meet Tuesday 10:30\n\n"
            "Dana Lee  0:15\nThat suits me.\n\n"
            "Ravi Shah  0:18\nGreat.\n\nDana Lee  0:20\nBye.\n"
        ) == [
            ("Ravi Shah", "Let's meet Tuesday 10:30"),
            ("Dana Lee", "That suits me."),
            ("Ravi Shah", "Great."),
            ("Dana Lee", "Bye."),
        ]

    @pytest.mark.parametrize("key", ["content", "transcript", "message", "utterance"])
    def test_json_text_under_another_name(self, key):
        payload = {"segments": [
            {"speaker": "Rep", "text": "Hello there."},
            {"speaker": "Ana", key: "We're not interested."},
        ]}
        assert turns(json.dumps(payload))[1] == ("Ana", "We're not interested.")

    def test_a_json_item_it_cannot_read_is_an_error(self):
        payload = {"segments": [{"text": "Hello there."}, ["Ana", "Not interested."]]}
        with pytest.raises(UnsupportedFormatError, match="segment 2"):
            parse_transcript(json.dumps(payload))

    def test_an_empty_json_segment_is_fine(self):
        payload = {"segments": [{"text": "Hello there."}, {"text": ""}, {"start": 3}]}
        assert len(turns(json.dumps(payload))) == 1


class TestDeclaredTitles:
    def test_a_role_field_may_hold_a_job_title(self):
        transcript = parse_transcript(json.dumps({"segments": [
            {"speaker": "Dana", "role": "Sales Rep", "text": "Hello there."},
            {"speaker": "Ravi", "role": "Customer Admin", "text": "Hi."},
        ]}))
        assert [s.role for s in transcript.segments] == [
            SpeakerRole.REP, SpeakerRole.PROSPECT,
        ]


class TestSpeechIsNotANewSpeaker:
    @pytest.mark.parametrize("line", [
        "Honestly, Dana: it's the price.",
        "Gong, Outreach and HubSpot: they never call us back.",
        "Reach me on +420 777 123 456: any time.",
    ])
    def test_in_the_middle_of_a_wrapped_sentence(self, line):
        parsed = turns(f"Rep: Go on.\nProspect: So the thing is\n{line}\nRep: I see.\nProspect: Yes.\n")
        assert parsed[1] == ("Prospect", f"So the thing is {line}")

    def test_a_title_in_lower_case(self):
        parsed = turns("Rep: Hi.\nAna: Hello.\nAnn Lee, head of ops: Not for us.\nRep: OK.\nAna: Bye.\n")
        assert parsed[2] == ("Ann Lee, head of ops", "Not for us.")

    def test_one_label_on_a_line_of_its_own(self):
        assert turns("Rep:\nHi.\n\nAna:\nHello.\n\nBob:\nNot for us.\n\nRep:\nOK.\n\nAna:\nBye.\n")[2] == (
            "Bob", "Not for us."
        )
