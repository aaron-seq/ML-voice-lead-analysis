"""CLI commands and the scoring-evaluation harness.

The CLI is a first-class entry point, not a convenience script: it runs the
same engine the API does, and `import` is the documented way to load a backlog
of transcripts. It gets tested like one.
"""

from __future__ import annotations

import io
import json
import sys

import pytest

from app.analysis.engine import AnalysisEngine
from app.analysis.evaluation import EvaluationReport, evaluate, roc_auc
from app.cli.main import _force_utf8_output, main, render_analysis
from app.core.errors import ValidationError
from tests.conftest import QUALIFIED_CALL, REJECTION_CALL


@pytest.fixture
def transcript_file(tmp_path):
    path = tmp_path / "acme-call.txt"
    path.write_text(QUALIFIED_CALL, encoding="utf-8")
    return path


class TestAnalyseCommand:
    def test_prints_a_readable_report(self, transcript_file, capsys):
        assert main(["analyse", str(transcript_file), "--no-colour"]) == 0
        out = capsys.readouterr().out
        assert "SCORE BREAKDOWN" in out
        assert "NEXT ACTIONS" in out
        assert "hot" in out.lower()

    def test_report_survives_a_legacy_windows_stream(self, engine, monkeypatch):
        """The report draws bars with box-drawing characters.

        On Windows a *redirected* stdout encodes with the legacy codepage
        (cp1252), which cannot represent them, so the quick-start command in
        README.md died with UnicodeEncodeError before printing anything the
        moment it was piped or sent to a file. CI never caught it because it
        only runs on Linux, where the locale is UTF-8.
        """
        _, analysis = engine.analyse_text(QUALIFIED_CALL, call_id="legacy-stream")
        report = render_analysis(analysis, colour=False)
        assert "█" in report, "report no longer exercises non-ASCII output"

        legacy = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        monkeypatch.setattr(sys, "stdout", legacy)
        monkeypatch.setattr(sys, "stderr", legacy)

        _force_utf8_output()
        legacy.write(report)  # must not raise
        legacy.flush()

    def test_json_output_is_machine_readable(self, transcript_file, capsys):
        assert main(["analyse", str(transcript_file), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["lead_score"]["band"] == "hot"
        assert payload["lead_score"]["components"]

    def test_writes_json_to_a_file(self, transcript_file, tmp_path, capsys):
        out_path = tmp_path / "result.json"
        assert main([
            "analyse", str(transcript_file), "--no-colour", "--out", str(out_path)
        ]) == 0
        assert json.loads(out_path.read_text())["call_id"] == "acme-call"

    def test_a_folder_that_does_not_exist_is_an_error(
        self, transcript_file, tmp_path, capsys
    ):
        out_path = tmp_path / "missing" / "result.json"
        assert main(["analyse", str(transcript_file), "--out", str(out_path)]) == 1
        assert "cannot write" in capsys.readouterr().err

    def test_missing_file_exits_non_zero(self, tmp_path, capsys):
        assert main(["analyse", str(tmp_path / "nope.txt")]) == 2
        assert "no such file" in capsys.readouterr().err

    def test_unparseable_transcript_exits_non_zero(self, tmp_path, capsys):
        bad = tmp_path / "bad.txt"
        bad.write_text("[inaudible] [crosstalk]", encoding="utf-8")
        assert main(["analyse", str(bad), "--no-colour"]) == 1
        assert "error:" in capsys.readouterr().err

    def test_analyze_spelling_is_accepted(self, transcript_file, capsys):
        assert main(["analyze", str(transcript_file), "--no-colour"]) == 0

    def test_render_includes_warnings(self, engine):
        _, analysis = engine.analyse_text(QUALIFIED_CALL, call_id="t")
        rendered = render_analysis(analysis, colour=False)
        assert "WARNINGS" in rendered
        assert "%" in rendered  # confidence is shown


class TestEngineSettings:
    """ADR 0001: the CLI and the API give one transcript one score."""

    @pytest.fixture(autouse=True)
    def _trained_model(self, monkeypatch, tmp_path):
        class AlwaysPositive:
            def predict_proba(self, texts):
                return [[0.0, 1.0] for _ in texts]

        monkeypatch.setattr("app.ml.train.load_model", lambda _=None: AlwaysPositive())
        monkeypatch.setenv("ENABLE_TRAINED_SENTIMENT", "true")
        monkeypatch.chdir(tmp_path)  # away from a developer's own .env

    def test_analyse_matches_the_api(self, transcript_file, settings, capsys):
        assert main(["analyse", str(transcript_file), "--json"]) == 0
        from_cli = json.loads(capsys.readouterr().out)
        api_engine = AnalysisEngine.from_settings(
            settings.model_copy(update={"enable_trained_sentiment": True})
        )
        _, from_api = api_engine.analyse_text(QUALIFIED_CALL, call_id="acme-call")
        assert from_cli["metadata"]["analyzers"]["sentiment"].startswith("trained")
        assert from_cli["lead_score"] == from_api.lead_score.model_dump(mode="json")

    def test_evaluate_uses_the_configured_analyzer(self, tmp_path, monkeypatch):
        seen = []
        monkeypatch.setattr(
            "app.analysis.evaluation.evaluate",
            lambda path, engine=None: seen.append(engine) or EvaluationReport(),
        )
        (tmp_path / "labelled.csv").touch()
        assert main(["evaluate", str(tmp_path / "labelled.csv")]) == 0
        assert seen[0]._sentiment.name.startswith("trained")

    def test_analyse_ignores_settings_only_the_server_needs(
        self, transcript_file, monkeypatch, capsys
    ):
        monkeypatch.setenv("ENVIRONMENT", "production")  # and no API_KEYS
        monkeypatch.setenv("STORAGE_BACKEND", "s3")
        assert main(["analyse", str(transcript_file), "--no-colour"]) == 0


class TestImportCommand:
    def test_imports_a_directory(self, tmp_path, monkeypatch, capsys):
        source = tmp_path / "transcripts"
        source.mkdir()
        (source / "good.txt").write_text(QUALIFIED_CALL, encoding="utf-8")
        (source / "lost.txt").write_text(REJECTION_CALL, encoding="utf-8")

        monkeypatch.setenv(
            "DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'cli.db'}"
        )
        monkeypatch.setenv("STORAGE_LOCAL_PATH", str(tmp_path / "blobs"))
        from app.core.config import get_settings

        get_settings.cache_clear()

        assert main(["import", str(source)]) == 0
        out = capsys.readouterr().out
        assert "Imported 2 call(s), 0 failed." in out
        assert "hot" in out
        get_settings.cache_clear()

    def test_one_failed_file_exits_non_zero(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "good.txt").write_text(QUALIFIED_CALL, encoding="utf-8")
        (tmp_path / "bad.txt").write_text("[inaudible]", encoding="utf-8")
        monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'cli.db'}")
        monkeypatch.setenv("STORAGE_LOCAL_PATH", str(tmp_path / "blobs"))
        from app.core.config import get_settings

        get_settings.cache_clear()
        assert main(["import", str(tmp_path)]) == 1
        assert "Imported 1 call(s), 1 failed." in capsys.readouterr().out
        get_settings.cache_clear()

    def test_missing_directory_exits_non_zero(self, tmp_path, capsys):
        assert main(["import", str(tmp_path / "nope")]) == 2

    def test_empty_directory_is_not_an_error(self, tmp_path, capsys):
        empty = tmp_path / "empty"
        empty.mkdir()
        assert main(["import", str(empty)]) == 0
        assert "No transcripts found" in capsys.readouterr().out


class TestKeygenCommand:
    def test_prints_a_usable_key(self, capsys):
        assert main(["keygen", "--role", "admin"]) == 0
        out = capsys.readouterr().out
        assert "cs_" in out
        assert "AUTH_ENABLED=true" in out

    def test_generated_key_is_accepted_by_the_registry(self, capsys):
        main(["keygen"])
        key = next(
            line.strip()
            for line in capsys.readouterr().out.splitlines()
            if line.strip().startswith("cs_")
        )
        from app.core.security import ApiKeyRegistry, Role

        assert ApiKeyRegistry([f"{key}:viewer"]).resolve(key).role is Role.VIEWER


class TestRocAuc:
    def test_perfect_separation_scores_one(self):
        assert roc_auc([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1]) == 1.0

    def test_inverted_separation_scores_zero(self):
        assert roc_auc([1.0, 2.0, 3.0, 4.0], [1, 1, 0, 0]) == 0.0

    def test_ties_score_one_half(self):
        assert roc_auc([1.0, 1.0, 1.0, 1.0], [0, 1, 0, 1]) == 0.5

    def test_single_class_is_undefined(self):
        """AUC has no meaning without both classes present."""
        assert roc_auc([1.0, 2.0], [1, 1]) is None
        assert roc_auc([1.0, 2.0], [0, 0]) is None


class TestEvaluationHarness:
    @pytest.fixture
    def labelled_csv(self, tmp_path):
        (tmp_path / "won.txt").write_text(QUALIFIED_CALL, encoding="utf-8")
        (tmp_path / "lost.txt").write_text(REJECTION_CALL, encoding="utf-8")
        csv_path = tmp_path / "labelled.csv"
        csv_path.write_text(
            "transcript_path,converted\nwon.txt,1\nlost.txt,0\n", encoding="utf-8"
        )
        return csv_path

    def test_evaluates_a_labelled_set(self, labelled_csv):
        report = evaluate(labelled_csv)
        assert report.n == 2
        assert report.by_band["hot"].converted == 1
        assert report.by_band["disqualified"].converted == 0

    def test_reports_separation_between_won_and_lost(self, labelled_csv):
        report = evaluate(labelled_csv)
        assert report.separation is not None
        assert report.separation > 0

    def test_renders_a_readable_report(self, labelled_csv):
        rendered = evaluate(labelled_csv).render()
        assert "Lead-score evaluation" in rendered
        assert "ROC AUC" in rendered
        assert "monotonically decreasing" in rendered

    def test_bad_rows_are_reported_not_fatal(self, tmp_path):
        csv_path = tmp_path / "labelled.csv"
        csv_path.write_text(
            "transcript_path,converted\nmissing.txt,1\n,0\n", encoding="utf-8"
        )
        report = evaluate(csv_path)
        assert report.n == 0
        assert len(report.errors) == 2

    @pytest.mark.parametrize(
        ("won", "lost"),
        [("TRUE", "FALSE"), ("true", "false"), ("Yes", "No"), ("y", "n"),
         ("1.0", "0.0"), (" 1 ", " 0 ")],
    )
    def test_common_booleans(self, labelled_csv, won, lost):
        labelled_csv.write_text(
            f"transcript_path,converted\nwon.txt,{won}\nlost.txt,{lost}\n",
            encoding="utf-8",
        )
        report = evaluate(labelled_csv)
        assert report.by_band["hot"].converted == 1
        assert report.by_band["disqualified"].converted == 0

    def test_csv_with_a_byte_order_mark(self, labelled_csv):
        labelled_csv.write_bytes(b"\xef\xbb\xbf" + labelled_csv.read_bytes())
        assert evaluate(labelled_csv).n == 2

    @pytest.mark.parametrize("value", ["won", "2", "", "TRUE;"])
    def test_an_unrecognised_outcome_stops_the_run(self, labelled_csv, value):
        """It used to count as lost, which skews every number in the report."""
        with labelled_csv.open("a", encoding="utf-8") as handle:
            handle.write(f"won.txt,{value}\n")
        with pytest.raises(ValidationError) as exc:
            evaluate(labelled_csv)
        assert "row 4 (won.txt)" in exc.value.message
        assert repr(value) in exc.value.message

    @pytest.mark.parametrize(
        ("header", "missing"),
        [("transcript_path,outcome", "converted"),
         ("path,converted", "transcript_path"),
         ("transcript_path;converted", "transcript_path or converted"),
         ("", "transcript_path or converted")],
    )
    def test_a_missing_column_stops_the_run(self, labelled_csv, header, missing):
        labelled_csv.write_text(f"{header}\nwon.txt,1\n", encoding="utf-8")
        with pytest.raises(ValidationError, match=f"no column named {missing}"):
            evaluate(labelled_csv)

    def test_a_csv_that_is_not_utf8_stops_the_run(self, labelled_csv):
        labelled_csv.write_bytes("transcript_path,converted\ncafé,1\n".encode("cp1252"))
        with pytest.raises(ValidationError, match="UTF-8"):
            evaluate(labelled_csv)

    def test_transcripts_are_decoded_like_uploads(self, labelled_csv):
        won = labelled_csv.parent / "won.txt"
        won.write_text(QUALIFIED_CALL, encoding="utf-16")
        assert evaluate(labelled_csv).by_band["hot"].converted == 1

    def test_empty_report_renders_without_crashing(self):
        assert "Calls evaluated: 0" in EvaluationReport().render()

    def test_cli_evaluate_command(self, labelled_csv, capsys):
        assert main(["evaluate", str(labelled_csv)]) == 0
        assert "Lead-score evaluation" in capsys.readouterr().out

    @pytest.mark.parametrize(("rows", "message"), [
        ("call.txt,maybe\n", "expected 1/0"),
        ("nowhere.txt,1\n", "row 2 (nowhere.txt)"),
    ])
    def test_cli_evaluate_reports_a_bad_file_and_exits_non_zero(
        self, tmp_path, capsys, rows, message
    ):
        path = tmp_path / "labels.csv"
        path.write_text("transcript_path,converted\n" + rows, encoding="utf-8")
        assert main(["evaluate", str(path)]) == 1
        captured = capsys.readouterr()
        assert message in captured.out + captured.err

    def test_cli_evaluate_missing_file(self, tmp_path):
        assert main(["evaluate", str(tmp_path / "nope.csv")]) == 2
