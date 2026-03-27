"""Tests for sentrysearch.cli (Click CLI)."""

import os
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from sentrysearch.cli import _fmt_time, cli


@pytest.fixture
def runner():
    return CliRunner()


class TestFmtTime:
    def test_zero(self):
        assert _fmt_time(0) == "00:00"

    def test_minutes(self):
        assert _fmt_time(125) == "02:05"


class TestCliGroup:
    def test_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "Search dashcam footage" in result.output or "search" in result.output.lower()


class TestStatsCommand:
    def test_stats_empty(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore:
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 0, "unique_source_files": 0, "source_files": [],
            }
            MockStore.return_value = inst
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "empty" in result.output.lower() or "0" in result.output

    def test_stats_with_data(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore:
            inst = MagicMock()
            inst.get_stats.return_value = {
                "total_chunks": 10,
                "unique_source_files": 2,
                "source_files": ["/a/video1.mp4", "/b/video2.mp4"],
            }
            MockStore.return_value = inst
            result = runner.invoke(cli, ["stats"])
            assert result.exit_code == 0
            assert "10" in result.output


class TestSearchCommand:
    def test_search_empty_index(self, runner):
        with patch("sentrysearch.store.SentryStore") as MockStore:
            inst = MagicMock()
            inst.get_stats.return_value = {"total_chunks": 0}
            MockStore.return_value = inst
            result = runner.invoke(cli, ["search", "red car"])
            assert result.exit_code == 0
            assert "No indexed footage" in result.output


class TestIndexCommand:
    def test_index_no_mp4s(self, runner, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with patch("sentrysearch.store.SentryStore") as MockStore:
            MockStore.return_value = MagicMock()
            result = runner.invoke(cli, ["index", str(empty_dir)])
            assert result.exit_code == 0
            assert "No mp4 files" in result.output or "No mp4" in result.output


# ---------------------------------------------------------------------------
# Audio+visual fused search integration tests
# ---------------------------------------------------------------------------

class TestIndexWithAudio:
    """Test that indexing produces both visual and text embeddings."""

    @patch("sentrysearch.embedder.embed_text", return_value=[0.5] * 768)
    @patch("sentrysearch.embedder.embed_video_chunk", return_value=[0.5] * 768)
    @patch("sentrysearch.transcriber.transcribe_chunk", return_value="hello world test speech")
    def test_index_creates_text_chunks(self, mock_transcribe, mock_embed_video,
                                        mock_embed_text, sample_video, tmp_dir):
        from sentrysearch.store import SentryStore

        db_path = os.path.join(tmp_dir, "db")
        store = SentryStore(db_path=db_path)

        with patch("sentrysearch.store.SentryStore", return_value=store):
            runner = CliRunner()
            result = runner.invoke(cli, ["index", sample_video])
            assert result.exit_code == 0, f"CLI failed: {result.output}"

            stats = store.get_stats()
            assert stats["total_chunks"] >= 1
            assert stats["text_chunks"] >= 1

    @patch("sentrysearch.embedder.embed_video_chunk", return_value=[0.5] * 768)
    def test_index_no_audio_skips_transcription(self, mock_embed_video,
                                                  sample_video, tmp_dir):
        from sentrysearch.store import SentryStore

        db_path = os.path.join(tmp_dir, "db")
        store = SentryStore(db_path=db_path)

        with patch("sentrysearch.store.SentryStore", return_value=store):
            runner = CliRunner()
            result = runner.invoke(cli, ["index", "--no-audio", sample_video])
            assert result.exit_code == 0, f"CLI failed: {result.output}"

            stats = store.get_stats()
            assert stats["text_chunks"] == 0
