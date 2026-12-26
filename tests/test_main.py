from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from mimir_rag import main as cli
from mimir_rag.errors import ProviderError


@pytest.mark.parametrize("prefix", [[], ["--db", "library.sqlite3"], ["--db=library.sqlite3"]])
def test_alias_only_changes_command_position(monkeypatch, prefix):
    captured: list[argparse.Namespace] = []

    async def capture(args: argparse.Namespace) -> int:
        captured.append(args)
        return 0

    monkeypatch.setattr(cli, "_run", capture)
    assert cli.main([*prefix, "/ask", "Explain", "/ingest", "/ask", "$(echo secret)"]) == 0
    assert captured[0].command == "ask"
    assert captured[0].question == ["Explain", "/ingest", "/ask", "$(echo secret)"]


def test_provider_failure_has_controlled_exit(monkeypatch, capsys):
    async def fail(args: argparse.Namespace) -> int:
        raise ProviderError("Provider unavailable after bounded retries.")

    monkeypatch.setattr(cli, "_run", fail)
    assert cli.main(["ask", "question"]) == 2
    assert "bounded retries" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["doctor", "list", "graph", "delete"])
def test_local_commands_need_no_provider_key(tmp_path: Path, monkeypatch, capsys, command):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    private = tmp_path / "library"
    args = ["--db", str(private / "library.sqlite3"), command]
    assert cli.main([*args[:2], "init"]) == 0
    capsys.readouterr()
    if command == "delete":
        args.append("missing-document")
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    if command == "doctor":
        assert payload["embedding_provider"] == "local"
        assert payload["anthropic_key_present"] is False
    elif command == "list":
        assert payload == []
    elif command == "delete":
        assert payload["deleted"] is False
    else:
        assert payload["nodes"] == []


def test_abstention_exit_and_json(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("MIMIR_SYNTHESIS_PROVIDER", "agent")
    assert cli.main(["--db", str(tmp_path / "private" / "db"), "init"]) == 0
    capsys.readouterr()
    assert cli.main(["--db", str(tmp_path / "private" / "db"), "ask", "unknown", "--json"]) == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["abstained"] is True
    assert payload["status"] == "abstained"
    assert payload["source_ids"] == []


@pytest.mark.parametrize("selection", [None, "", " ", "relative.db", "../library"])
def test_no_implicit_selection(tmp_path, monkeypatch, selection):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("MIMIR_DB_PATH", raising=False)
    if selection is not None:
        monkeypatch.setenv("MIMIR_DB_PATH", selection)
    assert cli.main(["init"]) == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("action", [["list"], ["retrieve", "text"], ["ingest", "text.md"]])
def test_wrong_override_never_creates_or_falls_back(tmp_path, monkeypatch, action):
    monkeypatch.setenv("MIMIR_DB_PATH", str(tmp_path / "valid" / "library"))
    assert cli.main(["init"]) == 0
    for override in ("", str(tmp_path / "missing" / "db")):
        assert cli.main(["--db", override, *action]) == 2
    assert not (tmp_path / "missing").exists()
