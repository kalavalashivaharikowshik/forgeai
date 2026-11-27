"""Tests for the forge pipeline plumbing (no Groq calls)."""

import json
from pathlib import Path

import pytest

from forgeai.cli import build_parser, read_brief
from forgeai.config import PROJECT_ROOT, Settings
from forgeai.core.llm import FakeLLM, Message
from forgeai.core.retrieval import HashEmbedder
from forgeai.core.schemas import Requirements
from forgeai.factory import (
    FactoryError,
    RunManifest,
    StageRunner,
    console_checkpoint,
    prepare_run_dir,
    reground,
)
from forgeai.ledger import build_ledger_from_folder

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"
REQUIREMENTS = Requirements(
    agent_name="hr_policy_assistant",
    scope="Answers HR policy questions for shore staff.",
    audience="Shore staff",
    tone="Friendly",
    must_answer_topics=["sick leave"],
    must_refuse_topics=["legal advice"],
)


def make_stages(tmp_path: Path, llm: FakeLLM) -> tuple[StageRunner, RunManifest]:
    manifest = RunManifest(brief="b", docs_folder="d", run_dir=str(tmp_path), started_at="now")
    return StageRunner(manifest, tmp_path, llm, say=lambda message: None), manifest


def test_stage_runner_records_time_tokens_and_detail(tmp_path: Path):
    llm = FakeLLM(["one two three"])
    stages, manifest = make_stages(tmp_path, llm)
    value = stages.run("demo", lambda: (llm.chat([Message("user", "hi")], "m").text, "did it"))
    assert value == "one two three"
    record = manifest.stages[0]
    assert (record.name, record.tokens, record.detail) == ("demo", 13, "did it")
    assert (tmp_path / "run.json").exists()


def test_failed_stage_is_recorded_and_raised(tmp_path: Path):
    stages, _ = make_stages(tmp_path, FakeLLM([]))

    def broken():
        raise ValueError("bad input")

    with pytest.raises(FactoryError, match="demo"):
        stages.run("demo", broken)
    saved = RunManifest.load(tmp_path / "run.json")
    assert saved.status == "failed"
    assert "bad input" in saved.error


def test_run_folder_is_protected_unless_overwrite(tmp_path: Path):
    run_dir = tmp_path / "run"
    prepare_run_dir(run_dir, overwrite=False)  # new folder: fine
    (run_dir / "old.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FactoryError, match="--overwrite"):
        prepare_run_dir(run_dir, overwrite=False)
    prepare_run_dir(run_dir, overwrite=True)
    assert list(run_dir.iterdir()) == []


def test_checkpoint_enter_approves_unchanged():
    replies = iter([""])
    check = console_checkpoint(input_fn=lambda prompt: next(replies), print_fn=lambda text: None)
    assert check(REQUIREMENTS) == REQUIREMENTS


def test_checkpoint_edit_changes_topics_and_records_it():
    replies = iter(["e", "sick leave, payroll", ""])
    check = console_checkpoint(input_fn=lambda prompt: next(replies), print_fn=lambda text: None)
    edited = check(REQUIREMENTS)
    assert edited.must_answer_topics == ["sick leave", "payroll"]
    assert edited.must_refuse_topics == ["legal advice"]
    assert "Human checkpoint" in edited.assumptions[-1]


def test_human_added_topics_are_regrounded():
    ledger = build_ledger_from_folder(SAMPLE_FOLDER)[0]
    edited = REQUIREMENTS.model_copy(update={"must_answer_topics": ["sick leave", "payroll"]})
    reply = {
        "verdicts": [
            {"topic": "sick leave", "supported": True, "fact_ids": ["F-008"], "reason": "Covered."},
            {"topic": "payroll", "supported": False, "fact_ids": [], "reason": "not covered"},
        ]
    }
    updated, report = reground(
        edited, ledger, llm=FakeLLM([json.dumps(reply)]), embedder=HashEmbedder(),
        settings=Settings(_env_file=None),
    )  # fmt: skip
    assert updated.must_answer_topics == ["sick leave"]
    assert "payroll" in updated.must_refuse_topics
    assert [gap.topic for gap in updated.gaps] == ["payroll"]
    assert report.topics[0].supported


def test_cli_parses_a_review_day_command():
    args = build_parser().parse_args(
        ["run", "--docs", "docs", "--brief-file", "brief.txt", "--out", "runs/x", "--overwrite"]
    )
    assert args.command == "run"
    assert args.docs == Path("docs")
    assert args.overwrite and not args.interactive


def test_read_brief_from_file(tmp_path: Path):
    path = tmp_path / "brief.txt"
    path.write_text("  I need an HR assistant.\n", encoding="utf-8")
    args = build_parser().parse_args(
        ["run", "--docs", "d", "--brief-file", str(path), "--out", "o"]
    )
    assert read_brief(args) == "I need an HR assistant."


def test_cli_has_a_serve_command():
    args = build_parser().parse_args(["serve"])
    assert (args.command, args.host, args.port) == ("serve", "127.0.0.1", 8000)
