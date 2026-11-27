"""Tests for the demo-data builder (FakeLLM only) and PDF heading detection."""

import json
from pathlib import Path

from forgeai.core.llm import FakeLLM
from forgeai.core.tools import available_tool_names
from forgeai.demodata import (
    DEMO_SETS,
    DemoDocument,
    DocSection,
    generate_catalogue,
    missing_key_facts,
    render_pdf,
    synthesize_document,
    to_latin1,
    write_catalogue,
    write_demo_set,
)
from forgeai.demodata.specs import LEAVE_POLICY
from forgeai.demodata.writer import SUMMARY_HEADING, _normalize
from forgeai.ledger import build_ledger_from_folder, load_file

GENERIC_DOC = json.dumps(
    {
        "title": "Anything",
        "sections": [
            {
                "heading": "Overview",
                "paragraphs": ["This document describes company rules for staff."],
            },
            {"heading": "Details", "paragraphs": ["Further details are available from HR."]},
        ],
    }
)


# ---------- catalogue ----------
def test_catalogue_is_deterministic_and_well_formed():
    rows = generate_catalogue()
    assert rows == generate_catalogue()
    assert len(rows) >= 30
    assert len({row["part_no"] for row in rows}) == len(rows)
    assert any(row["stock_qty"] == "0" for row in rows)
    assert {row["supplier"] for row in rows} == {"MarineTech Supplies", "BlueWave Marine"}


def test_catalogue_csv_becomes_one_fact_per_row(tmp_path: Path):
    rows = generate_catalogue()
    path = tmp_path / "spares_catalogue.csv"
    write_catalogue(rows, path)
    assert len(load_file(path).sections) == len(rows)


# ---------- specs and text helpers ----------
def test_every_key_fact_satisfies_its_own_check():
    for demo in DEMO_SETS.values():
        assert len(demo.documents) >= 2
        for spec in demo.documents:
            for fact in spec.key_facts:
                assert _normalize(fact.check) in _normalize(fact.statement), fact.statement


def test_to_latin1_replaces_characters_pdf_fonts_cannot_draw():
    assert to_latin1("₹1500 – fee\u202fdue “now”") == 'Rs. 1500 - fee due "now"'


# ---------- synthesis ----------
def test_missing_key_facts_are_appended_and_recorded():
    document, record = synthesize_document(
        LEAVE_POLICY, "Test Co", llm=FakeLLM([GENERIC_DOC]), model="m"
    )
    assert len(record.appended_facts) == len(LEAVE_POLICY.key_facts)
    assert document.sections[-1].heading == SUMMARY_HEADING
    assert document.title == LEAVE_POLICY.title
    assert missing_key_facts(document, LEAVE_POLICY) == []


def test_facts_written_by_the_llm_are_not_appended():
    complete = {
        "title": "x",
        "sections": [
            {"heading": "Rules", "paragraphs": [f.statement for f in LEAVE_POLICY.key_facts]},
            {"heading": "Contact", "paragraphs": ["Ask HR if anything is unclear."]},
        ],
    }
    _, record = synthesize_document(
        LEAVE_POLICY, "Test Co", llm=FakeLLM([json.dumps(complete)]), model="m"
    )
    assert record.appended_facts == []


# ---------- PDF rendering + heading detection ----------
def test_rendered_pdf_headings_are_detected(tmp_path: Path):
    document = DemoDocument(
        title="Leave Policy",
        sections=[
            DocSection(
                heading="Annual leave",
                paragraphs=["Every permanent employee is entitled to 18 days of annual leave."],
            ),
            DocSection(
                heading="Sick leave",
                paragraphs=["Employees receive 12 days of paid sick leave per year."],
            ),
        ],
    )
    path = tmp_path / "leave.pdf"
    render_pdf(document, path)
    sections = load_file(path).sections
    assert [section.heading for section in sections] == ["Annual leave", "Sick leave"]
    assert sections[0].text.startswith("Every permanent employee")


# ---------- whole demo sets ----------
def test_hr_demo_set_end_to_end(tmp_path: Path):
    demo = DEMO_SETS["hr_policy"]
    records = write_demo_set(
        demo, tmp_path, llm=FakeLLM([GENERIC_DOC] * len(demo.documents)), model="m"
    )
    folder = tmp_path / "hr_policy"
    assert (folder / "brief.txt").read_text(encoding="utf-8").strip() == demo.brief
    assert (folder / "synthesis" / "report.json").exists()
    assert len(records) == 3

    ledger, load_result = build_ledger_from_folder(folder / "docs")
    assert len(load_result.documents) == 3
    total_key_facts = sum(len(spec.key_facts) for spec in demo.documents)
    assert len(ledger.facts) >= total_key_facts


def test_ship_demo_set_includes_catalogue_and_enables_csv_lookup(tmp_path: Path):
    demo = DEMO_SETS["ship_spares"]
    write_demo_set(demo, tmp_path, llm=FakeLLM([GENERIC_DOC] * len(demo.documents)), model="m")
    docs = tmp_path / "ship_spares" / "docs"
    assert (docs / "spares_catalogue.csv").exists()
    assert "csv_lookup" in [name.value for name in available_tool_names(docs)]
