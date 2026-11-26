"""Tests for document loading and the fact ledger."""

from pathlib import Path

import pytest
from fpdf import FPDF

from forgeai.config import PROJECT_ROOT
from forgeai.ledger import (
    Document,
    Section,
    build_ledger,
    build_ledger_from_folder,
    load_file,
    load_folder,
    split_into_statements,
)
from forgeai.ledger.__main__ import main

SAMPLE_FOLDER = PROJECT_ROOT / "data" / "samples" / "hr_mini"


# ---------- sentence splitting ----------
def test_split_joins_lines_broken_mid_sentence():
    text = "Employees get 12 days\nof paid sick leave per year."
    assert split_into_statements(text) == ["Employees get 12 days of paid sick leave per year."]


def test_split_keeps_bullets_separate():
    text = "- Employees get 12 sick days.\n- Certificates are needed after 2 days."
    assert split_into_statements(text) == [
        "Employees get 12 sick days.",
        "Certificates are needed after 2 days.",
    ]


def test_split_does_not_break_on_abbreviations():
    text = "Taxi fares up to Rs. 1500 per day are allowed. Receipts are required for every claim."
    statements = split_into_statements(text)
    assert len(statements) == 2
    assert "Rs. 1500" in statements[0]


def test_split_drops_titles_and_noise():
    assert split_into_statements("TRAVEL POLICY\n\nPage 3") == []


# ---------- loaders ----------
def test_load_markdown_tracks_headings(tmp_path: Path):
    path = tmp_path / "policy.md"
    path.write_text("# Sick leave\n\nEmployees get 12 sick days per year.\n", encoding="utf-8")
    document = load_file(path)
    assert document.doc_type == "md"
    assert document.sections[0].location == "section: Sick leave"
    assert document.sections[0].heading == "Sick leave"


def test_load_csv_turns_rows_into_sections(tmp_path: Path):
    path = tmp_path / "parts.csv"
    path.write_text("part_no,name,price\nP-1,Fuel pump,5000\n", encoding="utf-8")
    document = load_file(path)
    assert document.sections[0].location == "row 1"
    assert document.sections[0].text == "part_no: P-1; name: Fuel pump; price: 5000"


def test_load_pdf_reads_each_page(tmp_path: Path):
    path = tmp_path / "policy.pdf"
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pdf.add_page()
    pdf.multi_cell(0, 10, "Employees get 12 days of sick leave per year.")
    pdf.add_page()
    pdf.multi_cell(0, 10, "Medical certificates are needed after two days.")
    pdf.output(str(path))

    document = load_file(path)
    assert [section.location for section in document.sections] == ["page 1", "page 2"]
    assert "sick leave" in document.sections[0].text


def test_load_folder_skips_unsupported_and_empty_files(tmp_path: Path):
    (tmp_path / "good.md").write_text("Employees get 12 sick days per year.", encoding="utf-8")
    (tmp_path / "report.docx").write_bytes(b"not really a docx")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")

    result = load_folder(tmp_path)
    assert [document.name for document in result.documents] == ["good.md"]
    assert len(result.skipped) == 2
    assert any("unsupported" in reason for reason in result.skipped)
    assert any("no extractable text" in reason for reason in result.skipped)


def test_load_folder_missing_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_folder(tmp_path / "does_not_exist")


# ---------- ledger ----------
def test_build_ledger_assigns_ids_and_removes_duplicates():
    documents = [
        Document("a.md", "md", [Section("intro", "Sick leave is 12 days per year.")]),
        Document("b.md", "md", [Section("intro", "Sick leave is 12 days per year.")]),
        Document("c.csv", "csv", [Section("row 1", "part: pump; price: 50")]),
    ]
    ledger = build_ledger(documents)
    assert [fact.fact_id for fact in ledger.facts] == ["F-001", "F-002"]
    assert ledger.facts[0].source_doc == "a.md"
    assert ledger.facts[1].location == "row 1"


def test_ledger_is_deterministic():
    first, _ = build_ledger_from_folder(SAMPLE_FOLDER)
    second, _ = build_ledger_from_folder(SAMPLE_FOLDER)
    assert first == second


def test_sample_folder_produces_expected_ledger():
    ledger, load_result = build_ledger_from_folder(SAMPLE_FOLDER)
    assert len(load_result.documents) == 3
    assert load_result.skipped == []
    assert len(ledger.facts) == 15
    taxi = next(fact for fact in ledger.facts if "taxi" in fact.text)
    assert "Rs. 1500" in taxi.text
    assert taxi.source_doc == "travel_policy.txt"


def test_cli_prints_summary_and_saves(tmp_path: Path, capsys):
    out = tmp_path / "ledger.json"
    exit_code = main([str(SAMPLE_FOLDER), "--out", str(out)])
    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "Facts: 15" in printed
    assert out.exists()
