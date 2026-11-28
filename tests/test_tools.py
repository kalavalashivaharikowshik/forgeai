"""Unit tests for the tool registry. No internet needed."""

from datetime import datetime
from pathlib import Path

import httpx
import pytest

from forgeai.core.schemas import ToolName
from forgeai.core.tools import (
    TOOL_CATALOG,
    CalculatorTool,
    CsvLookupTool,
    CurrentDateTool,
    WeatherTool,
    available_tool_names,
    build_tools,
    describe_tools_for_prompt,
)
from forgeai.core.tools.csv_lookup import CsvLookupArgs


# ---------- calculator ----------
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "2 + 3 * 4 = 14"),
        ("1500 * 2.5", "1500 * 2.5 = 3750"),
        ("1,500 * 3", "1,500 * 3 = 4500"),
        ("10 / 4", "10 / 4 = 2.5"),
        ("-(3 - 5) ** 2", "-(3 - 5) ** 2 = -4"),
    ],
)
def test_calculator_evaluates_arithmetic(expression, expected):
    result = CalculatorTool().invoke({"expression": expression})
    assert result.ok
    assert result.output == expected


def test_calculator_reports_division_by_zero():
    result = CalculatorTool().invoke({"expression": "5 / 0"})
    assert not result.ok
    assert "Division by zero" in result.error


def test_calculator_refuses_code_injection():
    result = CalculatorTool().invoke({"expression": "__import__('os').system('dir')"})
    assert not result.ok
    assert "Only numbers" in result.error


def test_calculator_refuses_huge_exponents():
    result = CalculatorTool().invoke({"expression": "2 ** 10000"})
    assert not result.ok
    assert "Exponent too large" in result.error


def test_invalid_arguments_return_error_instead_of_crashing():
    result = CalculatorTool().invoke({"expr": "1 + 1"})
    assert not result.ok
    assert "Invalid arguments" in result.error
    assert result.as_text().startswith("ERROR:")


# ---------- current date ----------
def test_current_date_uses_injected_clock():
    tool = CurrentDateTool(clock=lambda: datetime(2026, 11, 26))
    assert tool.invoke({}).output == "Today is Thursday, 2026-11-26."


# ---------- csv lookup ----------
@pytest.fixture
def parts_folder(tmp_path: Path) -> Path:
    (tmp_path / "parts.csv").write_text(
        "part_no,name,price\nP-1,Fuel pump,5000\nP-2,Oil filter,800\nP-3,Fuel injector,3000\n",
        encoding="utf-8",
    )
    return tmp_path


def test_csv_lookup_finds_matching_rows(parts_folder):
    result = CsvLookupTool(parts_folder).invoke({"query": "pump"})
    assert result.ok
    assert result.output == "parts.csv row 1: part_no: P-1; name: Fuel pump; price: 5000"


def test_csv_lookup_respects_column_and_limit(parts_folder):
    tool = CsvLookupTool(parts_folder)
    result = tool.invoke({"query": "fuel", "column": "NAME", "limit": 1})
    assert result.ok
    assert result.output.startswith("parts.csv row 1:")
    assert "showing 1 of 2 matches" in result.output


def test_csv_lookup_unknown_column_lists_real_columns(parts_folder):
    result = CsvLookupTool(parts_folder).invoke({"query": "pump", "column": "cost"})
    assert not result.ok
    assert "part_no, name, price" in result.error


def test_csv_lookup_no_match_is_not_an_error(parts_folder):
    result = CsvLookupTool(parts_folder).invoke({"query": "anchor"})
    assert result.ok
    assert "No rows matched" in result.output


def test_csv_lookup_description_lists_files_and_columns(parts_folder):
    assert "parts.csv (columns: part_no, name, price)" in CsvLookupTool(parts_folder).description


# ---------- weather (fake HTTP server) ----------
def fake_weather_server(request: httpx.Request) -> httpx.Response:
    if request.url.host == "geocoding-api.open-meteo.com":
        if request.url.params["name"] == "Atlantis":
            return httpx.Response(200, json={})
        return httpx.Response(
            200,
            json={
                "results": [
                    {"name": "Chennai", "country": "India", "latitude": 13.08, "longitude": 80.27}
                ]
            },
        )
    return httpx.Response(
        200,
        json={
            "current": {"time": "2026-11-26T18:00", "temperature_2m": 27.5, "wind_speed_10m": 10}
        },
    )


def test_weather_returns_current_conditions():
    tool = WeatherTool(transport=httpx.MockTransport(fake_weather_server))
    result = tool.invoke({"city": "Chennai"})
    assert result.ok
    assert "Chennai, India: 27.5°C" in result.output


def test_weather_unknown_city_is_reported():
    tool = WeatherTool(transport=httpx.MockTransport(fake_weather_server))
    result = tool.invoke({"city": "Atlantis"})
    assert not result.ok
    assert "City not found" in result.error


def test_weather_network_failure_is_reported():
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no internet")

    result = WeatherTool(transport=httpx.MockTransport(offline)).invoke({"city": "Chennai"})
    assert not result.ok
    assert "unavailable" in result.error


# ---------- registry ----------
def test_catalog_describes_every_tool():
    assert set(TOOL_CATALOG) == set(ToolName)


def test_csv_lookup_only_available_when_folder_has_csv(tmp_path: Path, parts_folder: Path):
    assert ToolName.CSV_LOOKUP not in available_tool_names(tmp_path / "..")
    assert ToolName.CSV_LOOKUP in available_tool_names(parts_folder)


def test_build_tools_creates_the_right_objects(parts_folder):
    tools = build_tools([ToolName.CALCULATOR, ToolName.CSV_LOOKUP], docs_folder=parts_folder)
    assert isinstance(tools[ToolName.CALCULATOR], CalculatorTool)
    assert isinstance(tools[ToolName.CSV_LOOKUP], CsvLookupTool)


def test_build_csv_lookup_without_folder_raises():
    with pytest.raises(ValueError):
        build_tools([ToolName.CSV_LOOKUP])


def test_describe_tools_for_prompt_is_compact():
    text = describe_tools_for_prompt(
        build_tools([ToolName.CALCULATOR, ToolName.CURRENT_DATE]).values()
    )
    assert "- calculator(expression):" in text
    assert "- current_date():" in text


PARTS = "part_no,name,unit_price_usd\nSP-1001,Fuel pump,3981.42\nSP-1002,Valve,12\n"


def test_csv_lookup_understands_sql_style_queries(tmp_path):
    (tmp_path / "parts.csv").write_text(PARTS, encoding="utf-8")
    tool = CsvLookupTool(tmp_path)
    for query in ["part_no = 'SP-1001'", 'part_no == "SP-1001"', "part_no: SP-1001", "'SP-1001'"]:
        out = tool._run(CsvLookupArgs(query=query))
        assert "3981.42" in out and "SP-1002" not in out, query
    # The exact call from the real ship_spares trace, which used to return "No rows matched".
    real = CsvLookupArgs(query="part_no = 'SP-1001'", column="part_no", file="parts.csv", limit=1)
    assert "parts.csv row 1" in tool._run(real)


def test_csv_lookup_plain_text_and_unknown_columns_are_not_guessed(tmp_path):
    (tmp_path / "parts.csv").write_text(PARTS, encoding="utf-8")
    tool = CsvLookupTool(tmp_path)
    assert "SP-1001" in tool._run(CsvLookupArgs(query="fuel pump"))
    assert "No rows matched" in tool._run(CsvLookupArgs(query="fuel = pump"))  # no column "fuel"
