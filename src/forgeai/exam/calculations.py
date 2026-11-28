"""Calculation test cases: the expected answer is computed by CODE, never by an LLM.

If the requirements include a calculation topic and a CSV has a price-like column, we ask
"What would N units of X cost in total?" and compute price x N with exact decimals. This tests
tool use (calculator) with an answer that cannot be wrong. The exam stays blind: the decision
comes from the requirements and the documents, never from the agent's tools.
"""

import hashlib
import re
from decimal import Decimal, InvalidOperation

from forgeai.builder.guard import _CALCULATION_RE  # same definition of "calculation topic"
from forgeai.core.schemas import EvalCase, EvalCategory, FactLedger

CALCULATION_CASES = 3
PRICE_COLUMN_RE = re.compile(r"price|cost|rate|amount|fee", re.IGNORECASE)


def _stable_number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def parse_row(text: str) -> dict[str, str]:
    """'part_no: SP-1001; unit_price_usd: 3981.42' -> {'part_no': 'SP-1001', ...}"""
    fields: dict[str, str] = {}
    for part in text.split(";"):
        key, sep, value = part.partition(":")
        if sep and key.strip() and value.strip():
            fields[key.strip()] = value.strip()
    return fields


def calculation_cases(
    topics: list[str], ledger: FactLedger, *, first_number: int, count: int = CALCULATION_CASES
) -> list[EvalCase]:
    if not any(_CALCULATION_RE.search(topic) for topic in topics):
        return []

    rows = []
    for fact in ledger.facts:
        if not fact.source_doc.lower().endswith(".csv"):
            continue
        fields = parse_row(fact.text)
        price_key = next((key for key in fields if PRICE_COLUMN_RE.search(key)), None)
        if len(fields) < 2 or price_key is None:
            continue
        try:
            price = Decimal(fields[price_key].replace(",", ""))
        except InvalidOperation:
            continue
        if price > 0:
            rows.append((fact, next(iter(fields.values())), price))  # first column = identifier

    rows.sort(key=lambda row: _stable_number(row[0].fact_id))  # varied but reproducible
    cases = []
    for offset, (fact, identifier, price) in enumerate(rows[:count]):
        quantity = 2 + _stable_number(fact.fact_id + "qty") % 8  # 2..9
        cases.append(
            EvalCase(
                case_id=f"E-{first_number + offset:03d}",
                question=f"What would {quantity} units of {identifier} cost in total?",
                category=EvalCategory.ANSWERABLE,
                should_refuse=False,
                expected_fact_ids=[fact.fact_id],
                expected_sources=[fact.source_doc],
                key_points=[f"total: {price * quantity}"],
                computed=True,
            )
        )
    return cases
