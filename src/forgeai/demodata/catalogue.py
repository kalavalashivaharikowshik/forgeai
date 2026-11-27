"""Deterministic spare-parts catalogue (code-generated, so prices and stock are exact)."""

import csv
import random
from pathlib import Path

CATALOGUE_COLUMNS = (
    "part_no",
    "name",
    "category",
    "compatible_engine",
    "unit_price_usd",
    "stock_qty",
    "lead_time_days",
    "supplier",
)
ENGINES = ("MAN B&W 6S50MC", "Wartsila 6L32", "Yanmar 6EY18")
SUPPLIERS = ("MarineTech Supplies", "BlueWave Marine")
PARTS = (  # (name, category, base price in USD)
    ("Fuel injection pump", "Engine", 4200),
    ("Fuel injector nozzle", "Engine", 380),
    ("Cylinder liner", "Engine", 9800),
    ("Piston ring set", "Engine", 1250),
    ("Exhaust valve spindle", "Engine", 3100),
    ("Turbocharger cartridge", "Engine", 15400),
    ("Cylinder head gasket kit", "Engine", 640),
    ("Lube oil filter element", "Filters", 95),
    ("Fuel oil filter element", "Filters", 85),
    ("Centrifugal pump impeller", "Pumps", 1450),
    ("Pump mechanical seal", "Pumps", 520),
    ("Butterfly valve DN150", "Valves", 870),
    ("Globe valve DN50", "Valves", 310),
    ("Air compressor valve plate", "Compressors", 450),
    ("Emergency stop push button", "Electrical", 60),
)


def generate_catalogue(seed: int = 42) -> list[dict[str, str]]:
    """Same seed -> exactly the same catalogue, every time."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    number = 1001
    for name, category, base_price in PARTS:
        engines = sorted(rng.sample(ENGINES, k=rng.randint(2, 3)))
        for engine in engines:
            rows.append(
                {
                    "part_no": f"SP-{number}",
                    "name": name,
                    "category": category,
                    "compatible_engine": engine,
                    "unit_price_usd": f"{base_price * rng.uniform(0.85, 1.25):.2f}",
                    "stock_qty": str(rng.choice([0, 0, 2, 4, 6, 10, 15, 25, 40])),
                    "lead_time_days": str(rng.choice([3, 5, 7, 10, 14, 21, 30, 45])),
                    "supplier": rng.choice(SUPPLIERS),
                }
            )
            number += 1
    return rows


def write_catalogue(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CATALOGUE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
