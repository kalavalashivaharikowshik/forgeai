"""Build passport.json and REPORT.md for a finished run.

Usage:
    python -m forgeai.passport runs/hr_policy data/demos/hr_policy/docs
"""

import argparse
import sys
from pathlib import Path

from forgeai.passport import build_passport, render_report


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Write the agent passport and honest report.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    passport = build_passport(args.run_dir, args.folder)
    passport.save(args.run_dir / "passport.json")
    (args.run_dir / "REPORT.md").write_text(render_report(passport), encoding="utf-8")

    print(passport.headline)
    if passport.remaining_failures:
        print("\nRemaining failures:")
        for failure in passport.remaining_failures:
            persisted = " (persisted after a targeted fix)" if failure.persisted_after_fix else ""
            print(
                f"  {failure.case_id} [{failure.category}/{failure.split}] "
                f"{failure.diagnosis}{persisted}"
            )
            print(f"     Q: {failure.question}")
            print(f"     expected: {', '.join(failure.key_points) or '(must refuse)'}")
            print(f"     answer:   {failure.answer[:160]}")
    for warning in passport.warnings:
        print(f"\nWARNING: {warning}")
    print(f"\nSaved passport.json and REPORT.md to {args.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
