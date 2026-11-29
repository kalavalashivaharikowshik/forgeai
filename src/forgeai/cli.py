"""The `forge` command.

forge run --docs <folder> --brief-file <brief.txt> --out runs/<name> [--overwrite]
forge run --docs <folder> --brief "..." --out runs/<name> --interactive --approve
forge chat runs/<name> <folder> [--ask "..."] [--trace]
forge report runs/<name> <folder>
"""

import argparse
import sys
import time
from pathlib import Path

from forgeai.builder import ConsoleRequester, StandInRequester
from forgeai.config import get_settings
from forgeai.core.llm import get_llm
from forgeai.core.retrieval import get_embedder
from forgeai.factory import FactoryError, console_checkpoint, prepare_run_dir, run_factory
from forgeai.passport import Passport
from forgeai.passport.__main__ import main as report_main
from forgeai.runner.__main__ import main as chat_main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forge", description="ForgeAI - the agent that builds agents."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Build, test, improve and report an agent.")
    brief = run.add_mutually_exclusive_group(required=True)
    brief.add_argument("--brief", help="The one-paragraph brief")
    brief.add_argument("--brief-file", type=Path, help="A text file containing the brief")
    run.add_argument("--docs", type=Path, required=True, help="Document folder")
    run.add_argument("--out", type=Path, required=True, help="Run folder for all artifacts")
    run.add_argument("--interactive", action="store_true", help="Answer the questions yourself")
    run.add_argument("--approve", action="store_true", help="Review/edit requirements first")
    run.add_argument("--overwrite", action="store_true", help="Replace a non-empty run folder")
    run.add_argument("--max-iterations", type=int, choices=[1, 2, 3])
    run.add_argument("--token-budget", type=int, help="Stop optimizing before exceeding this")
    run.add_argument(
        "--time-budget", type=float, help="Seconds: stop optimizing before exceeding this"
    )

    chat = commands.add_parser("chat", help="Chat with the final agent of a run.")
    chat.add_argument("run_dir", type=Path)
    chat.add_argument("docs", type=Path)
    chat.add_argument("--ask", default=None)
    chat.add_argument("--trace", action="store_true")

    report = commands.add_parser("report", help="Rebuild passport.json and REPORT.md.")
    report.add_argument("run_dir", type=Path)
    report.add_argument("docs", type=Path)

    serve = commands.add_parser("serve", help="Start the ForgeAI HTTP API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    return parser


def read_brief(args: argparse.Namespace) -> str:
    return args.brief if args.brief else args.brief_file.read_text(encoding="utf-8").strip()


def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.max_iterations:
        settings = settings.model_copy(update={"max_iterations": args.max_iterations})
    try:
        prepare_run_dir(args.out, args.overwrite)
    except FactoryError as exc:
        print(f"ERROR: {exc}")
        return 2

    print(f"ForgeAI run -> {args.out}")
    print(
        f"  provider={settings.llm_provider} factory={settings.factory_model} "
        f"agent={settings.agent_model} judge={settings.judge_model}\n"
    )
    llm = get_llm(settings)
    start = time.perf_counter()
    try:
        manifest = run_factory(
            read_brief(args),
            args.docs,
            args.out,
            settings=settings,
            llm=llm,
            embedder=get_embedder(settings),
            requester=ConsoleRequester() if args.interactive else StandInRequester(),
            checkpoint=console_checkpoint() if args.approve else None,
            token_budget=args.token_budget or settings.run_token_budget,
            time_budget_s=args.time_budget,
        )
    except FactoryError as exc:
        print(f"\nFAILED: {exc}\nDetails: {args.out / 'run.json'}")
        return 2

    print("\nStages:")
    for stage in manifest.stages:
        print(f"  {stage.name:<10} {stage.seconds:>6.1f}s {stage.tokens:>7} tokens  {stage.detail}")
    print(f"\n{manifest.headline}")
    passport_file = args.out / "passport.json"
    if passport_file.exists():
        for warning in Passport.load(passport_file).warnings:
            print(f"WARNING: {warning}")
    print(f"Total: {time.perf_counter() - start:.0f}s, {llm.usage.total_tokens} tokens")
    print(f"Artifacts: {args.out}  (start with REPORT.md)")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        import uvicorn  # imported here so other commands start fast

        uvicorn.run("forgeai.api.app:app", host=args.host, port=args.port)
        return 0

    if args.command == "chat":
        agent = args.run_dir / "agent_final.json"
        if not agent.exists():
            agent = args.run_dir / "agent_v0.json"
        extra = (["--ask", args.ask] if args.ask else []) + (["--trace"] if args.trace else [])
        return chat_main([str(agent), str(args.docs), *extra])
    if args.command == "report":
        return report_main([str(args.run_dir), str(args.docs)])
    return _run(args)
