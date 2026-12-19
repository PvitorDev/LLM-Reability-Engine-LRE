import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path

import httpx

from lre.config.settings import LRESettings
from scripts.benchmark import Sample, benchmark, recovery, summary
from scripts.validation import NAMES, REMOTE, configure, validate


def line(text: str) -> None:
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
        if "FAILED" in text or "MISS" in text:
            color = "31"
        elif "SKIPPED" in text or "blocked" in text:
            color = "33"
        elif "PASSED" in text or " OK" in text or "verified" in text:
            color = "32"
        elif "===" in text or " / " in text:
            color = "36"
        else:
            color = "0"
        text = f"\033[{color}m{text}\033[0m"
    print(text, flush=True)


def title(text: str) -> None:
    line("\n" + "=" * 78)
    line("  " + text)
    line("=" * 78)


def show(row: Sample) -> None:
    line(
        f"  {row.mode:<10} {row.messages:>4} {row.inputs:>5} {row.outputs:>4}"
        f" {row.ttft_ms:>7.0f} {row.ms:>8.0f} {row.tokens_sec:>7.2f}"
        f" {row.peak_kib:>7.1f}  {'OK' if row.recalled else 'MISS'}"
    )


async def run(args: argparse.Namespace) -> int:
    settings = LRESettings()
    results: list[dict[str, object]] = []
    report: dict[str, object] = {"providers": results}
    title("LRE   /   REAL PROVIDER VALIDATION")
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        for name in NAMES:
            if args.provider and name != args.provider:
                continue
            target = configure(name, settings, live=True, external=args.external)
            if not target.skip:
                line(f"  > {name}  /  {target.model}")
            result = await validate(target, client)
            results.append(asdict(result))
            usage = (
                f"  {result.seconds:.2f}s  {result.input_tokens} in / {result.output_tokens} out"
                if result.status == "PASSED"
                else ""
            )
            line(f"  {name:<13} {result.status:<9} {result.detail}{usage}")
        passed = sum(r["status"] == "PASSED" for r in results)
        failed = sum(r["status"] == "FAILED" for r in results)
        line(
            f"\n  Validated {passed}/{len(results)}    Failed {failed}"
            f"    Skipped {len(results) - passed - failed}"
        )
        if args.demo:
            if not any(r["name"] == "ollama" and r["status"] == "PASSED" for r in results):
                line("  Demo requires a successful local Ollama validation.")
                failed += 1
            else:
                target = configure("ollama", settings, live=True, external=False)
                try:
                    title("01   /   RESILIENCE    +    simulated outage, real Ollama")
                    await recovery(target, client, line)
                    line("  Circuit OPEN verified  |  next request bypassed the failed provider")
                    report["recovery"] = "passed"
                    title(f"02   /   DIRECT vs LRE    +    {args.rounds} round(s) after warmup")
                    line("  Mode        Msg    In  Out    TTFT    Total   tok/s  Py KiB  Recall")
                    rows = await benchmark(target, client, args.rounds, args.messages, show)
                    report["samples"] = [{**asdict(r), "tokens_sec": r.tokens_sec} for r in rows]
                    stats = summary(rows)
                    report["summary"] = stats
                    title("03   /   MEDIANS    +    local measurements")
                    line(f"  LRE minus direct     {stats['lre_minus_direct_ms']:+.2f} ms")
                    line(f"  Compact input saved  {stats['input_saved_pct']:.2f}%")
                    line(f"  Compaction           {stats['compact_ms']:.3f} ms")
                    line(f"  Code recall          {stats['recall_passed']}/{len(rows)}")
                    line("  TTFT and total in ms | Python allocation peak | end-to-end tok/s")
                    if not all(r.recalled for r in rows):
                        failed += 1
                except Exception as exc:
                    report["demo_error"] = type(exc).__name__
                    line(f"  Demo FAILED  {type(exc).__name__}")
                    failed += 1
    if args.report:
        with args.report.open("x", encoding="utf8") as handle:
            json.dump(report, handle, indent=2)
        line(f"  Report  {args.report}")
    return 1 if failed else 0 if passed else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=NAMES)
    parser.add_argument("--external", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--messages", type=int, choices=range(6, 65, 2), default=12)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.provider in REMOTE and not args.external:
        parser.error("Remote providers require --external")
    if args.demo and args.provider not in (None, "ollama"):
        parser.error("Demo requires Ollama")
    if args.report and (
        args.report.suffix != ".json" or args.report.exists() or not args.report.parent.is_dir()
    ):
        parser.error("Choose a new .json file in an existing directory")
    try:
        return asyncio.run(run(args))
    except (ValueError, OSError) as exc:
        line(f"  Configuration or file error: {type(exc).__name__}")
        return 2


if __name__ == "__main__":
    logging.getLogger("lre").setLevel(logging.ERROR)
    sys.exit(main())
