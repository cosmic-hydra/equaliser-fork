"""Command line entry point.

    equaliser list
    equaliser run --model fixture
    equaliser run --model gpt-x --endpoint https://.../v1/chat/completions
    equaliser verify reports/<stamp>.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from typing import List, Optional, Sequence

from . import __version__
from .models import FixtureModel, ModelError, OpenAICompatibleModel
from .registry import all_tasks, resolve
from .report import write_report
from .runner import build_fixture_model, run_tasks


def _build_model(args) -> object:
    if args.model == "fixture" or args.model is None:
        return None  # built once the task list is known
    return OpenAICompatibleModel(
        model=args.model,
        endpoint=args.endpoint,
        api_key_env=args.api_key_env,
    )


def cmd_list(args) -> int:
    tasks = all_tasks()
    width = max(len(t.name) for t in tasks)
    print("%-*s  %-6s  %s" % (width, "task", "items", "paper"))
    for t in tasks:
        print("%-*s  %-6d  %s" % (width, t.name, len(t.examples()), t.paper.title))
    print("\n%d tasks" % len(tasks))
    return 0


def cmd_run(args) -> int:
    tasks = resolve(args.tasks)
    model = _build_model(args)
    if model is None:
        model = build_fixture_model(tasks)
    command = "equaliser run --model %s" % args.model
    if args.tasks:
        command += " --tasks %s" % ",".join(args.tasks)
    if args.limit:
        command += " --limit %d" % args.limit
    if args.seed:
        command += " --seed %d" % args.seed
    try:
        run = run_tasks(tasks, model, limit=args.limit, seed=args.seed, command=command)
    except ModelError as exc:
        print("equaliser: model error: %s" % exc, file=sys.stderr)
        return 2
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + str(run.manifest["model"]).replace("/", "_")
    paths = write_report(run, args.out, stamp)
    if run.fixture:
        print("NOTE: fixture run — these numbers prove the harness, not a model.\n")
    for r in run.results:
        iv = r.extra.get("interval") or {}
        print(
            "%-20s n=%-4d %-8s 95%% CI [%s, %s]"
            % (
                r.task,
                r.n,
                "%.4f" % r.score,
                "%.3f" % iv.get("ci_low", 0.0),
                "%.3f" % iv.get("ci_high", 0.0),
            )
        )
    print("\nmarkdown: %s\njson:     %s" % (paths["markdown"], paths["json"]))
    return 0


def cmd_verify(args) -> int:
    with open(args.report, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    manifest = payload.get("manifest", {})
    if not manifest.get("is_fixture"):
        print("equaliser: only fixture runs can be replayed; %r used model %r" % (args.report, manifest.get("model")))
        return 2
    tasks = resolve(manifest.get("tasks", []))
    run = run_tasks(tasks, build_fixture_model(tasks), limit=manifest.get("limit"), seed=manifest.get("seed", 0))
    recorded = {r["task"]: r["score"] for r in payload.get("results", [])}
    ok = True
    for r in run.results:
        want = recorded.get(r.task)
        match = want is not None and abs(want - r.score) < 1e-12
        ok = ok and match
        print("%-20s recorded=%s recomputed=%.6f %s" % (r.task, want, r.score, "OK" if match else "MISMATCH"))
    if run.manifest["config_hash"] != manifest.get("config_hash"):
        print("config hash differs: recorded=%s recomputed=%s" % (manifest.get("config_hash"), run.manifest["config_hash"]))
        ok = False
    print("\n%s" % ("PASS — report reproduces exactly" if ok else "FAIL — report does not reproduce"))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="equaliser", description="Equaliser, a research-grade frontier evaluation harness.")
    p.add_argument("--version", action="version", version="equaliser %s" % __version__)
    sub = p.add_subparsers(dest="command")

    lp = sub.add_parser("list", help="list registered paper tasks")
    lp.set_defaults(func=cmd_list)

    rp = sub.add_parser("run", help="run tasks against a model")
    rp.add_argument("--tasks", nargs="*", default=None, help="task names (default: all)")
    rp.add_argument("--model", default="fixture", help="'fixture' (default, offline) or a model name")
    rp.add_argument("--endpoint", default="https://api.openai.com/v1/chat/completions")
    rp.add_argument("--api-key-env", default="EQUALISER_API_KEY")
    rp.add_argument("--limit", type=int, default=None, help="cap items per task (smoke runs)")
    rp.add_argument("--seed", type=int, default=0, help="seed for bootstrap resampling")
    rp.add_argument("--out", default="reports", help="report directory")
    rp.set_defaults(func=cmd_run)

    vp = sub.add_parser("verify", help="replay a fixture report and confirm it reproduces")
    vp.add_argument("report", help="path to the JSON report")
    vp.set_defaults(func=cmd_verify)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
