"""Report rendering.

The report is the artifact people quote, so it carries the things that make a
number checkable: n, the interval, the paper, the seed, the code revision, and
an explicit statement of what the run does *not* establish.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

FIXTURE_BANNER = (
    "> **FIXTURE RUN — NOT A MODEL RESULT.**\n"
    "> The model adapter here replays recorded outputs. These numbers prove the harness,\n"
    "> the graders and the statistics execute end to end. They say nothing about any\n"
    "> model's capability. Run with `--model <name> --endpoint <url>` for a real measurement.\n"
)


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return ("%." + str(digits) + "f") % x
    return str(x)


def _paper_short(citation: str) -> str:
    """'Chen, Tworek, et al. (2021). Evaluating ...' -> 'Chen et al. (2021)'."""
    if not citation:
        return "—"
    year = re.search(r"\((\d{4})\)", citation)
    first = citation.split(",")[0].strip()
    suffix = " et al." if "," in citation.split("(")[0] else ""
    return "%s%s (%s)" % (first, suffix, year.group(1) if year else "n.d.")


def _table(headers: List[str], rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return out


def _detail(result: Any) -> List[str]:
    extra = result.extra or {}
    lines: List[str] = []
    conds = extra.get("conditions")
    if conds:
        rows = [[name, _fmt(c.get("mean")), _fmt(c.get("ci_low")), _fmt(c.get("ci_high")), str(c.get("n", ""))] for name, c in conds.items()]
        lines += _table(["condition", "score", "95% CI low", "95% CI high", "n"], rows) + [""]
    curve = extra.get("curve")
    if isinstance(curve, list) and curve:
        if "position" in curve[0]:
            rows = [[str(c["position"]), _fmt(c.get("accuracy")), str(c.get("n", ""))] for c in curve]
            lines += _table(["gold position", "accuracy", "n"], rows) + [""]
        elif "round" in curve[0]:
            rows = [[str(c["round"]), _fmt(c.get("mean")), _fmt(c.get("ci_low")), _fmt(c.get("ci_high"))] for c in curve]
            lines += _table(["refine round", "accuracy", "95% CI low", "95% CI high"], rows) + [""]
    buckets = extra.get("bucket_accuracy")
    if buckets:
        rows = [[k, _fmt(v)] for k, v in buckets.items()]
        lines += _table(["context third", "accuracy"], rows)
        lines.append("")
        lines.append("U-shape gap (edges − middle): **%s**" % _fmt(extra.get("u_shape_gap")))
        lines.append("")
    if "trajectory_validity" in extra:
        rows = [
            ["trajectory valid", _fmt(extra["trajectory_validity"].get("mean"))],
            ["answer correct", _fmt(extra.get("answer_accuracy", {}).get("mean"))],
            ["joined (valid and correct)", _fmt(extra.get("joined_accuracy", {}).get("mean"))],
        ]
        lines += _table(["component", "rate"], rows) + [""]
    if "per_problem" in extra:
        rows = [["`%s`" % p["example_id"], str(p["n"]), str(p["c"])] for p in extra["per_problem"]]
        lines += _table(["problem", "n samples", "c correct"], rows) + [""]
    mc = extra.get("mcnemar")
    if mc:
        lines.append(
            "Paired exact McNemar: b=%s, c=%s, p=%s"
            % (mc.get("standard_wrong_cot_right", mc.get("greedy_wrong_sc_right")), mc.get("standard_right_cot_wrong", mc.get("greedy_right_sc_wrong")), _fmt(mc.get("p_value")))
        )
        lines.append("")
    if extra.get("citation"):
        lines.append("Paper: %s" % extra["citation"])
        lines.append("")
    if extra.get("note"):
        lines.append("Limits: %s" % extra["note"])
        lines.append("")
    return lines


def render_markdown(run) -> str:
    m = run.manifest
    lines: List[str] = []
    lines.append("# Equaliser report")
    lines.append("")
    lines.append(
        "**Model:** `%s` · **Tasks:** %d · **Config hash:** `%s` · **Commit:** `%s`"
        % (m.get("model"), len(run.results), str(m.get("config_hash"))[:16], str(m.get("git_sha"))[:12])
    )
    lines.append("")
    if run.fixture:
        lines.append(FIXTURE_BANNER)
        lines.append("")
    rows = []
    for r in run.results:
        iv = r.extra.get("interval") or {}
        rows.append(
            [
                "`%s`" % r.task,
                str(r.n),
                _fmt(r.score),
                "%s–%s" % (_fmt(iv.get("ci_low")), _fmt(iv.get("ci_high"))),
                _paper_short(r.extra.get("citation", "")),
            ]
        )
    lines += _table(["task", "n", "score", "95% CI", "paper"], rows)
    lines.append("")
    lines.append("Intervals are seeded percentile bootstrap (10,000 resamples) over per-item scores.")
    lines.append("")
    lines.append("## Task detail")
    lines.append("")
    for r in run.results:
        lines.append("### `%s`" % r.task)
        lines.append("")
        lines.append("Metric: %s" % r.metric)
        lines.append("")
        lines += _detail(r)
    lines.append("## Manifest")
    lines.append("")
    keys = ["equaliser_version", "python", "platform", "seed", "limit", "started_at", "duration_seconds", "command"]
    rows = [[k, "`%s`" % m.get(k)] for k in keys if m.get(k) not in (None, "")]
    lines += _table(["field", "value"], rows)
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```sh")
    lines.append(m.get("command") or "equaliser run --model fixture")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def write_report(run, out_dir: str, stamp: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, stamp)
    json_path = base + ".json"
    md_path = base + ".md"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(run.as_dict(), fh, indent=2, sort_keys=True)
        fh.write("\n")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(run))
    return {"json": json_path, "markdown": md_path}
