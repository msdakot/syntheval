"""Reports: JSON for machines, Markdown for pull requests, one self-contained HTML page for people."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .metrics.base import PILLARS, _jsonable

if TYPE_CHECKING:
    from .benchmark import BenchmarkResult

PILLAR_TITLES = {"fidelity": "Data fidelity", "utility": "Data utility", "privacy": "Data privacy",
                 "rare": "Rare-case lens"}
COLORS = {"fidelity": "#2f5fa8", "utility": "#a8741a", "privacy": "#2f7a52", "rare": "#8a3d5c"}


def _columns(result: "BenchmarkResult") -> list[tuple[str, str]]:
    """(pillar, metric) pairs that have a value in at least one run, grouped by pillar."""
    seen: dict[tuple[str, str], None] = {}
    for run in result.runs:
        for r in run.results:
            seen.setdefault((r.pillar, r.name), None)
    order = {p: i for i, p in enumerate(PILLARS)}
    return sorted(seen, key=lambda k: (order.get(k[0], 9), list(seen).index(k)))


def to_dict(result: "BenchmarkResult") -> dict:
    return _jsonable({
        "info": result.info,
        "metadata": result.meta.to_dict(),
        "runs": [{
            "label": r.label, "generator": r.generator, "epsilon": r.epsilon,
            "achieved_epsilon": r.achieved_epsilon, "fit_seconds": r.fit_seconds,
            "n_synthetic": r.n_synthetic, "error": r.error, "is_reference": r.is_reference,
            "pillar_scores": r.pillar_scores(), "metrics": [m.to_dict() for m in r.results],
        } for r in result.runs],
    })


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def to_markdown(result: "BenchmarkResult") -> str:
    cols = _columns(result)
    lines = ["# syntheval report", "",
             f"Train rows: {result.info.get('train_rows')}, real-holdout rows: {result.info.get('holdout_rows')}"
             + (f", rare slice: {result.info['slice']} ({result.info.get('slice_rows_in_train')} train rows)"
                if result.info.get("slice") else ""), "",
             "Every score is 0 to 1, higher is better. `n/a` means the metric did not apply.", ""]
    lines += ["## Pillar scores", "", "| run | " + " | ".join(PILLAR_TITLES[p] for p in PILLARS) + " |",
              "|---|" + "---|" * len(PILLARS)]
    for run in result.runs:
        ps = run.pillar_scores()
        lines.append(f"| {run.label} | " + " | ".join(_fmt(ps[p]) for p in PILLARS) + " |")
    for p in PILLARS:
        pc = [c for c in cols if c[0] == p]
        if not pc:
            continue
        lines += ["", f"## {PILLAR_TITLES[p]}", "", "| run | " + " | ".join(n for _, n in pc) + " |",
                  "|---|" + "---|" * len(pc)]
        for run in result.runs:
            vals = {r.name: r.value for r in run.results}
            lines.append(f"| {run.label} | " + " | ".join(_fmt(vals.get(n)) for _, n in pc) + " |")
    notes = []
    for run in result.runs:
        if run.error:
            notes.append(f"- **{run.label}** failed: `{run.error}`")
        for r in run.results:
            if r.note and r.value is None and r.name != "differential_privacy":
                notes.append(f"- {run.label}, `{r.name}`: {r.note}")
    dp = [(run.label, run.epsilon, run.achieved_epsilon) for run in result.runs if run.epsilon is not None]
    if dp:
        lines += ["", "## Differential privacy", "", "| run | target epsilon | achieved epsilon |", "|---|---|---|"]
        lines += [f"| {l} | {e:g} | {_fmt(a)} |" for l, e, a in dp]
    det = [(run.label, r.details.get("giveaway_columns")) for run in result.runs for r in run.results
           if r.name == "detection" and r.details.get("giveaway_columns")]
    if det:
        lines += ["", "## Columns that give the synthetic rows away", ""]
        lines += [f"- {l}: " + ", ".join(f"`{c}` ({v:.3f})" for c, v in g) for l, g in det]
    if notes:
        lines += ["", "## Notes", ""] + notes
    return "\n".join(lines) + "\n"


def _cell(v) -> str:
    if v is None:
        return '<td class="na">n/a</td>'
    a = 0.08 + 0.55 * float(np.clip(v, 0, 1))
    return f'<td style="background:rgba(47,95,168,{a:.2f})">{v:.3f}</td>'


def to_html(result: "BenchmarkResult") -> str:
    cols = _columns(result)
    head1 = "".join(f'<th colspan="{sum(1 for c in cols if c[0]==p)}" style="color:{COLORS[p]};border-bottom:3px solid {COLORS[p]}">'
                    f'{PILLAR_TITLES[p]}</th>' for p in PILLARS if any(c[0] == p for c in cols))
    head2 = "".join(f"<th>{html.escape(n)}</th>" for _, n in cols)
    body = []
    for run in result.runs:
        vals = {r.name: r.value for r in run.results}
        cls = "ref" if run.is_reference else ("err" if run.error else "")
        cells = "".join(_cell(vals.get(n)) for _, n in cols)
        eps = "" if run.epsilon is None else f" <small>achieved {_fmt(run.achieved_epsilon)}</small>"
        err = f'<div class="e">{html.escape(run.error)}</div>' if run.error else ""
        body.append(f'<tr class="{cls}"><th class="run">{html.escape(run.label)}{eps}{err}</th>{cells}</tr>')
    info = result.info
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>syntheval report</title>
<style>body{{font:15px/1.5 Inter,system-ui,sans-serif;margin:32px;color:#16202e;background:#f6f5f1}}
h1{{margin:0 0 4px}}table{{border-collapse:collapse;background:#fff}}th,td{{padding:7px 10px;border:1px solid #dcdad2;text-align:center}}
th.run{{text-align:left;position:sticky;left:0;background:#fff;min-width:220px}}td.na{{color:#999}}tr.ref th.run{{font-style:italic}}
tr.err{{opacity:.6}}.e{{font:12px monospace;color:#a23b32;font-weight:400}}small{{font-weight:400;color:#5c6675}}
.wrap{{overflow-x:auto}}th{{font-size:12px}}</style>
<h1>syntheval report</h1>
<p>Train rows {info.get('train_rows')}, holdout rows {info.get('holdout_rows')}{f", rare slice <b>{html.escape(str(info['slice']))}</b> ({info.get('slice_rows_in_train')} train rows)" if info.get('slice') else ''}.
Every score is 0 to 1, higher is better. The reference row scores the real holdout against the real training data: it is the ceiling.</p>
<div class="wrap"><table><tr><th rowspan="2"></th>{head1}</tr><tr>{head2}</tr>{''.join(body)}</table></div></html>"""


def save(result: "BenchmarkResult", directory: str | Path, samples: bool = False) -> Path:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(to_dict(result), indent=2))
    (out / "report.md").write_text(to_markdown(result))
    (out / "report.html").write_text(to_html(result))
    result.table().to_csv(out / "scores.csv")
    if samples:
        for run in result.runs:
            if run.synthetic is not None:
                safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in run.label)
                run.synthetic.to_csv(out / f"synthetic_{safe}.csv", index=False)
    return out
