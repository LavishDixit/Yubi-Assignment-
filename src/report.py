"""Static, self-contained HTML report from the SQLite verdict store (no JS, no external assets).

    python -m src.report --db results/audit.db --out results/report.html

All transcript-derived text is HTML-escaped: transcripts are untrusted input.
"""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from src.pipeline.storage import AuditStore

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--card:#f5f5f7;--bd:#ddd;--crit:#c62828;--high:#e65100;--med:#9e7b00;--ok:#2e7d32}
@media(prefers-color-scheme:dark){:root{--bg:#121212;--fg:#eee;--mut:#aaa;--card:#1e1e22;--bd:#333;--crit:#ef5350;--high:#ff9800;--med:#ffd54f;--ok:#66bb6a}}
body{font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:960px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2rem}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid var(--bd);padding:.35rem .5rem;text-align:left}.mut{color:var(--mut)}
.bar{background:var(--card);border-radius:4px;overflow:hidden;height:14px}.bar>span{display:block;height:100%;background:var(--high)}
.card{background:var(--card);border-radius:8px;padding:.7rem 1rem;margin:.6rem 0}
.CRITICAL{color:var(--crit);font-weight:600}.HIGH{color:var(--high);font-weight:600}.MEDIUM{color:var(--med);font-weight:600}
code{font-family:ui-monospace,monospace;font-size:.9em}
"""


def build_report(store: AuditStore, title: str = "Voice agent audit report", max_calls: int = 40) -> str:
    s = store.summary()
    total = max(s["total_calls"], 1)
    status_rows = "".join(
        f"<tr><td>{escape(k)}</td><td>{v:,}</td><td style='width:55%'><div class='bar'><span style='width:{100 * v / total:.1f}%'></span></div></td></tr>"
        for k, v in s["by_status"].items())
    sev_rows = "".join(f"<tr><td class='{escape(k)}'>{escape(k)}</td><td>{v:,}</td></tr>" for k, v in s["by_max_severity"].items())
    pol_rows = "".join(f"<tr><td><code>{escape(k)}</code></td><td>{v:,}</td></tr>" for k, v in s["calls_per_policy"].items())
    det_rows = "".join(f"<tr><td>{escape(k)}</td><td>{v:,}</td></tr>" for k, v in s["violations_per_detector"].items())

    cards = []
    for cid in store.list_calls(limit=max_calls):
        d = store.get(cid)
        if d is None:
            continue
        sev = d["max_severity"] or "-"
        body = "".join(
            f"<div><span class='{escape(v['severity'])}'>{escape(v['severity'])}</span> <code>{escape(v['policy_id'])}</code> "
            f"<span class='mut'>[{escape(v['detector'])}]</span> {escape(v['evidence'])}</div>" for v in d["violations"])
        notes = f"<div class='mut'>notes: {escape(', '.join(d['notes']))}</div>" if d["notes"] else ""
        cards.append(f"<div class='card'><b>{escape(d['call_id'])}</b> &middot; {escape(d['status'])} &middot; "
                     f"<span class='{escape(sev)}'>{escape(sev)}</span>{body}{notes}</div>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{escape(title)}</title><style>{CSS}</style></head><body><h1>{escape(title)}</h1>"
            f"<p class='mut'>{s['total_calls']:,} calls audited</p>"
            f"<h2>Status</h2><table>{status_rows}</table><h2>Highest severity per call</h2><table>{sev_rows}</table>"
            f"<h2>Calls per policy</h2><table>{pol_rows}</table><h2>Violations per detector</h2><table>{det_rows}</table>"
            f"<h2>Most severe flagged calls (up to {max_calls})</h2>{''.join(cards) or '<p class=mut>none</p>'}</body></html>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="results/audit.db")
    ap.add_argument("--out", default="results/report.html")
    args = ap.parse_args(argv)
    store = AuditStore(args.db)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(store), encoding="utf-8")
    store.close()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
