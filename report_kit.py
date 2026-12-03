"""Shared building blocks for the generated HTML reports: stylesheet, page shell, tables, stat tiles, charts.

Used by generate_reports.py (overview, evaluation, tokens, guardrails) and generate_design_docs.py (HLD, LLD).
Standard library only. No network, no LLM calls.
"""
import datetime
import html
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "reports"
esc = html.escape
# Measured by hand on 2026-12-02: the same 5 questions, LLM cache off, before and after the
# token optimisations. (These are not produced by the evaluation run.)
MEASURED = {
    "before": {"input": 2287, "output": 551, "reasoning": 314},
    "after": {"input": 1617, "output": 323, "reasoning": 87},
    "questions": 5,
    # final cached evaluation run, stopped by Groq's daily limit after 51 of 97 scenarios
    "cache_run": {"calls": 25, "hits": 24, "live": 1, "spent": 463, "saved": 8463},
}
MODEL = "openai/gpt-oss-20b (Groq)"
TODAY = datetime.date.today().isoformat()

# --------------------------------------------------------------------------
# Shared look: one stylesheet, colour tokens for light and dark, print-friendly
# --------------------------------------------------------------------------
CSS = """
:root {
  --bg: #f6f7f9; --surface: #ffffff; --fg: #191919; --muted: #5b6068; --line: #dfe2e6; --surface-2: #eef0f3;
  --s1: #257de0; --s2: #f47230; --link: #1757ac;
  --good: #006c10; --good-bg: #e3f4e6; --bad: #b3261e; --bad-bg: #fbe4e2; --warn: #8a5a00; --warn-bg: #fdf0d2;
  --font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #101214; --surface: #191919; --fg: #efefef; --muted: #9c9c9c; --line: #2e3236; --surface-2: #22262a;
    --s1: #338ced; --s2: #e76624; --link: #84b9f3;
    --good: #5fd477; --good-bg: #12301a; --bad: #ff8a80; --bad-bg: #3a1a18; --warn: #f5c35a; --warn-bg: #3a2c0c;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #101214; --surface: #191919; --fg: #efefef; --muted: #9c9c9c; --line: #2e3236; --surface-2: #22262a;
  --s1: #338ced; --s2: #e76624; --link: #84b9f3;
  --good: #5fd477; --good-bg: #12301a; --bad: #ff8a80; --bad-bg: #3a1a18; --warn: #f5c35a; --warn-bg: #3a2c0c;
  color-scheme: dark;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.55 var(--font); }
a { color: var(--link); }
.wrap { max-width: 1040px; margin: 0 auto; padding: 0 16px 56px; }
header.top { background: var(--surface); border-bottom: 1px solid var(--line); }
header.top .wrap { padding-bottom: 0; }
.brand { padding: 22px 0 6px; }
.brand small { color: var(--muted); font-size: 0.85rem; }
h1 { font-size: 1.9rem; line-height: 1.2; margin: 4px 0 6px; letter-spacing: -0.01em; text-wrap: balance; }
h2 { font-size: 1.25rem; margin: 40px 0 6px; text-wrap: balance; }
h3 { font-size: 1rem; margin: 22px 0 4px; }
p { margin: 8px 0; }
.lede { color: var(--muted); max-width: 70ch; }
nav { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 10px; }
nav a { text-decoration: none; color: var(--muted); padding: 10px 14px; border-bottom: 3px solid transparent; font-weight: 500; }
nav a:hover { color: var(--fg); }
nav a.on { color: var(--fg); border-bottom-color: var(--s1); }
code, .mono { font-family: var(--mono); font-size: 0.86em; }
code { background: var(--surface-2); padding: 1px 5px; border-radius: 4px; }

.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin: 18px 0 6px; }
.stat { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
.stat .v { font-size: 2.1rem; font-weight: 650; line-height: 1.1; letter-spacing: -0.02em; }
.stat .l { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin: 14px 0; }
.card > :first-child { margin-top: 0; } .card > :last-child { margin-bottom: 0; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }

table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
th { text-align: left; font-size: 0.76rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); font-weight: 600; padding: 8px 10px; border-bottom: 1px solid var(--line); background: var(--surface); position: sticky; top: 0; }
td { padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tablewrap { overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
.tablewrap.tall { max-height: 560px; overflow-y: auto; }
.pill { display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }
.pill.ok { background: var(--good-bg); color: var(--good); }
.pill.bad { background: var(--bad-bg); color: var(--bad); }
.pill.warn { background: var(--warn-bg); color: var(--warn); }
.pill.neutral { background: var(--surface-2); color: var(--muted); }
.muted { color: var(--muted); }
.small { font-size: 0.86rem; }

.chart { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px 10px; margin: 14px 0; }
.chart h3 { margin: 0 0 2px; }
.chart { overflow-x: auto; }
.chart svg { display: block; width: 100%; min-width: 560px; height: auto; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 6px 0 4px; color: var(--muted); font-size: 0.88rem; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
svg text { font-family: var(--font); }
.seg { display: flex; gap: 2px; height: 30px; margin: 8px 0; }
.seg div { border-radius: 4px; color: #fff; font-size: 0.82rem; font-weight: 600; padding: 0 8px; display: flex; align-items: center; white-space: nowrap; }
details { margin: 8px 0; } summary { cursor: pointer; color: var(--link); }
.flow { display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 14px 0; }
.flow .step { flex: 1 1 130px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.flow .step.g { border-color: var(--s2); }
.flow .step b { display: block; } .flow .step span { color: var(--muted); font-size: 0.86rem; }
.flow .arrow { align-self: center; color: var(--muted); }
.filters { display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0 8px; }
.filters input, .filters select { font: inherit; padding: 7px 10px; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); color: var(--fg); min-width: 200px; }
footer { color: var(--muted); font-size: 0.82rem; margin-top: 48px; border-top: 1px solid var(--line); padding-top: 14px; }
@media (max-width: 640px) { h1 { font-size: 1.5rem; } .stat .v { font-size: 1.7rem; } }
@media print {
  body { background: #fff; } nav, .filters, summary { display: none; } details > * { display: block; }
  .tablewrap.tall { max-height: none; overflow: visible; } .card, .stat, .chart { break-inside: avoid; }
  header.top { border: 0; } h2 { break-after: avoid; }
}
"""


CSS += """
.toc { columns: 2 300px; column-gap: 32px; margin: 16px 0; padding: 14px 18px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
.toc a { display: block; padding: 2px 0; text-decoration: none; break-inside: avoid; }
.toc .n { color: var(--muted); display: inline-block; width: 2.4em; font-variant-numeric: tabular-nums; }
h2[id], h3[id] { scroll-margin-top: 12px; }
h2 .n, h3 .n { color: var(--muted); font-weight: 500; margin-right: 8px; }
h3 { margin-top: 26px; }
pre.code { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; overflow-x: auto; font: 0.83rem/1.5 var(--mono); margin: 10px 0; white-space: pre; }
.diagram { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 12px; margin: 14px 0; overflow-x: auto; }
.diagram svg { display: block; width: 100%; min-width: 760px; height: auto; }
.diagram figcaption { color: var(--muted); font-size: 0.86rem; margin-top: 6px; }
figure.diagram { margin: 14px 0; }
.callout { border-left: 4px solid var(--s1); background: var(--surface); border-radius: 0 8px 8px 0; padding: 10px 14px; margin: 12px 0; }
.callout.warn { border-left-color: var(--s2); }
.meta { display: grid; grid-template-columns: max-content 1fr; gap: 4px 20px; margin: 12px 0; }
.meta dt { color: var(--muted); } .meta dd { margin: 0; }
.sq-box { fill: var(--surface-2); stroke: var(--line); stroke-width: 1.2; }
.sq-life { stroke: var(--line); stroke-width: 1.2; stroke-dasharray: 4 4; }
.sq-msg { stroke: var(--s1); stroke-width: 1.6; fill: none; }
.sq-ret { stroke: var(--muted); stroke-width: 1.4; fill: none; stroke-dasharray: 5 3; }
.sq-note { fill: var(--warn-bg); stroke: var(--warn); stroke-width: 1; }
.sq-t { font-size: 11.5px; fill: var(--fg); } .sq-h { font-size: 12px; font-weight: 600; fill: var(--fg); }
.sq-n { font-size: 11px; fill: var(--warn); }
.ah-s1 { fill: var(--s1); } .ah-mu { fill: var(--muted); } .ah-s2 { fill: var(--s2); }
.d-box { fill: var(--surface); stroke: var(--line); stroke-width: 1.4; } .d-box.g { stroke: var(--s2); } .d-box.ext { stroke-dasharray: 5 4; }
.d-box.core { fill: var(--surface-2); stroke: var(--s1); } .d-box.db { fill: var(--surface-2); stroke: var(--fg); }
.d-t1 { font-size: 13px; font-weight: 600; fill: var(--fg); } .d-t2 { font-size: 11.5px; fill: var(--muted); }
.d-line { stroke: var(--s1); stroke-width: 1.7; fill: none; } .d-line.dash { stroke: var(--muted); stroke-dasharray: 5 4; } .d-line.g { stroke: var(--s2); }
.d-lbl { font-size: 11px; fill: var(--muted); }
@media print { .toc { columns: 2; } .diagram svg { min-width: 0; } }
"""

NAV = [("index.html", "Overview"), ("evaluation.html", "Evaluation"), ("token-optimisation.html", "Token optimisation"),
       ("guardrails.html", "Guardrails"), ("hld.html", "HLD"), ("lld.html", "LLD"), ("architecture.html", "Architecture")]


def page(filename: str, title: str, subtitle: str, body: str, extra_js: str = "") -> str:
    nav = "".join(f'<a href="{href}"{" class=on" if href == filename else ""}>{label}</a>' for href, label in NAV)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style></head>
<body>
<header class="top"><div class="wrap">
  <div class="brand"><small>Bangalore RAG Chatbot · project report</small>
  <h1>{esc(title)}</h1><p class="lede">{esc(subtitle)}</p></div>
  <nav>{nav}</nav>
</div></header>
<main class="wrap">
{body}
<footer>Generated {TODAY} by generate_reports.py · Model: {esc(MODEL)} · Embeddings: all-MiniLM-L6-v2 (local) · Vector DB: Chroma · Framework: LangChain</footer>
</main>
<script>{extra_js}</script>
</body></html>"""


# --------------------------------------------------------------------------
# Chart helpers (inline SVG / CSS; value labels on the marks, data tables for the numbers)
# --------------------------------------------------------------------------
def _bar_path(x, y, w, h, r=4):
    """Bar growing from a flat baseline at x, with a rounded data end (right)."""
    w = max(w, 2 * r)
    return (f"M{x:.1f},{y:.1f} H{x + w - r:.1f} A{r},{r} 0 0 1 {x + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} A{r},{r} 0 0 1 {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z")


def hbar(rows, color="var(--s1)", label_w=190, width=760, vmax=None, fmt=lambda v: f"{v:,}", bar_h=20, gap=9, aria=""):
    """Single-series horizontal bars, value at the tip."""
    vmax = vmax or max(v for _, v in rows) or 1
    plot = width - label_w - 70
    h = len(rows) * (bar_h + gap) + 4
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{esc(aria)}">']
    for i, (label, v) in enumerate(rows):
        y = 2 + i * (bar_h + gap)
        w = plot * v / vmax
        out.append(f'<g><title>{esc(label)}: {fmt(v)}</title>'
                   f'<text x="{label_w - 10}" y="{y + bar_h * 0.72:.1f}" text-anchor="end" font-size="12.5" fill="var(--muted)">{esc(label)}</text>'
                   f'<path d="{_bar_path(label_w, y, w, bar_h)}" fill="{color}"/>'
                   f'<text x="{label_w + max(w, 8) + 8:.1f}" y="{y + bar_h * 0.72:.1f}" font-size="12.5" font-weight="600" fill="var(--fg)">{fmt(v)}</text></g>')
    out.append("</svg>")
    return "".join(out)


def grouped_hbar(groups, series, label_w=150, width=760, bar_h=18, aria=""):
    """groups: [(label, [v_series1, v_series2, ...])]; series: [(name, colour)]. Same scale for all."""
    vmax = max(v for _, vals in groups for v in vals) or 1
    plot = width - label_w - 70
    group_h = len(series) * (bar_h + 2) + 16
    h = len(groups) * group_h + 4
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="{esc(aria)}">']
    for gi, (label, vals) in enumerate(groups):
        y0 = 2 + gi * group_h
        out.append(f'<text x="{label_w - 10}" y="{y0 + bar_h + 1}" text-anchor="end" font-size="12.5" fill="var(--muted)">{esc(label)}</text>')
        for si, ((name, colour), v) in enumerate(zip(series, vals)):
            y = y0 + si * (bar_h + 2)
            w = plot * v / vmax
            out.append(f'<g><title>{esc(label)} · {esc(name)}: {v:,}</title>'
                       f'<path d="{_bar_path(label_w, y, w, bar_h)}" fill="{colour}"/>'
                       f'<text x="{label_w + max(w, 8) + 8:.1f}" y="{y + bar_h * 0.74:.1f}" font-size="12.5" font-weight="600" fill="var(--fg)">{v:,}</text></g>')
    out.append("</svg>")
    return "".join(out)


def legend(items):
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c in items) + "</div>"


def segbar(parts, aria=""):
    """Tall segmented bar: one whole split into parts; label inside only when it fits."""
    total = sum(v for _, v, _ in parts) or 1
    cells = []
    for name, v, colour in parts:
        pct = 100 * v / total
        txt = f"{v} · {pct:.0f}%" if pct >= 16 else ""
        cells.append(f'<div style="width:{pct:.2f}%;background:{colour}" title="{esc(name)}: {v} ({pct:.0f}%)">{txt}</div>')
    return f'<div class="seg" role="img" aria-label="{esc(aria)}">{"".join(cells)}</div>'


def stat(value, label):
    return f'<div class="stat"><div class="v">{value}</div><div class="l">{label}</div></div>'


def table(headers, rows, num_cols=(), cls=""):
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(headers))
    tr = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tablewrap {cls}"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def pill(text, kind):
    return f'<span class="pill {kind}">{esc(text)}</span>'


OK = pill("✓ Pass", "ok")
BAD = pill("✗ Fail", "bad")




# --------------------------------------------------------------------------
# Design-document helpers: numbered sections, contents list, code, callouts
# --------------------------------------------------------------------------
def toc(items):
    """items: [(id, 'Title')] numbered 1..n -> contents box."""
    links = "".join(f'<a href="#{i}"><span class="n">{n}</span>{esc(t)}</a>' for n, (i, t) in enumerate(items, 1))
    return f'<nav class="toc" aria-label="Contents" style="display:block">{links}</nav>'


def section(n, sid, title, body):
    return f'<h2 id="{sid}"><span class="n">{n}</span>{esc(title)}</h2>\n{body}'


def sub(n, sid, title):
    return f'<h3 id="{sid}"><span class="n">{n}</span>{esc(title)}</h3>'


def code(text):
    return f'<pre class="code">{esc(text.strip(chr(10)))}</pre>'


def callout(text, warn=False):
    return f'<div class="callout{" warn" if warn else ""}">{text}</div>'


def meta(rows):
    return '<dl class="meta">' + "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"


def figure(svg, caption=""):
    cap = f"<figcaption>{esc(caption)}</figcaption>" if caption else ""
    return f'<figure class="diagram">{svg}{cap}</figure>'


# --------------------------------------------------------------------------
# SVG: sequence diagrams and box-and-arrow diagrams
# --------------------------------------------------------------------------
_MARKERS = (
    '<defs>'
    '<marker id="m-s1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="ah-s1" d="M0,0 L10,5 L0,10 z"/></marker>'
    '<marker id="m-mu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="ah-mu" d="M0,0 L10,5 L0,10 z"/></marker>'
    '<marker id="m-s2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="ah-s2" d="M0,0 L10,5 L0,10 z"/></marker>'
    '</defs>'
)


def sequence(participants, steps, width=1040, aria=""):
    """participants: ['Name\nsub', ...]. steps (numbered automatically for msg/self):
    ('msg', a, b, text) | ('ret', a, b, text) | ('self', a, text) | ('note', a, b, text) with a, b = participant index."""
    n = len(participants)
    x0, pitch = 80, (width - 160) / max(n - 1, 1)
    xs = [x0 + i * pitch for i in range(n)]
    head_h, y = 40, 40 + 30
    rows = []  # (y, step)
    num = 0
    for st in steps:
        kind = st[0]
        h = 34 if kind in ("msg", "ret") else 46 if kind == "self" else (40 if "\n" not in st[3] else 54)
        rows.append((y, h, st))
        y += h
    total_h = y + 16
    out = [f'<svg viewBox="0 0 {width} {total_h}" role="img" aria-label="{esc(aria)}">', _MARKERS]
    for i, name in enumerate(participants):
        out.append(f'<line class="sq-life" x1="{xs[i]:.0f}" y1="{head_h}" x2="{xs[i]:.0f}" y2="{total_h - 8}"/>')
    for i, name in enumerate(participants):
        lines = name.split("\n")
        out.append(f'<rect class="sq-box" x="{xs[i] - 62:.0f}" y="4" width="124" height="{head_h - 6}" rx="6"/>')
        for k, ln in enumerate(lines):
            cls, dy = ("sq-h", 17 if len(lines) > 1 else 24) if k == 0 else ("sq-t", 31)
            out.append(f'<text class="{cls}" x="{xs[i]:.0f}" y="{4 + dy}" text-anchor="middle">{esc(ln)}</text>')
    for ry, h, st in rows:
        kind = st[0]
        yy = ry + h / 2 + 4
        if kind in ("msg", "ret"):
            num += 1
            _, a, b, text = st
            xa, xb = xs[a], xs[b]
            cls, mk = ("sq-msg", "m-s1") if kind == "msg" else ("sq-ret", "m-mu")
            ya = ry + h - 8
            out.append(f'<line class="{cls}" x1="{xa:.0f}" y1="{ya}" x2="{xb - (6 if xb > xa else -6):.0f}" y2="{ya}" marker-end="url(#{mk})"/>')
            out.append(f'<text class="sq-t" x="{(xa + xb) / 2:.0f}" y="{ya - 5}" text-anchor="middle">{num}. {esc(text)}</text>')
        elif kind == "self":
            num += 1
            _, a, text = st
            xa = xs[a]
            out.append(f'<path class="sq-msg" d="M{xa:.0f},{ry + 12} h34 v18 h-34" marker-end="url(#m-s1)"/>')
            out.append(f'<text class="sq-t" x="{xa + 42:.0f}" y="{ry + 25}">{num}. {esc(text)}</text>')
        else:
            _, a, b, text = st
            xa, xb = min(xs[a], xs[b]), max(xs[a], xs[b])
            lines = text.split("\n")
            bh = 12 + 14 * len(lines)
            bw = max(xb - xa + 140, max(len(ln) for ln in lines) * 6.4 + 28)  # wide enough for its text
            cx = min(max((xa + xb) / 2, 4 + bw / 2), width - 4 - bw / 2)      # kept inside the diagram
            out.append(f'<rect class="sq-note" x="{cx - bw / 2:.0f}" y="{ry + 4}" width="{bw:.0f}" height="{bh}" rx="5"/>')
            for k, ln in enumerate(lines):
                out.append(f'<text class="sq-n" x="{cx:.0f}" y="{ry + 4 + 16 + 14 * k}" text-anchor="middle">{esc(ln)}</text>')
    out.append("</svg>")
    return "".join(out)


def dbox(x, y, w, h, title, lines=(), kind=""):
    """Box with a title and up to a few grey lines. kind: '' | 'g' (guardrail) | 'ext' (external) | 'core' | 'db'."""
    parts = [f'<rect class="d-box {kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>',
             f'<text class="d-t1" x="{x + w / 2:.0f}" y="{y + 20}" text-anchor="middle">{esc(title)}</text>']
    for i, ln in enumerate(lines):
        parts.append(f'<text class="d-t2" x="{x + w / 2:.0f}" y="{y + 38 + 15 * i}" text-anchor="middle">{esc(ln)}</text>')
    return "".join(parts)


def darrow(x1, y1, x2, y2, kind="", label="", lx=None, ly=None, both=False):
    """Arrow; kind: '' | 'dash' | 'g'. both=True draws arrowheads at both ends."""
    mk = {"": "m-s1", "dash": "m-mu", "g": "m-s2"}[kind]
    start = f' marker-start="url(#{mk})"' if both else ""
    out = f'<line class="d-line {kind}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" marker-end="url(#{mk})"{start}/>'
    if label:
        out += f'<text class="d-lbl" x="{lx if lx is not None else (x1 + x2) / 2}" y="{ly if ly is not None else (y1 + y2) / 2 - 5}" text-anchor="middle">{esc(label)}</text>'
    return out


def svg_wrap(w, h, inner, aria=""):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(aria)}">{_MARKERS}{inner}</svg>'
