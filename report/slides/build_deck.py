"""Build the viva deck (report/viva_slides.pptx) from report/07 and the results CSVs.

Run from the repository root with a Python that has python-pptx 1.0.2 (it is not a project
dependency):

    python report/slides/build_deck.py                  # writes report/viva_slides.pptx
    python report/slides/build_deck.py --only 3 --out /tmp/s3.pptx   # one slide, for previews

Headline numbers on the result slides (E6 macro table, E7 totals and attribution, the Holm table,
naming-rule firing rates) are read from results/*.csv at build time, so the deck cannot drift from
the committed results. Other numbers are quoted from report chapters 1-6. Speaker notes follow the
narration in report/07_viva_slides_and_demo.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report" / "figures"
RES = ROOT / "results"

INK = RGBColor(0x11, 0x18, 0x27)
BODY = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x0F, 0x76, 0x6E)
ACCENT_LIGHT = RGBColor(0xCC, 0xFB, 0xF1)
WARN = RGBColor(0xB4, 0x53, 0x09)
WARN_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
PANEL = RGBColor(0xF3, 0xF4, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
MONO = "Consolas"
FOOTER = "Sashwath  ·  Cost-aware, change-aware test case prioritization"
GUIDE_PLACEHOLDER = "Project guide: <name>"


# ---------------------------------------------------------------- data from results/*.csv


def _rows(name: str) -> list[dict[str, str]]:
    with open(RES / name, newline="") as fh:
        return list(csv.DictReader(fh))


def macro_table() -> dict[str, dict[str, float]]:
    return {r["ranker"]: {k: float(v) for k, v in r.items() if k not in ("ranker",)} for r in _rows("e6_macro_summary.csv")}


def e7_totals() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in _rows("e7_cost.csv"):
        if r["subset"] != "failing" or r["project"] not in ("okhttp", "cloudify", "titan"):
            continue
        t = out.setdefault(r["ranker"], {})
        for k in ("net_orig_minutes", "net_orig_usd_low", "net_orig_usd_high", "net_orig_kg_co2_low",
                  "net_orig_kg_co2_high", "overhead_minutes", "gross_rf_minutes"):
            t[k] = t.get(k, 0.0) + float(r[k])
        if r["project"] == "titan":
            t["titan_net"] = float(r["net_orig_minutes"])
    return out


def holm_rows() -> list[dict[str, str]]:
    return [r for r in _rows("e2_holm_and_naming.csv") if r["section"] == "holm" and r["significant_holm"] == "True"]


def naming_rows() -> list[dict[str, str]]:
    return [r for r in _rows("e2_holm_and_naming.csv") if r["section"] == "naming"]


# ---------------------------------------------------------------- drawing helpers


def _style(run, size: float, color: RGBColor = BODY, bold: bool = False, font: str = FONT, italic: bool = False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    run.font.color.rgb = color


def _rich(paragraph, text: str, size: float, color: RGBColor = BODY, font: str = FONT):
    """Add runs to a paragraph; **text** is bold."""
    for i, part in enumerate(text.split("**")):
        if part:
            _style(paragraph.add_run(), size, color, bold=bool(i % 2), font=font)
            paragraph.runs[-1].text = part


def _bullet(paragraph, level: int):
    ppr = paragraph._p.get_or_add_pPr()
    indent = Inches(0.28 + 0.3 * level)
    ppr.set("marL", str(int(indent)))
    ppr.set("indent", str(-int(Inches(0.22))))
    bu_font = etree.SubElement(ppr, qn("a:buFont"))
    bu_font.set("typeface", "Arial")
    bu_char = etree.SubElement(ppr, qn("a:buChar"))
    bu_char.set("char", "•" if level == 0 else "–")


def text(slide, left, top, width, height, items, size=18, color=BODY, bullets=True, gap=6, anchor=MSO_ANCHOR.TOP,
         align=PP_ALIGN.LEFT, font=FONT):
    """items: strings or (string, level) tuples."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.04))
    for i, item in enumerate(items):
        line, level = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(gap)
        _rich(p, line, size - 2 * level, color if level == 0 else MUTED if color == BODY else color, font)
        if bullets:
            _bullet(p, level)
    return box


def title(slide, heading: str, kicker: str | None = None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.42), Inches(0.09), Inches(0.62))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    if kicker:
        text(slide, 0.75, 0.14, 11.5, 0.36, [kicker.upper()], size=11, color=ACCENT, bullets=False)
    text(slide, 0.75, 0.38, 12.0, 0.75, [heading], size=30, color=INK, bullets=False, anchor=MSO_ANCHOR.MIDDLE)
    for r in slide.shapes[-1].text_frame.paragraphs[0].runs:
        r.font.bold = True


def footer(slide, number: int):
    text(slide, 0.5, 7.02, 9.0, 0.36, [FOOTER], size=10, color=MUTED, bullets=False)
    text(slide, 11.8, 7.02, 1.0, 0.36, [str(number)], size=10, color=MUTED, bullets=False, align=PP_ALIGN.RIGHT)


def panel(slide, left, top, width, height, fill=PANEL, line: RGBColor | None = None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.06
    s.shadow.inherit = False
    return s


def label(shape, lines, size=16, color=INK, bold_first=True, align=PP_ALIGN.CENTER):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _rich(p, f"**{line}**" if (i == 0 and bold_first and "**" not in line) else line, size if i == 0 else size - 3, color)


def table(slide, left, top, width, rows, col_widths, size=13, header_fill=ACCENT, highlight_rows=(), row_h=0.36):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width),
                                   Inches(row_h * len(rows)))
    tbl = shape.table
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (ACCENT_LIGHT if r in highlight_rows else
                                                                   (WHITE if r % 2 else PANEL))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            _rich(p, str(value), size, WHITE if r == 0 else BODY)
            if r == 0:
                for run in p.runs:
                    run.font.bold = True
    return shape


def picture(slide, name, left, top, width):
    return slide.shapes.add_picture(str(FIG / name), Inches(left), Inches(top), width=Inches(width))


def notes(slide, body: str):
    slide.notes_slide.notes_text_frame.text = body


def arrow_right(slide, left, top, width=0.45, height=0.42):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    a.fill.solid()
    a.fill.fore_color.rgb = MUTED
    a.line.fill.background()


def fmt(x: float, nd: int = 1) -> str:
    return f"{x:,.{nd}f}"


# ---------------------------------------------------------------- slides


def s_title(s, n):
    band = panel(s, 0, 0, 13.333, 7.5, fill=WHITE, shape=MSO_SHAPE.RECTANGLE)
    band.line.fill.background()
    side = panel(s, 0, 0, 0.35, 7.5, fill=ACCENT, shape=MSO_SHAPE.RECTANGLE)
    side.line.fill.background()
    text(s, 1.0, 1.55, 11.3, 1.9, ["Cost-Aware, Change-Aware Test Case Prioritization for Continuous Integration"],
         size=40, color=INK, bullets=False)
    for r in s.shapes[-1].text_frame.paragraphs[0].runs:
        r.font.bold = True
    text(s, 1.0, 3.55, 11.0, 0.9, ["A learned failure-risk model, language-neutral change relevance and execution cost, "
                                   "evaluated by leakage-free replay of real CI history (RTPTorrent)"],
         size=20, color=MUTED, bullets=False)
    line = s.shapes.add_connector(1, Inches(1.0), Inches(4.75), Inches(5.0), Inches(4.75))
    line.line.color.rgb = ACCENT
    line.line.width = Pt(2)
    text(s, 1.0, 4.95, 11.0, 1.4, ["**Sashwath**  ·  B.Tech Artificial Intelligence and Data Science",
                                   "Sri Ramakrishna Engineering College, Coimbatore",
                                   f"{GUIDE_PLACEHOLDER}  ·  Viva voce, December 2026"],
         size=17, color=BODY, bullets=False, gap=4)
    notes(s, "Good morning. My project reorders the tests that continuous integration runs on every commit, so that "
             "the tests most likely to catch the commit's bug run first and cheapest first, and it measures what that "
             "saves in runner time, money and emissions. [Fill in the guide's name on this slide before the viva.]")


def s_problem(s, n):
    title(s, "CI makes developers wait for the failing test", "Motivation")
    text(s, 0.75, 1.45, 6.4, 4.2, [
        "CI runs the whole test suite on every push, in a fixed order unrelated to the change",
        "Original CI order: first failure after **826.6 s** on average (3 projects), **2,327 s ≈ 39 min** on titan",
        "An oracle order would surface it after **38.9 s**",
        "If CI stops at the first failure, every second before it is paid runner time, money and energy",
        "Prioritization reorders tests without skipping any, so no failure is missed: they only arrive earlier",
    ], size=19)
    steps = [("Push", ""), ("Full suite", "fixed order"), ("Failure found late", ""), ("Waiting", "runner time · energy")]
    for i, (a, b) in enumerate(steps):
        y = 1.5 + i * 1.02
        box = panel(s, 7.7, y, 4.6, 0.78, fill=WARN_LIGHT if i >= 2 else PANEL)
        label(box, [a] + ([b] if b else []), size=17)
        if i < 3:
            dn = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(9.85), Inches(y + 0.8), Inches(0.3), Inches(0.2))
            dn.fill.solid()
            dn.fill.fore_color.rgb = MUTED
            dn.line.fill.background()
    goal = panel(s, 0.75, 5.75, 11.55, 1.0, fill=ACCENT_LIGHT)
    label(goal, ["Goal: order each job's test classes using only what is known before it runs (builds with build_seq < b),",
                 "so failures surface early, and report what that saves net of the model's own overhead"],
          size=17, bold_first=False)
    footer(s, n)
    notes(s, "Continuous integration runs the full suite on every push. On these projects the first failing test "
             "finishes after 826.6 seconds on average under the original order, and after about 39 minutes on titan, "
             "while a perfect order would show it within 39 seconds. If CI stops at the first failure, that waiting is "
             "also paid runner time and energy. My goal is to order the tests of each job using only what is known "
             "before it runs, and to report the savings net of the model's own cost.")


def s_gap(s, n):
    title(s, "Where prior work stops", "Research gap (Chapter 2)")
    chips = ["C1  Language-neutral", "C2  Strict anti-leakage", "C3  Modular ablation", "C4  Net cost and CO₂"]
    for i, chip in enumerate(chips):
        c = panel(s, 0.75 + i * 2.98, 1.32, 2.86, 0.5, fill=ACCENT_LIGHT)
        label(c, [chip], size=14)
    rows = [["Work", "Signals", "C1", "C2", "C3", "C4"],
            ["Rothermel et al. 2001", "Code coverage", "No", "n/a", "No", "No"],
            ["Kim & Porter 2002", "Smoothed failure history", "Yes", "Partial", "No", "Partial"],
            ["Marijan et al. 2013 (ROCKET)", "Failure history + execution time", "Yes", "Partial", "No", "Partial"],
            ["Machalica et al. 2019 (Facebook)", "Learned selection on history", "Partial", "Partial", "Partial", "Partial"],
            ["Peng et al. 2020", "IR + execution time + failures", "Partial", "Partial", "Yes", "Partial"],
            ["This thesis", "P (XGBoost) + R (change) + C (cost)", "Yes*", "Yes", "Yes", "Yes*"]]
    table(s, 0.75, 2.05, 11.8, rows, [3.3, 4.1, 1.1, 1.1, 1.1, 1.1], size=15, highlight_rows=(6,), row_h=0.48)
    text(s, 0.75, 5.55, 11.8, 1.4, [
        "No reviewed work meets all four; the contribution is the **combination**, not a new signal",
        "Peng et al.'s CCHIR (failures × IR ÷ time) has the same product form as this fusion with all weights = 1",
        "* evaluated on Java only; savings assume fail-fast CI and exclude Git preprocessing time. All 16 works: Table 2.1",
    ], size=15)
    footer(s, n)
    notes(s, "I compared prior work against four criteria. Kim and Porter and ROCKET are history heuristics: "
             "language-neutral but evaluated as single techniques. Facebook's predictive selection learns from history "
             "with a time-based holdout. Peng et al. are the closest: they combine IR, execution time and failure "
             "history in every combination, and their CCHIR rule has the same product form as my fusion with all "
             "weights equal to one. What none of them does is all four together: language-neutral signals, build-level "
             "anti-leakage, a full ablation through one ranker, and savings net of overhead in money and CO2. "
             "So my contribution is the combination, not a new kind of signal.")


def s_data(s, n):
    title(s, "Data and leakage-free replay", "Dataset and evaluation harness (Chapter 3)")
    rows = [["Project", "Jobs", "Failing jobs", "Test failing", "Role"],
            ["okhttp", "5,497", "779", "215", "main"],
            ["cloudify", "4,973", "496", "149", "main"],
            ["titan", "941", "254", "76", "main"],
            ["HikariCP", "1,577", "125", "32", "development"]]
    table(s, 0.75, 1.5, 6.6, rows, [1.45, 1.05, 1.3, 1.6, 1.2], size=15, row_h=0.46)
    text(s, 0.75, 3.95, 6.6, 1.2, ["HikariCP fails Gate 1 (median 14 test classes per job < 20), so it is used for "
                                   "development only and kept out of the Holm family"], size=14, color=MUTED, bullets=False)
    text(s, 7.75, 1.45, 4.9, 3.8, [
        "**RTPTorrent v1.0** (MSR 2020): Travis CI jobs, test-class verdicts and durations, Git repositories",
        "**Gate 1**: 8 data-quality checks; build inference splits **0** Travis builds",
        "A job in build b sees only builds with **build_seq < b**, never its concurrent sibling jobs",
        "Invariance tests change or delete builds ≥ b and check every feature is unchanged",
    ], size=17)
    widths, names, fills = (6.95, 1.16, 3.47), ("train 60%", "val 10%", "test 30%"), (PANEL, WARN_LIGHT, ACCENT_LIGHT)
    x = 0.75
    for w, name, fill in zip(widths, names, fills):
        box = panel(s, x, 5.55, w - 0.04, 0.62, fill=fill, shape=MSO_SHAPE.RECTANGLE)
        label(box, [name], size=15)
        x += w
    text(s, 0.75, 6.25, 11.6, 0.75, ["Chronological split cut only between builds and counted in eligible failing jobs "
                                    "(failing, ≥ 6 test classes); weights are tuned on validation only, the test window "
                                    "is scored once"], size=14, color=MUTED, bullets=False)
    footer(s, n)
    notes(s, "I use RTPTorrent version 1.0. Three projects pass all eight Gate 1 data checks; HikariCP has only 14 test "
             "classes per job, so it is my development project. Jobs of one Travis build run at the same time, so my "
             "harness groups them into builds - the inference never splits a real Travis build - and a job in build b "
             "may only learn from earlier builds, never from its siblings. Leakage tests modify or delete later builds "
             "and check that no feature changes. The split is 60/10/30 in time order, counted in eligible failing jobs "
             "because failures cluster early.")


def s_arch(s, n):
    title(s, "Three layers, one direction", "Architecture (Chapter 4)")
    layers = [("integrations/", "tcp rank CLI  ·  runner and CI adapters"),
              ("ingest/", "RTPTorrent reader  ·  Git diffs  ·  point-in-time change context"),
              ("core/", "schema  ·  signals P R C  ·  XGBoost model  ·  fusion  ·  explanations  ·  evaluation")]
    for i, (name, desc) in enumerate(layers):
        y = 1.5 + i * 1.6
        box = panel(s, 0.75, y, 6.8, 1.15, fill=ACCENT_LIGHT if i == 2 else PANEL)
        label(box, [name, desc], size=20)
        if i < 2:
            dn = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(4.0), Inches(y + 1.18), Inches(0.35), Inches(0.38))
            dn.fill.solid()
            dn.fill.fore_color.rgb = ACCENT
            dn.line.fill.background()
    text(s, 8.0, 1.5, 4.6, 4.6, [
        "Imports point one way: integrations → ingest → core",
        "core contains no Git calls and no RTPTorrent parsing, so the same engine can rank tests in any repository",
        "An AST-based test (tests/test_layers.py) fails the build if a layer imports upwards",
        "Every experiment reads a YAML config and writes a CSV; every number in the report comes from those CSVs",
    ], size=17)
    footer(s, n)
    notes(s, "The code has three layers. Core holds the signals, model, fusion and evaluation and knows nothing about "
             "Git or RTPTorrent. Ingest adapts datasets and Git history to a common schema. Integrations hold the CLI. "
             "An automated test parses the imports and fails if a lower layer imports a higher one. Every experiment "
             "writes a CSV, and every number in the thesis comes from those files.")


def s_signals(s, n):
    title(s, "Three separate signals", "Method (Chapter 4)")
    cards = [("P  failure risk", ["XGBoost on 15 history features (runs, fails, streaks, flips, EWMAs)",
                                  "Expanding-window retraining every 50 jobs",
                                  "Recency fallback until 10 failing runs",
                                  "Uncalibrated risk score: orders tests, not a probability"]),
             ("R  change relevance", ["Co-change of changed files and test files",
                                      "BM25: commit diff vs. test source, per blob_sha",
                                      "Co-failure and path-token overlap",
                                      "Plain mean of the four; Java naming rules optional, off"]),
             ("C  execution cost", ["Median of the last 5 durations",
                                    "Welford online mean and variance",
                                    "Corrupt and zero durations clamped",
                                    "Job-median fallback for new tests"])]
    for i, (head, lines) in enumerate(cards):
        x = 0.75 + i * 4.0
        panel(s, x, 1.45, 3.75, 4.55, fill=PANEL)
        hdr = panel(s, x, 1.45, 3.75, 0.7, fill=ACCENT)
        label(hdr, [head], size=20, color=WHITE)
        text(s, x + 0.1, 2.3, 3.55, 3.6, lines, size=16)
    text(s, 0.75, 6.15, 11.8, 0.85, ["A mechanic checks the parts that broke before (P) and the parts near today's repair "
                                   "(R), and does the quick checks first (C)."], size=16, color=MUTED, bullets=False)
    footer(s, n)
    notes(s, "P is an XGBoost classifier over fifteen history features, retrained every fifty jobs on all earlier data. "
             "Its output ranks tests but is not a calibrated probability. R is language-neutral: co-change, BM25 between "
             "the diff and each test's source, co-failure and path overlap, averaged. C is the median of the last five "
             "durations. Each signal lives in its own module and can be switched off, which is what makes the ablation "
             "possible.")


def s_fusion(s, n):
    title(s, "Fusion and validation-only tuning", "Method (Chapter 4)")
    box = panel(s, 0.75, 1.45, 11.8, 1.05, fill=ACCENT_LIGHT)
    label(box, ["score(t) = α·log P(t) + β·log(ε + R(t)) − γ·log C(t)"], size=26)
    steps = ["Replay train + validation once", "Grid-search β, γ, ε on validation APFDc", "Lock the weights",
             "Score the test window once"]
    for i, st in enumerate(steps):
        x = 0.75 + i * 3.0
        b = panel(s, x, 2.85, 2.5, 1.0, fill=PANEL)
        label(b, [st], size=15, bold_first=False)
        if i < 3:
            arrow_right(s, x + 2.53, 3.14)
    text(s, 0.75, 4.15, 11.8, 2.7, [
        "Arms are the same ranker with weights switched off: P (β = γ = 0), P+R, P+C, P+R+C",
        "α = 1 fixed (the order only depends on weight ratios); β, γ ∈ {0.01 … 4}, ε ∈ {10⁻⁴, 10⁻³, 10⁻²}",
        "Sorting by score = sorting by risk × relevance ÷ cost; with all weights 1 it is Peng et al.'s CCHIR",
        "Limits: the grid has no 0 and ties go to the smallest weights, so a signal can never be switched off by tuning",
    ], size=17)
    footer(s, n)
    notes(s, "The three signals combine in one log-linear score. Disabling a signal sets its weight to zero, so all "
             "ablation arms run through the same ranker. The weights are chosen only on the validation window, then "
             "locked, and the test window is scored once. Exponentiating the score shows it sorts by risk times "
             "relevance divided by cost; with all weights equal to one that is Peng et al.'s CCHIR rule. One limit: the "
             "weight grid has no zero, so tuning cannot switch a signal off.")


def s_e2(s, n):
    title(s, "E1–E2: history is strong; R helps on cloudify", "Results (Chapter 5)")
    picture(s, "e2_ablation.png", 0.6, 1.4, 7.4)
    holm = holm_rows()
    text(s, 8.2, 1.4, 4.5, 5.4, [
        "E1: P beats random on all 3 projects (p ≤ 5.4×10⁻¹⁰, A12 0.83–0.98) but only **ties** recently-failed",
        "cloudify: adding R lifts APFD **94.47 → 97.44 %** (Holm p_adj = 0.0017)",
        "okhttp: P+R+C has the best APFDc (88.67 %, not significant) but loses 1.82 pp APFD (significant)",
        f"**{len(holm)} of 54** headline tests survive Holm; none beats recently-failed",
        "Java naming rules fire on 0.34–1.81 % of runs: ≤ 0.23 pp effect",
    ], size=16)
    footer(s, n)
    notes(s, "In E1 the history model clearly beats random but only ties the recently-failed heuristic. In E2, the "
             "clearest effect of R is on cloudify, where APFD rises by almost three points to 97.44 percent, and that "
             "survives Holm correction over 54 tests. On okhttp, adding R and C gives the best APFDc and the shortest "
             "time to first failure, but those gains are not significant, while the APFD drop is. Five of 54 headline "
             "comparisons survive correction, and after correction no arm beats recently-failed. The naming rules "
             "barely fire on this data, so they change results by at most 0.23 points.")


def s_e4e6(s, n):
    title(s, "E4–E6: tight budgets and the cross-project view", "Results (Chapter 5)")
    picture(s, "e4_budget.png", 0.6, 1.3, 7.0)
    m = macro_table()
    names = [("original", "Original order"), ("random", "Random"), ("recently_failed", "Recently-failed"),
             ("p_only", "P"), ("p_r", "P+R"), ("p_r_c", "P+R+C"), ("optimal", "Optimal (ceiling)")]
    rows = [["Macro, 3 projects", "APFD %", "APFDc %", "TTFF s"]]
    for key, nice in names:
        r = m[key]
        rows.append([nice, fmt(100 * r["mean_apfd"], 2), fmt(100 * r["mean_apfdc"], 2), fmt(r["mean_ttff_s"])])
    table(s, 7.85, 1.35, 4.85, rows, [2.15, 0.9, 0.95, 0.85], size=13, highlight_rows=(3, 6), row_h=0.38)
    text(s, 0.75, 4.1, 6.9, 2.8, [
        "cloudify: P+R and P+R+C catch **74.2 %** of failures in the first 10 % of suite time (original: 0 %)",
        "okhttp: P+R+C reaches 89.8 % within 25 % of suite time",
        "Macro APFDc: P+R+C **84.22 %** vs. recently-failed **84.18 %**: parity, not a lead",
        "The macro TTFF lead comes mostly from titan, where it is not significant (p = 0.73)",
    ], size=16)
    footer(s, n)
    notes(s, "Under tight time budgets, on cloudify the models catch 74 percent of failures in the first tenth of the "
             "suite's time, where the original order catches none. Across the three projects, P plus R leads macro APFD, "
             "and the full model matches recently-failed on macro APFDc, 84.22 against 84.18 - that is parity, not a "
             "lead. Its lower macro time to first failure comes mostly from titan and is not significant there.")


def s_e7(s, n):
    title(s, "E7: what the ordering saves under fail-fast CI", "Results (Chapter 5)")
    picture(s, "e7_cost.png", 0.75, 1.3, 11.8)
    t = e7_totals()
    prc, ponly, rf = t["p_r_c"], t["p_only"], t["recently_failed"]
    kpis = [(f"{fmt(prc['net_orig_minutes'])} min", "net runner time saved"),
            (f"${prc['net_orig_usd_low']:.2f}–{prc['net_orig_usd_high']:.2f}", "runner spend (low–high)"),
            (f"{prc['net_orig_kg_co2_low']:.2f}–{prc['net_orig_kg_co2_high']:.2f} kg", "CO₂e (low–high)"),
            (f"{prc['overhead_minutes']:.2f} min", "overhead, 6,006 jobs")]
    for i, (big, small) in enumerate(kpis):
        b = panel(s, 0.75 + i * 2.98, 5.15, 2.8, 0.95, fill=ACCENT_LIGHT)
        label(b, [big, small], size=20)
    share = 100 * ponly["net_orig_minutes"] / prc["net_orig_minutes"]
    titan_share = 100 * prc["titan_net"] / prc["net_orig_minutes"]
    text(s, 0.75, 6.2, 11.8, 0.8, [
        f"P alone nets {share:.1f} % of it; recently-failed nets {fmt(rf['net_orig_minutes'])} min; titan contributes "
        f"{titan_share:.0f} %. Assumes CI stops at the first failure; overhead excludes Git preprocessing."],
        size=15, color=MUTED, bullets=False)
    footer(s, n)
    notes(s, "For E7 I charged the model's scoring and retraining time to every one of the 6,006 test-window jobs. "
             "Against the original order, P plus R plus C nets 2,687.8 runner-minutes, 21 to 86 dollars and 0.13 to 1.94 "
             "kilograms of CO2-equivalent, for 1.68 minutes of overhead. But almost all of it comes from failure history: "
             "P alone nets 99.3 percent, and even the simple recently-failed heuristic nets 2,405 minutes. Titan's long "
             "suites contribute 87 percent. These savings exist only if CI stops at the first failure.")


def s_cli(s, n):
    title(s, "Explaining a real ranking: tcp rank", "Case study (§5.6)")
    out = ["$ tcp rank --project HikariCP --build 72150503 --top 5",
           "rank   score  test_id                               reason",
           "   1  -0.096  com.zaxxer.hikari.TestValidation      6.9% fail risk, test file changed, 0.04 s",
           "   2  -0.444  com.zaxxer.hikari.TestConcurrentBag   14% fail risk, path overlap (0.50), 0.02 s",
           "   3  -0.454  com.zaxxer.hikari.UnwrapTest          11% fail risk, path overlap (0.60), 0.02 s",
           "   4  -0.704  com.zaxxer.hikari.JdbcDriverTest      13% fail risk, path overlap (0.50), 0.03 s",
           "   5  -1.650  com.zaxxer.hikari.TestPropertySetter  8.5% fail risk, path overlap (0.50), 0.03 s"]
    panel(s, 0.75, 1.45, 11.8, 2.75, fill=INK)
    text(s, 0.95, 1.6, 11.4, 2.5, out, size=13, color=WHITE, bullets=False, gap=2, font=MONO)
    text(s, 0.75, 4.45, 11.8, 2.4, [
        "TestValidation was **10th** in the original CI order and was the failing test; it moves to **rank 1**",
        "Reasons: the test file itself changed, it is fast (0.04 s), and it has a moderate risk score",
        "\"6.9% fail risk\" is the uncalibrated P score (0.069), printed by the frozen CLI, not a probability",
        "Ranks 2–5 share path overlap only because every HikariCP path contains com/zaxxer/hikari",
        "Build 72150503 is a test-window offender job, never used for training or tuning",
    ], size=16)
    footer(s, n)
    notes(s, "Here is the CLI on a real failing build from HikariCP's test window. The test that actually failed ran "
             "tenth in CI; my ranker puts it first and says why: the test file changed in this commit, it runs in 0.04 "
             "seconds, and it has a moderate risk score. The CLI prints that score as 6.9 percent, but it is an "
             "uncalibrated score, not a probability. The path-overlap reasons for ranks two to five are weak: every "
             "HikariCP path shares the same package tokens.")


def s_limits(s, n):
    title(s, "Threats to validity and SDG alignment", "Discussion (Chapter 6)")
    panel(s, 0.75, 1.45, 7.3, 5.4, fill=PANEL)
    text(s, 0.95, 1.52, 6.9, 0.48, ["Threats"], size=19, color=INK, bullets=False)
    text(s, 0.95, 2.05, 6.9, 4.7, [
        "Savings assume fail-fast CI; Maven runs the full suite by default",
        "Split cuts placed using failure counts (eligible jobs)",
        "Overhead excludes Git preprocessing: break-even rates are lower bounds",
        "54 headline tests, only 5 survive Holm",
        "titan dominates totals (87 % of E7 savings)",
        "Small validation windows (24 jobs on titan); no zero in the weight grid",
        "P is an uncalibrated risk score; replay assumes order-independent tests",
        "Java/Maven, test-class granularity only",
    ], size=15, gap=4)
    sdg = [("SDG 9", "Open, language-neutral CI tooling with explainable rankings"),
           ("SDG 12", "Less wasted compute under fail-fast CI, net of model overhead"),
           ("SDG 13", "0.13–1.94 kg CO₂e saved in the evaluation, modelled scenarios")]
    for i, (g, d) in enumerate(sdg):
        b = panel(s, 8.35, 1.45 + i * 1.83, 4.2, 1.6, fill=ACCENT_LIGHT)
        label(b, [g, d], size=19)
    footer(s, n)
    notes(s, "The main threats: the savings assume CI stops at the first failure, which Maven does not do by default; "
             "the split points were placed using failure counts; the overhead excludes Git preprocessing; only five of "
             "54 headline tests survive correction; titan dominates the totals; validation windows are small and the "
             "grid has no zero; P is a risk score, not a probability; and the data is Java at class granularity. "
             "The work relates to SDGs 9, 12 and 13 through open CI tooling and reduced compute and emissions.")


def s_conclusion(s, n):
    title(s, "Conclusion and future work", "Chapter 6")
    text(s, 0.75, 1.45, 6.0, 4.9, [
        "Failure history does most of the work",
        "Change relevance gives a significant APFD gain on cloudify; cost trades test position for wall-clock time",
        "The full model is on par with recently-failed (macro APFDc 84.22 vs 84.18 %)",
        "2,687.8 net runner-minutes under fail-fast CI, 99.3 % of it from P",
        "Keeping P, R and C separate is what made these attributions measurable",
    ], size=18)
    panel(s, 7.1, 1.45, 5.45, 4.9, fill=PANEL)
    text(s, 7.3, 1.52, 5.1, 0.48, ["Next"], size=19, color=INK, bullets=False)
    text(s, 7.3, 2.05, 5.1, 4.2, [
        "Zero in the weight grid, per-component R weights, calibrated P",
        "Safe test selection with adaptive conformal inference",
        "Evaluation on Python and JavaScript repositories",
        "Open-source release: GitHub Action, pytest plugin (prototypes exist, unevaluated)",
    ], size=16)
    b = panel(s, 0.75, 6.45, 11.8, 0.5, fill=ACCENT_LIGHT)
    label(b, ["Thank you  ·  questions welcome"], size=17)
    footer(s, n)
    notes(s, "To conclude: keeping the three signals separate let me measure what each adds. Failure history does most "
             "of the work, change relevance gives a significant gain on cloudify, and cost trades test position for "
             "wall-clock time. The full model reaches parity with a strong heuristic, and the savings under fail-fast CI "
             "come almost entirely from history. Next I would fix the tuning limits, add safe test selection, and "
             "evaluate on non-Java repositories. Thank you, I am happy to take questions.")


def s_backup_holm(s, n):
    title(s, "Backup: Holm–Bonferroni over 54 headline tests", "Backup")
    rows = [["Project", "Metric", "Arm", "vs.", "Mean Δ", "Better / worse jobs", "Raw p", "Holm p"]]
    for r in holm_rows():
        rows.append([r["project"], r["metric"].upper(), r["ranker"], r["baseline"], f"{100 * float(r['mean_diff']):+.2f} pp",
                     f"{int(float(r['better_jobs']))} / {int(float(r['worse_jobs']))}", f"{float(r['p']):.2e}",
                     f"{float(r['p_holm']):.2e}"])
    table(s, 0.75, 1.5, 11.8, rows, [1.35, 1.0, 1.15, 1.75, 1.35, 2.1, 1.55, 1.55], size=14, row_h=0.46)
    text(s, 0.75, 4.55, 11.8, 2.2, [
        "Family: {P+R, P+C, P+R+C} × {P, recently-failed} × {APFD, APFDc, TTFF} × 3 projects = 54 paired Wilcoxon tests",
        "14 have raw p < 0.05; the 5 above survive. Only the cloudify APFD gains are improvements",
        "The family was fixed while writing the report, after the experiments, but includes every headline comparison",
    ], size=16)
    footer(s, n)
    notes(s, "If asked about multiple comparisons: this is the full headline family. Fourteen comparisons have raw "
             "p below 0.05, five survive Holm. The two cloudify APFD gains are the only improvements; the other three "
             "are okhttp APFD losses when cost is added.")


def s_backup_titan(s, n):
    title(s, "Backup: why titan tuned β = γ = 0.01", "Backup")
    text(s, 0.75, 1.5, 11.8, 5.2, [
        "Only **24** eligible validation jobs on titan",
        "Tuned P+R and P+R+C reach validation APFDc 0.7424 / 0.7427: a flat landscape",
        "Ties go to the smallest β, γ, ε and the grid has no 0, so flat validation lands on 0.01",
        "Each single R component scored higher on titan validation (0.7434–0.7493) than the equal-weight mean: dilution",
        "Not re-tuned on the test window. On test, P+R+C lowers TTFF vs. recently-failed by 215 s, "
        "but not significantly (p = 0.73; shorter on 36 jobs, longer on 32)",
        "Fix (future work): include 0 in the grid, save the full grid, tune per-component R weights",
    ], size=18)
    footer(s, n)
    notes(s, "Three reasons: a 24-job validation window, tie-breaking toward the smallest weights with no zero in the "
             "grid, and dilution of R by averaging. I did not re-tune on the test window.")


def s_backup_naming(s, n):
    title(s, "Backup: naming rules and other languages", "Backup")
    rows = [["Project", "Test-window runs", "Rule fires", "Fire rate", "Failing runs where it fires"]]
    for r in naming_rows():
        rows.append([r["project"], f"{int(float(r['runs'])):,}", f"{int(float(r['fired'])):,}",
                     f"{100 * float(r['fire_rate']):.2f} %", f"{int(float(r['fired_failing']))} / {int(float(r['failing_runs']))}"])
    table(s, 0.75, 1.5, 11.8, rows, [2.2, 2.4, 1.9, 1.9, 3.4], size=15, row_h=0.46)
    text(s, 0.75, 4.15, 11.8, 2.6, [
        "Adding configs/naming/java.yaml changes APFD/APFDc by at most 0.23 pp (≤ 0.11 pp on the main projects)",
        "This shows the language-neutral components do not depend on naming rules in these Java projects",
        "It does **not** show that R works in other languages: the tokenizer and BM25 are language-neutral, "
        "but evaluation on Python or JavaScript is future work",
    ], size=17)
    footer(s, n)
    notes(s, "The naming rules rarely fire, so matching them is weak evidence. The honest claim is that R does not "
             "depend on them here; generalization to other languages is untested.")


SLIDES = [s_title, s_problem, s_gap, s_data, s_arch, s_signals, s_fusion, s_e2, s_e4e6, s_e7, s_cli, s_limits,
          s_conclusion, s_backup_holm, s_backup_titan, s_backup_naming]


def build(out: Path, only: int | None = None) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(Inches(13.333)), Emu(Inches(7.5))
    blank = prs.slide_layouts[6]
    for i, make in enumerate(SLIDES, start=1):
        if only is not None and i != only:
            continue
        make(prs.slides.add_slide(blank), i)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "report" / "viva_slides.pptx")
    ap.add_argument("--only", type=int, default=None, help="build only this 1-based slide (for previews)")
    args = ap.parse_args()
    print(build(args.out, args.only))


if __name__ == "__main__":
    main()
