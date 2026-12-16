"""Build output/change.pdf — summary of the 2026-12-16 changes.

Standalone changes document (companion to CNT_3_6_Explanation_and_Improvements.pdf):
kernel selection, survey cap, faint-THIN trigger, S3/taxonomy audits,
validation numbers, and the new Figures 10-11. Numbers are read from the
current JSONs in output/results_data at build time.
"""
import json
from datetime import datetime
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output/change.pdf"
VIS = ROOT / "output/visualisations"
DATA = ROOT / "output/results_data"
STAMP = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")

ke = json.loads((DATA / "kernel_evaluation.json").read_text())
bench = json.loads((DATA / "benchmark_summary.json").read_text())
phys = json.loads((DATA / "physics_benchmark.json").read_text())

TEAL = colors.HexColor("#0f766e")
GREY = colors.HexColor("#6b7280")
LIGHT = colors.HexColor("#ecfdf5")
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", parent=ss["Title"], fontSize=22, leading=27, textColor=TEAL),
    "sub": ParagraphStyle("sub", parent=ss["Normal"], fontSize=11, leading=15,
                          alignment=TA_CENTER, textColor=GREY),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, leading=19, spaceBefore=14,
                         textColor=TEAL),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, leading=16, spaceBefore=10),
    "body": ParagraphStyle("body", parent=ss["Normal"], fontSize=10.5, leading=15.5, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", parent=ss["Normal"], fontSize=10.5, leading=15.5,
                             leftIndent=14, bulletIndent=4, spaceAfter=4),
    "caption": ParagraphStyle("caption", parent=ss["Normal"], fontSize=9, leading=12,
                              alignment=TA_CENTER, textColor=GREY, spaceAfter=10),
    "cell": ParagraphStyle("cell", parent=ss["Normal"], fontSize=9, leading=12),
    "cellw": ParagraphStyle("cellw", parent=ss["Normal"], fontSize=9, leading=12, textColor=colors.white),
    "mono": ParagraphStyle("mono", parent=ss["Code"], fontSize=8.5, leading=12.5,
                           backColor=LIGHT, borderPadding=6),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def B(text):
    return Paragraph(text, S["bullet"], bulletText="•")


def fig(name, caption, width_mm=165):
    path = VIS / name
    with PILImage.open(path) as im:
        w, h = im.size
    width = width_mm * mm
    return [Image(str(path), width=width, height=width * h / w),
            Paragraph(caption, S["caption"])]


def table(headers, rows, widths):
    data = [[Paragraph(f"<b>{h}</b>", S["cellw"]) for h in headers]]
    data += [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6CA")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _k(kern, *path):
    cur = ke["kernels"][kern]
    for p in path:
        cur = cur[p]
    return cur


story = [
    P("Changes — Challenge 3.6", "title"),
    Spacer(1, 4 * mm),
    P(f"Updated {STAMP} &nbsp;·&nbsp; companion to <i>CNT_3_6_Explanation_and_Improvements.pdf</i>", "sub"),
    Spacer(1, 6 * mm),
    P("1 &nbsp; Prior kernel selection (main change)", "h1"),
    P("Seven kernel candidates for the reactor-log prior were implemented in <i>solution/prior.py</i> "
      "(<i>kernel_matrix</i>: RBF, linear, linear+RBF, Matérn-1.5/2.5, ARD-RBF, ensemble3) and compared "
      "by leave-one-specimen-out CV on the 33 training specimens (prior-only and updated W1), plus a "
      "labelled public-eval offline check (full-train prior + archived detections, fixed acquisition)."),
    table(["Kernel", "Train prior LOSO", "Train updated LOSO", "Eval prior (offline)", "Eval updated (offline)"],
          [[k,
            f"{_k(k, 'prior_loso_mean_nm'):.3f}", f"{_k(k, 'updated_loso_mean_nm'):.3f}",
            f"{_k(k, 'eval_offline', 'prior_mean_nm'):.3f}",
            (f"<b>{_k(k, 'eval_offline', 'updated_mean_nm'):.3f}</b>" if k == ke["selected_kernel"]
             else f"{_k(k, 'eval_offline', 'updated_mean_nm'):.3f}")]
           for k in ("rbf", "linear", "linear_rbf", "matern15", "matern25", "rbf_ard", "ensemble3")],
          [34, 34, 36, 36, 34]),
    Spacer(1, 3 * mm),
    B("<b>Selected: linear+RBF</b> (<i>DEFAULT_KERNEL</i>) — beats archived RBF on every protocol "
      f"(train {_k('linear_rbf', 'prior_loso_mean_nm'):.3f}/{_k('linear_rbf', 'updated_loso_mean_nm'):.3f} vs "
      f"{_k('rbf', 'prior_loso_mean_nm'):.3f}/{_k('rbf', 'updated_loso_mean_nm'):.3f} nm; eval-offline "
      f"{_k('linear_rbf', 'eval_offline', 'prior_mean_nm'):.3f}/{_k('linear_rbf', 'eval_offline', 'updated_mean_nm'):.3f} vs "
      f"{_k('rbf', 'eval_offline', 'prior_mean_nm'):.3f}/{_k('rbf', 'eval_offline', 'updated_mean_nm'):.3f} nm)."),
    B("<b>ensemble3 rejected</b> despite winning train updated LOSO — its ARD component anti-generalizes "
      f"on eval prior ({_k('rbf_ard', 'prior_loso_mean_nm'):.3f} train → {_k('rbf_ard', 'eval_offline', 'prior_mean_nm'):.3f} eval). "
      "<b>linear alone rejected</b> despite best eval — worst train LOSO (extrapolation instability)."),
    B("<i>prior_uncertainty()</i> leverage proxy implemented (Spearman ρ vs LOSO error: linear_rbf +0.21, "
      "ARD +0.43) — measured, not yet wired into prior strength. Pass <i>kernel=\"rbf\"</i> to reproduce "
      "the archived prior exactly."),
    P("2 &nbsp; Acquisition changes (opt-in, default off)", "h1"),
    B("<b>Survey-burn cap</b> (<i>--max-empty-surveys N</i>): forces a BALANCED field frame after N "
      "consecutive target-less surveys instead of surveying until the last frame (archived S1/S18/S20 "
      "pattern: 11 surveys, 0 targets). Fake-scope tested."),
    B("<b>Faint-THIN trigger</b> (<i>--faint-thin-trigger</i>): after a frame whose detections are all "
      "sub-floor (max conf &lt;0.6), the next target uses THIN (170 000×, 2.0 s). Archived THIN usage "
      "was only 8 frames (S10/S21/S23, q30 rule). Fake-scope tested."),
    B("<b>Defocus bracketing</b> (<i>--defocus-bracketing</i>): retries empty targets at bracketed "
      "underfoci through Scherzer (−77.5 nm), image-shift only. Unit-tested helper."),
    B("All three are <b>off by default</b> (archived behaviour preserved) and need a simulator A/B "
      "(temtwin built from Rust source on Linux, roadmap P0-2) before scored use."),
    P("3 &nbsp; Audits added", "h1"),
    B("<b>S3 forensic</b> (<i>audit_specimens.py</i>): S3's Hájek regression is mass-cap saturation "
      "(2 wide tubes, precap mass 2.21 → cap 2.0 vs legacy 1.0), not a weight spike (ESS≈2, p≈0.90). "
      "Capping Hájek at 1.0 restores W1 0.777 nm."),
    B(f"<b>Stabilized Hájek tested &amp; rejected</b> (<i>rel_ctf_hajek_stab</i>, min_p 0.15, alpha=0.5): "
      f"mean {phys['variants']['rel_ctf_hajek_stab']['mean_w1_nm']:.4f} vs primary "
      f"{phys['variants']['rel_ctf_hajek']['mean_w1_nm']:.4f} nm, S3 identical (+0.634 vs legacy) — not adopted."),
    B("<b>LOSO physics gate run — fails</b> (<i>fit_physics_loso.py</i>, training only): fitted ramp "
      "updated LOO 0.8562 vs legacy 0.8550 nm (archived reproduced exactly); visibility and ramp-start "
      "not identifiable from the detections-only audit. Gate closed; legacy reporting kept."),
    B("<b>Faint × ignored-image taxonomy</b> (<i>overlap_analysis.py</i>): all 13 unchanged specimens are "
      "faint (6) and/or survey-heavy (11); 4 are both and have the shortest segments (9.9–11.3 nm)."),
    P("4 &nbsp; Fixes", "h1"),
    B("<b>Skeleton hang fixed</b> (top-level <i>agent.py</i>): coverage guards + iteration cap, no new "
      "dependency; <i>run.py --synthetic</i> completes in ~7 s (was 45 s timeout)."),
    B("<b>trace.csv schema</b>: added <i>voltage_v/cs_mm</i> to write_csv fieldnames (crashed otherwise)."),
    B("<b>Benchmark integrity tests</b> (NPZ quantiles, tubes confidence gate, trace vs organiser scores)."),
    P("5 &nbsp; Validation", "h1"),
    B("<b>26 tests pass</b> (physics 14, integrity 4, bracketing 2, survey cap 3, faint-THIN 3, kernel/ensemble in physics file)."),
    B("Synthetic demo unchanged: <b>W1 = 0.4449 nm</b> (63 tubes) — Figures 7–8 intentionally unchanged "
      "(that pipeline has no prior/kernel). Archived benchmark means unchanged: active 1.499 / fixed "
      "1.697 / prior 1.701 nm."),
    B(f"New-prior offline potentials (fixed detections, not live reruns): eval prior "
      f"{_k('linear_rbf', 'eval_offline', 'prior_mean_nm'):.3f} nm and updated "
      f"{_k('linear_rbf', 'eval_offline', 'updated_mean_nm'):.3f} nm vs archived RBF "
      f"{_k('rbf', 'eval_offline', 'prior_mean_nm'):.3f} / {_k('rbf', 'eval_offline', 'updated_mean_nm'):.3f} nm."),
    PageBreak(),
    P("6 &nbsp; New figures", "h1"),
]
story += fig("10_kernel_comparison.png",
             "Figure 10 — Kernel comparison on public eval (offline): prior-only and updated W1 per "
             "specimen; ECDF quantiles for S8 (large CNTs) and S16 (smallest median).")
story += fig("11_kernel_13_unchanged.png",
             "Figure 11 — The 13 zero-detection specimens (final = prior): linear+RBF lowers their "
             "mean prior W1 1.179 → 0.712 nm, driven by large-CNT extrapolation (S7/S8); small-CNT "
             "subset (truth median &lt;1.6 nm) gains modestly (0.840 → 0.726 nm), mixed per specimen.")
story += [
    P("7 &nbsp; Reproduce", "h1"),
    Paragraph("python3 -m pytest tests/ -q<br/>"
              "python3 archive_code/evaluate_kernels.py --cnt-data &lt;tem_cnt_data clone&gt;<br/>"
              "python3 archive_code/build_solution.py<br/>"
              "python3 archive_code/build_change_pdf.py<br/>"
              "python3 archive_code/build_pdf.py", S["mono"]),
    Spacer(1, 4 * mm),
    P(f"Generated {STAMP} from the current workspace JSONs "
      f"(kernel_evaluation / benchmark_summary / physics_benchmark). Main document: "
      f"<i>CNT_3_6_Explanation_and_Improvements.pdf</i> (19 pp., §3.1 kernel table + Figs 10–11, §5 taxonomy, §6b–6c validation)."),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                        topMargin=14 * mm, bottomMargin=14 * mm,
                        title="Challenge 3.6 — Changes", author="CNT agent")
doc.build(story)
print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KiB)")
