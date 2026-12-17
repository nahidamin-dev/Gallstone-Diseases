"""
Generate a minimal, clean 12-slide presentation STRICTLY following the official
ICEFronT 2026_Template.pptx layout (Title Slide 1, Solid Crimson Header/Footer
Bars, Top-Right Logo, Gold Accents, and Thank You Slide 4), with concise text
and high-impact visual charts.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Exact ICEFronT 2026 Template Palette
CRIMSON = RGBColor(0x91, 0x2B, 0x2B)
CRIMSON_HEX = "#912B2B"
MID_RED_HEX = "#B85D5D"
SLATE_BAR_HEX = "#8C9BB0"
GOLD = RGBColor(0xC5, 0x99, 0x46)
DARK = RGBColor(0x1F, 0x2A, 0x37)
SLATE = RGBColor(0x5B, 0x67, 0x75)
BG_LIGHT = RGBColor(0xF5, 0xF7, 0xF9)
SOFT_RED = RGBColor(0xFD, 0xF3, 0xF3)
BORDER_GRAY = RGBColor(0xD8, 0xDE, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT_NAME = "Times New Roman"

SLIDE_W = Inches(13.333333)
SLIDE_H = Inches(7.5)


def generate_charts(charts_dir: Path):
    """Generate clean, high-DPI Matplotlib charts matching the ICEFronT crimson palette."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    # 1. 10-Model Classification Benchmark
    models = [
        "Decision Tree (DT)", "KNN", "Naive Bayes (NB)", "Gradient Boost (GB)",
        "Random Forest (RF)", "AdaBoost (ABC)", "SVM", "SGD Classifier",
        "Logistic Reg. (LR)", "XGBoost (XGB)"
    ]
    accs = [62.50, 73.44, 75.00, 76.56, 79.69, 79.69, 79.69, 82.81, 85.94, 87.50]
    colors = [SLATE_BAR_HEX] * 9 + [CRIMSON_HEX]

    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=300)
    bars = ax.barh(models, accs, color=colors, height=0.60, edgecolor="none")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%)", fontsize=10.5, fontweight="bold", color="#1F2A37")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=10, colors="#334155")
    ax.tick_params(axis="x", labelsize=9.5, colors="#475569")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(CRIMSON_HEX)

    for idx, (bar, val) in enumerate(zip(bars, accs)):
        is_top = (idx == len(accs) - 1)
        ax.text(
            val + 1.2, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%", va="center", ha="left",
            fontsize=10, fontweight="bold" if is_top else "normal",
            color=CRIMSON_HEX if is_top else "#334155"
        )
    plt.tight_layout()
    p1 = charts_dir / "chart_benchmark.png"
    plt.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)

    # 2. XGBoost Stage Progression
    stages = ["Baseline\n(Raw Data)", "After\nPreprocessing", "Grid Search\nTuned (5-Fold CV)"]
    stage_vals = [85.93, 87.50, 89.06]
    stage_colors = [SLATE_BAR_HEX, MID_RED_HEX, CRIMSON_HEX]

    fig, ax = plt.subplots(figsize=(5.5, 3.3), dpi=300)
    bars = ax.bar(stages, stage_vals, color=stage_colors, width=0.50, edgecolor="none")
    ax.set_ylim(80, 92)
    ax.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold", color="#1F2A37")
    ax.set_title("XGBoost Accuracy Progression (+3.13 pp)", fontsize=11, fontweight="bold",
                 color="#1F2A37", loc="left", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9.5, colors="#334155")

    for idx, (bar, val) in enumerate(zip(bars, stage_vals)):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.35,
            f"{val:.2f}%", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold",
            color=CRIMSON_HEX if idx == 2 else "#1F2A37"
        )
    plt.tight_layout()
    p2 = charts_dir / "chart_progression.png"
    plt.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)

    # 3. Comparison with Recent Studies
    studies = [
        "Jamal et al. (SVM, No XAI)",
        "Li et al. (Stacking, No XAI)",
        "Sarker et al. (RF, SHAP+DiCE)",
        "Esen et al. (GB, No XAI)",
        "Zeqo et al. (ANN, No XAI)",
        "Indirani et al. (XGB, XAI)",
        "Proposed (Tuned XGB, SHAP+LIME)",
    ]
    sota_accs = [80.21, 81.20, 81.25, 85.42, 86.10, 87.50, 89.06]
    sota_colors = [SLATE_BAR_HEX] * 6 + [CRIMSON_HEX]

    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=300)
    bars = ax.barh(studies, sota_accs, color=sota_colors, height=0.56, edgecolor="none")
    ax.set_xlim(0, 102)
    ax.set_xlabel("Accuracy (%)", fontsize=10.5, fontweight="bold", color="#1F2A37")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=10, colors="#334155")
    ax.tick_params(axis="x", labelsize=9.5, colors="#475569")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(CRIMSON_HEX)

    for idx, (bar, val) in enumerate(zip(bars, sota_accs)):
        is_top = (idx == len(sota_accs) - 1)
        ax.text(
            val + 1.2, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%", va="center", ha="left",
            fontsize=10, fontweight="bold" if is_top else "normal",
            color=CRIMSON_HEX if is_top else "#334155"
        )
    plt.tight_layout()
    p3 = charts_dir / "chart_sota.png"
    plt.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)

    return p1, p2, p3


# --- Pure python-pptx Helpers ---

def set_run(run, size_pt, bold=False, color=DARK, italic=False):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def add_rect(slide, left, top, width, height, fill_rgb, border_rgb=None, border_pt=1):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    if border_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border_rgb
        sh.line.width = Pt(border_pt)
    return sh


def add_rounded_box(slide, left, top, width, height, fill_rgb=BG_LIGHT,
                    border_rgb=BORDER_GRAY, border_pt=1.2, radius=0.04):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    if border_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = border_rgb
        sh.line.width = Pt(border_pt)
    return sh


def add_circle_badge(slide, left, top, diameter, text, fill_rgb=CRIMSON):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(left), Inches(top), Inches(diameter), Inches(diameter)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.fill.background()
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, 15, bold=True, color=WHITE)
    return sh


def add_textbox(slide, left, top, width, height, text, size_pt=16, bold=False,
                color=DARK, align=PP_ALIGN.LEFT, italic=False, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        set_run(r, size_pt, bold=bold, color=color, italic=italic)
    return tb


def add_bullets(slide, left, top, width, height, items, size_pt=17, color=DARK,
                space_after=14, bullet="• "):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22
        if isinstance(item, tuple):
            lead, body = item
            r0 = p.add_run()
            r0.text = bullet + lead + " "
            set_run(r0, size_pt, bold=True, color=CRIMSON)
            r1 = p.add_run()
            r1.text = body
            set_run(r1, size_pt, bold=False, color=color)
        else:
            r0 = p.add_run()
            r0.text = bullet + item
            set_run(r0, size_pt, bold=False, color=color)
    return tb


def add_picture_fit(slide, img_path, box_left, box_top, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio > (box_w / box_h):
        w, h = box_w, box_w / ratio
    else:
        h, w = box_h, box_h * ratio
    left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def style_table(table, col_widths, headers, rows, font_pt=13.5, highlight_row=None):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = CRIMSON
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.margin_left = tf.margin_right = Inches(0.08)
        tf.margin_top = tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        set_run(r, font_pt, bold=True, color=WHITE)
    for r_idx, row in enumerate(rows, start=1):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = SOFT_RED if is_hl else (WHITE if r_idx % 2 == 1 else BG_LIGHT)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.margin_left = tf.margin_right = Inches(0.08)
            tf.margin_top = tf.margin_bottom = Inches(0.03)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            set_run(r, font_pt, bold=is_hl, color=CRIMSON if is_hl else DARK)


def add_official_chrome(slide, logo_path, title, slide_num):
    """Strictly match ICEFronT 2026_Template.pptx header/footer bars, logo, and typography."""
    add_rect(slide, 0, 0, 13.333333, 7.5, WHITE)
    # Official top crimson bar (0.16")
    add_rect(slide, 0, 0, 13.333333, 0.16, CRIMSON)
    # Official bottom solid crimson footer bar (0.35" at top=7.15")
    add_rect(slide, 0, 7.15, 13.333333, 0.35, CRIMSON)
    # Official top-right logo (12.20, 0.21, 1.01 x 1.06)
    slide.shapes.add_picture(str(logo_path), Inches(12.20), Inches(0.21), width=Inches(0.98), height=Inches(1.03))
    # Official header title + subtle gold accent bar
    add_textbox(slide, 0.70, 0.44, 11.20, 0.62, title, size_pt=28, bold=True, color=CRIMSON)
    add_rect(slide, 0.70, 1.12, 2.60, 0.04, GOLD)
    # Official white footer text & white slide number
    add_textbox(
        slide, 0.42, 7.16, 6.20, 0.32,
        "ICEFronT 2026  |  Faculty of Engineering, MBSTU",
        size_pt=14, bold=False, color=WHITE
    )
    add_textbox(
        slide, 12.10, 7.16, 0.80, 0.32,
        str(slide_num), size_pt=14, bold=False, color=WHITE, align=PP_ALIGN.RIGHT
    )


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def main():
    root = Path(__file__).resolve().parent.parent
    logo_path = root / "presentation" / "icefront_logo.jpg"
    charts_dir = root / "presentation" / "charts"
    out_path = root / "presentation" / "ICEFronT_2026_Gallstone_XAI.pptx"
    figs = root / "paper" / "figures"

    chart_bench, chart_prog, chart_sota = generate_charts(charts_dir)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Official ICEFronT 2026 Title Slide (Exact Template Slide 1)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333333, 7.5, BG_LIGHT)
    add_rect(s1, 0, 0, 13.333333, 0.22, CRIMSON)
    add_rect(s1, 0, 6.27, 13.333333, 1.23, CRIMSON)
    # Top-left official logo matching Template Slide 1 (0.45, 0.31, 1.67 x 1.75)
    s1.shapes.add_picture(str(logo_path), Inches(0.45), Inches(0.31), width=Inches(1.62), height=Inches(1.70))

    add_textbox(s1, 2.20, 0.78, 8.93, 0.65, "ICEFronT 2026", size_pt=34, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_textbox(
        s1, 1.80, 1.45, 9.73, 0.48,
        "International Conference on Engineering and Frontier Technologies",
        size_pt=22, bold=True, color=DARK, align=PP_ALIGN.CENTER
    )
    add_textbox(s1, 4.50, 2.35, 4.33, 0.48, "Paper ID: 797", size_pt=24, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_rect(s1, 4.55, 2.95, 4.25, 0.04, GOLD)

    add_textbox(
        s1, 1.00, 3.22, 11.33, 1.05,
        "Explainable AI for Early Gallstone Prediction: A Transparent XGBoost\nApproach using Clinical and Bioimpedance Data",
        size_pt=25, bold=True, color=DARK, align=PP_ALIGN.CENTER
    )
    add_textbox(
        s1, 0.90, 4.46, 11.53, 0.72,
        "Md. Shakiazzaman, Md. Nahid Amin, Md. Mahmudul Islam, Md. Emran Biswas, MD Foysal Hossen Rabby, Sajjad Hussain\n"
        "Dept. of ECE, Hajee Mohammad Danesh Science and Technology University (HSTU), Dinajpur, Bangladesh",
        size_pt=15, color=SLATE, align=PP_ALIGN.CENTER
    )
    add_textbox(s1, 4.00, 5.40, 5.33, 0.44, "Presenter: Md. Nahid Amin", size_pt=18, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_textbox(s1, 2.50, 6.45, 8.33, 0.40, "Organized by the Faculty of Engineering, MBSTU", size_pt=19, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s1, 2.50, 6.92, 8.33, 0.34, "19–20 December 2026  •  MBSTU, Tangail-1902, Bangladesh", size_pt=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    set_notes(s1, (
        "Good morning/afternoon honorable chair and audience. I am Md. Nahid Amin from the Dept. of ECE, HSTU. "
        "Today I am presenting Paper ID 797: Explainable AI for Early Gallstone Prediction using a Transparent "
        "XGBoost Approach on Clinical and Bioimpedance Data."
    ))

    # =========================================================================
    # SLIDE 2: Presentation Outline (Clean, Simple, Official Template Chrome)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_official_chrome(s2, logo_path, "Presentation Outline", 2)
    outline = [
        ("01", "Introduction & Clinical Motivation"),
        ("02", "Problem Statement & Research Objectives"),
        ("03", "Dataset & Proposed 6-Stage Methodology"),
        ("04", "Experimental Results & Model Comparison"),
        ("05", "Explainable AI Insights (SHAP & LIME)"),
        ("06", "Conclusions, Future Work & References"),
    ]
    for idx, (num, label) in enumerate(outline):
        top = 1.65 + idx * 0.85
        add_rect(s2, 1.10, top, 0.65, 0.58, CRIMSON)
        add_textbox(s2, 1.10, top + 0.10, 0.65, 0.38, num, size_pt=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s2, 2.00, top + 0.10, 9.80, 0.42, label, size_pt=21, bold=True, color=DARK)
        if idx < 5:
            add_rect(s2, 1.10, top + 0.70, 10.80, 0.012, BORDER_GRAY)
    set_notes(s2, (
        "Our presentation covers six key sections: clinical motivation, problem statement and objectives, "
        "dataset and 6-stage methodology, experimental results, SHAP & LIME explainability, and conclusions."
    ))

    # =========================================================================
    # SLIDE 3: Introduction & Clinical Motivation (Minimal & High-Impact)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_official_chrome(s3, logo_path, "Introduction & Clinical Motivation", 3)

    stats = [
        ("10–15%", "Global Adult Prevalence"),
        ("329", "Balanced Patient Samples"),
        ("38", "Clinical & Bioimpedance Features"),
    ]
    for idx, (num, lbl) in enumerate(stats):
        left = 0.70 + idx * 4.08
        add_rounded_box(s3, left, 1.55, 3.78, 1.55, fill_rgb=SOFT_RED if idx == 0 else BG_LIGHT,
                        border_rgb=CRIMSON if idx == 0 else BORDER_GRAY, border_pt=1.3, radius=0.04)
        add_textbox(s3, left + 0.15, 1.72, 3.48, 0.65, num, size_pt=34, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
        add_textbox(s3, left + 0.15, 2.48, 3.48, 0.42, lbl, size_pt=16, bold=True, color=DARK, align=PP_ALIGN.CENTER)

    add_textbox(s3, 0.70, 3.50, 11.90, 0.45, "Why Early Non-Invasive Detection Matters", size_pt=21, bold=True, color=CRIMSON)
    add_bullets(s3, 0.75, 4.10, 11.80, 2.65, [
        ("Silent Risk:", "Cholesterol stones often remain asymptomatic until acute pain, inflammation, or biliary obstruction."),
        ("High Healthcare Cost:", "Late diagnosis leads to expensive imaging, hospitalization, and surgical cholecystectomy."),
        ("Preventive Opportunity:", "Routine lab & bioimpedance markers enable early, low-cost screening."),
    ], size_pt=18, space_after=18)
    set_notes(s3, (
        "Gallstone disease impacts 10 to 15 percent of adults globally. Because early cases are often silent, "
        "late detection causes severe biliary complications and surgical costs. Routine clinical and "
        "bioimpedance data allow early non-invasive screening."
    ))

    # =========================================================================
    # SLIDE 4: Problem Statement & Research Objectives (Concise Two-Column)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_official_chrome(s4, logo_path, "Problem Statement & Research Objectives", 4)

    add_rounded_box(s4, 0.70, 1.55, 5.75, 5.15, fill_rgb=SOFT_RED, border_rgb=CRIMSON, border_pt=1.3, radius=0.03)
    add_textbox(s4, 1.00, 1.82, 5.15, 0.45, "Problem Statement", size_pt=22, bold=True, color=CRIMSON)
    add_bullets(s4, 1.00, 2.48, 5.15, 3.90, [
        ("Basic Metrics Miss Signals:", "Age, gender, and BMI miss non-linear biochemical interactions."),
        ("Black-Box Barrier:", "High-accuracy ML models rarely explain diagnostic decisions."),
        ("Clinical Trust Gap:", "Physicians need both accuracy and interpretability for safe adoption."),
    ], size_pt=17.5, space_after=22)

    add_textbox(s4, 6.95, 1.75, 5.65, 0.45, "Research Objectives", size_pt=22, bold=True, color=CRIMSON)
    objs = [
        ("1", "XGBoost Pipeline", "Predict gallstones using clinical & bioimpedance data."),
        ("2", "10-Model Benchmark", "Compare XGBoost against 9 standard classifiers."),
        ("3", "Dual XAI (SHAP + LIME)", "Provide global & patient-specific explanations."),
        ("4", "Key Biomarkers", "Identify top clinical risk drivers for physicians."),
    ]
    for idx, (n, t, d) in enumerate(objs):
        top = 2.42 + idx * 1.06
        add_circle_badge(s4, 6.95, top + 0.04, 0.46, n, fill_rgb=CRIMSON)
        add_textbox(s4, 7.60, top, 5.00, 0.34, t, size_pt=17.5, bold=True, color=DARK)
        add_textbox(s4, 7.60, top + 0.36, 5.00, 0.48, d, size_pt=14.5, color=SLATE)
    set_notes(s4, (
        "Traditional indicators like BMI miss complex clinical interactions, while black-box ML lacks "
        "clinical trust. Our four objectives build a benchmarked XGBoost pipeline explained via SHAP and LIME."
    ))

    # =========================================================================
    # SLIDE 5: Dataset & Proposed 6-Stage Methodology (Clean Flow Only)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_official_chrome(s5, logo_path, "Dataset & Proposed 6-Stage Methodology", 5)

    stages = [
        ("1. Cleaning", "329 Samples\n38 Features\nBaseline: 85.93%"),
        ("2. Preprocessing", "IQR Capping\nCorr. > 0.90\nStandardScaler"),
        ("3. Data Split", "Stratified 80/20\n263 Train / 66 Test\nLeakage-Free"),
        ("4. Benchmark", "10 ML Models\nXGBoost #1\nAcc: 87.50%"),
        ("5. Grid Search", "XGBoost Tuning\n200 Trees, Depth 3\nAcc: 89.06%"),
        ("6. CV & XAI", "5-Fold CV\nSHAP (Global)\nLIME (Local)"),
    ]
    box_w = 1.82
    gap = 0.20
    start_x = 0.70
    top_y = 1.75
    for idx, (hdr, body) in enumerate(stages):
        x = start_x + idx * (box_w + gap)
        add_rounded_box(s5, x, top_y, box_w, 2.70, fill_rgb=SOFT_RED if idx >= 4 else BG_LIGHT,
                        border_rgb=CRIMSON, border_pt=1.3, radius=0.05)
        add_rect(s5, x, top_y, box_w, 0.62, CRIMSON)
        add_textbox(s5, x + 0.04, top_y + 0.14, box_w - 0.08, 0.36, hdr,
                    size_pt=13.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s5, x + 0.06, top_y + 0.95, box_w - 0.12, 1.50, body,
                    size_pt=13, color=DARK, align=PP_ALIGN.CENTER, line_spacing=1.40)
        if idx < 5:
            add_textbox(s5, x + box_w, top_y + 1.15, gap, 0.40, "→",
                        size_pt=16, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)

    # Single clean Dataset Highlight Bar
    add_rounded_box(s5, 0.70, 4.92, 11.93, 0.85, fill_rgb=SOFT_RED, border_rgb=CRIMSON, border_pt=1.3, radius=0.04)
    add_textbox(
        s5, 0.90, 5.14, 11.53, 0.45,
        "Dataset: 329 Patients (Ankara VM Medical Park)  •  161 Gallstone (49.5%) vs. 168 Non-Gallstone (50.5%)  •  38 Features",
        size_pt=15.5, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER
    )
    add_textbox(
        s5, 0.70, 6.02, 11.93, 0.55,
        "All preprocessing steps (IQR bounds, correlation drop, StandardScaler) are fitted strictly on training data to prevent leakage.",
        size_pt=15, italic=True, color=SLATE, align=PP_ALIGN.CENTER
    )
    set_notes(s5, (
        "Our methodology follows six clean stages on 329 balanced patients: data cleaning (baseline 85.93%), "
        "leakage-free preprocessing, stratified 80/20 split, benchmarking 10 classifiers (XGBoost #1 at 87.50%), "
        "Grid Search tuning (89.06%), and 5-fold CV with SHAP and LIME."
    ))

    # =========================================================================
    # SLIDE 6: 10-Model Benchmark (Chart + 3 Crisp Callouts — No Duplicate Table)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_official_chrome(s6, logo_path, "Experimental Results: 10-Model Benchmark", 6)

    add_picture_fit(s6, chart_bench, 0.65, 1.48, 8.10, 5.20)

    highlights = [
        ("87.50%", "XGBoost Ranked #1", "Led all 10 models across Accuracy, Precision, Recall & F1."),
        ("+1.57 pp", "Preprocessing Gain", "Lifted XGBoost from 85.93% baseline to 87.50%."),
        ("Top 3", "XGB • LR • SGD", "LR (85.94%) & SGD (82.81%) trailed XGBoost."),
    ]
    for idx, (big, title_t, sub_t) in enumerate(highlights):
        top = 1.60 + idx * 1.72
        add_rounded_box(s6, 9.00, top, 3.63, 1.50, fill_rgb=SOFT_RED if idx == 0 else BG_LIGHT,
                        border_rgb=CRIMSON if idx == 0 else BORDER_GRAY, border_pt=1.3, radius=0.04)
        add_textbox(s6, 9.20, top + 0.12, 3.23, 0.48, big, size_pt=24, bold=True, color=CRIMSON)
        add_textbox(s6, 9.20, top + 0.62, 3.23, 0.30, title_t, size_pt=14.5, bold=True, color=DARK)
        add_textbox(s6, 9.20, top + 0.94, 3.23, 0.45, sub_t, size_pt=12.5, color=SLATE)
    set_notes(s6, (
        "Across 10 classifiers after preprocessing, XGBoost ranked first at 87.50% across every metric, "
        "beating Logistic Regression (85.94%) and SGD (82.81%), making it our clear choice for tuning."
    ))

    # =========================================================================
    # SLIDE 7: Hyperparameter Tuning & Final XGBoost Performance
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_official_chrome(s7, logo_path, "Hyperparameter Tuning & Final XGBoost Performance", 7)

    add_textbox(s7, 0.70, 1.40, 5.90, 0.38, "Grid Search Optimal Parameters", size_pt=18, bold=True, color=CRIMSON)
    t_hp = s7.shapes.add_table(6, 3, Inches(0.70), Inches(1.86), Inches(5.90), Inches(2.90))
    style_table(
        t_hp.table,
        [1.95, 2.75, 1.20],
        ["Hyperparameter", "Search Space", "Optimal"],
        [
            ["n_estimators", "[100, 150, 200, 250]", "200"],
            ["max_depth", "[3, 4, 5, 6]", "3"],
            ["learning_rate", "[0.01, 0.1, 0.2, 0.3]", "0.2"],
            ["subsample", "[0.6, 0.8, 1.0]", "0.8"],
            ["colsample_bytree", "[0.6, 0.8, 1.0]", "1.0"],
        ],
        font_pt=13
    )

    add_picture_fit(s7, chart_prog, 6.90, 1.42, 5.73, 3.40)

    # 4 Clean Final Metric Cards spanning full bottom cleanly
    kpis = [
        ("89.06%", "Accuracy", "Highest among all tested models"),
        ("87.88%", "Precision", "Low false-alarm rate"),
        ("90.63%", "Recall (Sensitivity)", "Minimizes missed gallstone cases"),
        ("89.23%", "F1-Score", "Balanced clinical performance"),
    ]
    for idx, (val, lbl, sub) in enumerate(kpis):
        left = 0.70 + idx * 3.04
        is_key = idx in (0, 2)
        add_rounded_box(s7, left, 5.05, 2.82, 1.75, fill_rgb=SOFT_RED if is_key else BG_LIGHT,
                        border_rgb=CRIMSON if is_key else BORDER_GRAY, border_pt=1.3, radius=0.04)
        add_textbox(s7, left + 0.10, 5.22, 2.62, 0.56, val, size_pt=28, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
        add_textbox(s7, left + 0.10, 5.84, 2.62, 0.34, lbl, size_pt=15, bold=True, color=DARK, align=PP_ALIGN.CENTER)
        add_textbox(s7, left + 0.10, 6.20, 2.62, 0.42, sub, size_pt=12, color=SLATE, align=PP_ALIGN.CENTER)
    set_notes(s7, (
        "Grid Search tuning with 5-fold CV lifted XGBoost from 85.93% to 89.06% accuracy, 87.88% precision, "
        "90.63% recall, and 89.23% F1-score. Shallow trees (max_depth=3) and 80% subsampling prevent overfitting, "
        "and 90.63% recall is critical clinically so gallstone patients are rarely missed."
    ))

    # =========================================================================
    # SLIDE 8: Comparison with Recent Studies (Single Clean Visual Chart)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_official_chrome(s8, logo_path, "Comparison with Recent Tabular Studies", 8)

    add_picture_fit(s8, chart_sota, 0.70, 1.48, 11.93, 4.45)

    add_rounded_box(s8, 0.70, 6.08, 11.93, 0.78, fill_rgb=SOFT_RED, border_rgb=CRIMSON, border_pt=1.2, radius=0.04)
    add_textbox(
        s8, 0.90, 6.26, 11.53, 0.44,
        "Key Result: Highest accuracy (89.06%) among 6 recent tabular studies while integrating both global (SHAP) and local (LIME) XAI.",
        size_pt=15.5, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER
    )
    set_notes(s8, (
        "Compared against six recent tabular gallstone studies ranging from 80.21% to 87.50%, "
        "our tuned XGBoost achieves the top accuracy of 89.06% while offering dual SHAP and LIME transparency."
    ))

    # =========================================================================
    # SLIDE 9: Explainable AI Insights — Global (SHAP) & Local (LIME)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_official_chrome(s9, logo_path, "Explainable AI Insights: SHAP & LIME", 9)

    add_rounded_box(s9, 0.70, 1.45, 5.82, 5.38, fill_rgb=WHITE, border_rgb=CRIMSON, border_pt=1.2, radius=0.03)
    add_textbox(s9, 0.90, 1.56, 5.42, 0.36, "Global Biomarker Ranking (SHAP)",
                size_pt=17, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_picture_fit(s9, figs / "SHAP_summary_plot.png", 0.90, 1.98, 5.42, 4.05)
    add_textbox(s9, 0.90, 6.12, 5.42, 0.56, "Top Drivers: C-Reactive Protein (#1), Vitamin D & VFA.",
                size_pt=14, bold=True, color=DARK, align=PP_ALIGN.CENTER)

    add_rounded_box(s9, 6.80, 1.45, 5.82, 5.38, fill_rgb=WHITE, border_rgb=CRIMSON, border_pt=1.2, radius=0.03)
    add_textbox(s9, 7.00, 1.56, 5.42, 0.36, "Patient-Level Rationale (LIME)",
                size_pt=17, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_picture_fit(s9, figs / "LIME.png", 7.00, 1.98, 5.42, 4.05)
    add_textbox(s9, 7.00, 6.12, 5.42, 0.56, "Sample Case (P = 0.99 No GD): Driven by CRP & Vitamin D.",
                size_pt=14, bold=True, color=DARK, align=PP_ALIGN.CENTER)
    set_notes(s9, (
        "SHAP on the left ranks C-Reactive Protein as the #1 global risk driver, followed by Vitamin D "
        "and Visceral Fat Area. LIME on the right explains a single patient's 99% No-Gallstone prediction."
    ))

    # =========================================================================
    # SLIDE 10: Conclusions & Future Work
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_official_chrome(s10, logo_path, "Conclusions & Future Work", 10)

    add_textbox(s10, 0.75, 1.65, 5.50, 0.45, "Key Conclusions", size_pt=22, bold=True, color=CRIMSON)
    add_bullets(s10, 0.75, 2.35, 5.55, 4.10, [
        ("High Performance:", "Tuned XGBoost reached 89.06% accuracy and 90.63% recall."),
        ("Dual Transparency:", "SHAP (global) & LIME (local) explain predictions clearly."),
        ("Clinical Utility:", "Unites high accuracy with bedside physician trust."),
    ], size_pt=18, space_after=24)

    add_rect(s10, 6.64, 1.70, 0.025, 4.65, GOLD)

    add_textbox(s10, 7.00, 1.65, 5.60, 0.45, "Future Work", size_pt=22, bold=True, color=CRIMSON)
    add_bullets(s10, 7.00, 2.35, 5.60, 4.10, [
        ("Multi-Center Validation:", "Test across larger, diverse hospital cohorts."),
        ("Broader XAI Audit:", "Validate LIME consistency across more patients."),
        ("Real-Time Trials:", "Evaluate live outpatient workflow & privacy compliance."),
    ], size_pt=18, space_after=24)
    set_notes(s10, (
        "In summary, our interpretable XGBoost achieves 89.06% accuracy and 90.63% recall with SHAP "
        "and LIME. Future work focuses on multi-center validation, broader XAI audits, and live clinical trials."
    ))

    # =========================================================================
    # SLIDE 11: References
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_official_chrome(s11, logo_path, "References", 11)
    refs = [
        "[1] L. A. Peery et al., \"Global Epidemiology of Gallstones in the 21st Century,\" Clin. Gastroenterol. Hepatol., 2024.",
        "[2] P. Portincasa et al., \"Gallstone Disease: Epidemiology, Pathogenesis, and Management,\" J. Gastroenterol. Hepatol., 2006.",
        "[3] W. N. Price, \"The Black Box in the Clinic: Algorithmic Transparency in Medical AI,\" Am. J. Bioethics, 2018.",
        "[4] M. A. Ahmad et al., \"Making AI Explainable in Healthcare: Challenges and Opportunities,\" IEEE Trans. AI, 2023.",
        "[5] E. Tjoa & C. Guan, \"A Survey on Explainable AI (XAI): Toward Medical XAI,\" IEEE TNNLS, 2021.",
        "[6] T. Chen & C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" ACM SIGKDD, 2016.",
        "[7] I. Esen et al., \"Early Prediction of Gallstone Disease with ML from Bioimpedance and Lab Data,\" Medicine, 2024.",
        "[8] P. Sarker et al., \"Gallstone Classification Using RF Optimized by Sand Cat Swarm with SHAP & DiCE,\" Sensors, 2025.",
        "[9] A. Zeqo & E. Naka, \"A Metaheuristic and ML Algorithm for Predicting Gallstone Disease,\" IEEE, 2024.",
        "[10] M. Indirani & R. Mahaveerakannan, \"Gallstone Prediction Through Ensemble Learning,\" IJISAE, 2025.",
    ]
    add_bullets(s11, 0.70, 1.48, 11.93, 5.40, refs, size_pt=13.5, space_after=9, bullet="")
    set_notes(s11, "These are the key clinical, explainable AI, and benchmark references supporting this study.")

    # =========================================================================
    # SLIDE 12: Official ICEFronT 2026 Thank You Slide (Exact Template Slide 4)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_rect(s12, 0, 0, 13.333333, 7.5, WHITE)
    add_rect(s12, 0, 0, 13.333333, 0.16, CRIMSON)
    add_rect(s12, 0, 7.15, 13.333333, 0.35, CRIMSON)
    s12.shapes.add_picture(str(logo_path), Inches(12.20), Inches(0.21), width=Inches(0.98), height=Inches(1.03))

    add_textbox(s12, 2.50, 1.75, 8.33, 0.95, "Thank You", size_pt=46, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)
    add_textbox(s12, 2.50, 3.55, 8.33, 0.58, "Questions & Discussions", size_pt=28, color=DARK, align=PP_ALIGN.CENTER)
    add_rect(s12, 4.25, 4.30, 4.83, 0.05, GOLD)
    add_textbox(s12, 2.50, 4.62, 8.33, 0.48, "Md. Nahid Amin  |  nahidamin266@gmail.com", size_pt=20, color=SLATE, align=PP_ALIGN.CENTER)
    add_textbox(s12, 2.50, 5.38, 8.33, 0.48, "Paper ID: 797", size_pt=22, bold=True, color=CRIMSON, align=PP_ALIGN.CENTER)

    add_textbox(s12, 0.42, 7.16, 6.20, 0.32, "ICEFronT 2026  |  Faculty of Engineering, MBSTU", size_pt=14, color=WHITE)
    add_textbox(s12, 12.10, 7.16, 0.80, 0.32, "12", size_pt=14, color=WHITE, align=PP_ALIGN.RIGHT)
    set_notes(s12, "Thank you for your attention. I am now happy to take any questions.")

    prs.save(str(out_path))
    print(f"Successfully built official-template 12-slide presentation: {out_path}")

    from pptx_to_pdf import render_pptx_to_pdf
    pdf_path = out_path.with_suffix(".pdf")
    render_pptx_to_pdf(out_path, pdf_path)


if __name__ == "__main__":
    main()
