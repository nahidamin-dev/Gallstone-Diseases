"""Render a python-pptx presentation into a 16:9 multi-page PDF for quick visual review."""

import io
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Ellipse
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, MSO_SHAPE
from pptx.enum.text import PP_ALIGN


def rgb_to_hex(rgb):
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def get_fill_color(shape):
    try:
        if shape.fill.type == 1:
            return rgb_to_hex(shape.fill.fore_color.rgb)
    except Exception:
        pass
    return None


def get_line_color(shape):
    try:
        if shape.line.fill.type == 1:
            return rgb_to_hex(shape.line.color.rgb), (shape.line.width.pt if shape.line.width else 1.0)
    except Exception:
        pass
    return None, 0.0


def render_pptx_to_pdf(pptx_path: Path, pdf_path: Path):
    prs = Presentation(str(pptx_path))
    sw = prs.slide_width.inches
    sh = prs.slide_height.inches

    with PdfPages(str(pdf_path)) as pdf:
        for slide in prs.slides:
            fig = plt.figure(figsize=(sw, sh), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, sw)
            ax.set_ylim(sh, 0)  # Top-down coordinate system matching PowerPoint
            ax.axis("off")

            for shape in slide.shapes:
                left = shape.left.inches
                top = shape.top.inches
                w = shape.width.inches
                h = shape.height.inches

                # 1. Picture shapes
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    im = Image.open(io.BytesIO(shape.image.blob))
                    ax.imshow(im, extent=(left, left + w, top + h, top), aspect="auto", zorder=3)
                    continue

                # 2. Table shapes
                if shape.has_table:
                    tbl = shape.table
                    col_ws = [c.width.inches for c in tbl.columns]
                    # Scale col_ws to match shape width
                    scale_w = w / sum(col_ws) if sum(col_ws) > 0 else 1.0
                    col_ws = [cw * scale_w for cw in col_ws]
                    n_rows = len(tbl.rows)
                    row_h = h / n_rows

                    y_cur = top
                    for r_idx, row in enumerate(tbl.rows):
                        x_cur = left
                        for c_idx, cell in enumerate(row.cells):
                            cw = col_ws[c_idx]
                            bg = get_fill_color(cell) or "#FFFFFF"
                            rect = Rectangle((x_cur, y_cur), cw, row_h,
                                             facecolor=bg, edgecolor="#E2E8F0", linewidth=0.7, zorder=2)
                            ax.add_patch(rect)
                            # Text inside cell
                            p = cell.text_frame.paragraphs[0]
                            txt = p.text
                            run = p.runs[0] if p.runs else None
                            fsize = (run.font.size.pt if run and run.font.size else 11) * 0.92
                            fbold = "bold" if (run and run.font.bold) else "normal"
                            fcol = "#1F2A37"
                            try:
                                if run and run.font.color and run.font.color.type == 1:
                                    fcol = rgb_to_hex(run.font.color.rgb)
                            except Exception:
                                pass
                            ha = "center" if p.alignment == PP_ALIGN.CENTER else ("right" if p.alignment == PP_ALIGN.RIGHT else "left")
                            tx = x_cur + cw / 2 if ha == "center" else (x_cur + cw - 0.08 if ha == "right" else x_cur + 0.08)
                            ax.text(tx, y_cur + row_h / 2, txt, fontsize=fsize, fontweight=fbold,
                                    color=fcol, ha=ha, va="center", fontfamily="serif", zorder=4)
                            x_cur += cw
                        y_cur += row_h
                    continue

                # 3. AutoShapes (rectangles, rounded boxes, ovals)
                if shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                    bg = get_fill_color(shape)
                    ec, lw = get_line_color(shape)
                    if shape.auto_shape_type == MSO_SHAPE.OVAL:
                        patch = Ellipse((left + w / 2, top + h / 2), w, h,
                                        facecolor=bg or "none", edgecolor=ec or "none",
                                        linewidth=lw, zorder=2)
                    elif shape.auto_shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
                        patch = FancyBboxPatch((left, top), w, h,
                                               boxstyle="round,pad=0,rounding_size=0.08",
                                               facecolor=bg or "none", edgecolor=ec or "none",
                                               linewidth=lw, zorder=2)
                    else:
                        patch = Rectangle((left, top), w, h,
                                          facecolor=bg or "none", edgecolor=ec or "none",
                                          linewidth=lw, zorder=2)
                    ax.add_patch(patch)

                # 4. Text inside TextBoxes or AutoShapes
                if shape.has_text_frame and shape.text_frame.text.strip():
                    tf = shape.text_frame
                    y_cursor = top + 0.06
                    if shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE and shape.auto_shape_type == MSO_SHAPE.OVAL:
                        p = tf.paragraphs[0]
                        run = p.runs[0] if p.runs else None
                        fsize = (run.font.size.pt if run and run.font.size else 14) * 0.95
                        fcol = "#FFFFFF"
                        try:
                            if run and run.font.color and run.font.color.type == 1:
                                fcol = rgb_to_hex(run.font.color.rgb)
                        except Exception:
                            pass
                        ax.text(left + w / 2, top + h / 2, p.text, fontsize=fsize, fontweight="bold",
                                color=fcol, ha="center", va="center", fontfamily="serif", zorder=5)
                        continue

                    for p in tf.paragraphs:
                        full_text = p.text
                        if not full_text.strip():
                            y_cursor += 0.14
                            continue
                        run0 = p.runs[0] if p.runs else None
                        fsize = (run0.font.size.pt if run0 and run0.font.size else 14) * 0.92
                        fbold = "bold" if (run0 and run0.font.bold) else "normal"
                        fitalic = "italic" if (run0 and run0.font.italic) else "normal"
                        fcol = "#1F2A37"
                        try:
                            if run0 and run0.font.color and run0.font.color.type == 1:
                                fcol = rgb_to_hex(run0.font.color.rgb)
                        except Exception:
                            pass

                        # Estimate wrap characters from box width and font size
                        chars_per_line = max(12, int((w - 0.10) * 72 / (fsize * 0.52)))
                        wrapped_lines = textwrap.wrap(full_text, width=chars_per_line) or [full_text]

                        ha = "center" if p.alignment == PP_ALIGN.CENTER else ("right" if p.alignment == PP_ALIGN.RIGHT else "left")
                        tx = left + w / 2 if ha == "center" else (left + w - 0.05 if ha == "right" else left + 0.05)

                        line_step = (fsize / 72.0) * 1.32
                        for wline in wrapped_lines:
                            ax.text(tx, y_cursor, wline, fontsize=fsize, fontweight=fbold,
                                    fontstyle=fitalic, color=fcol, ha=ha, va="top",
                                    fontfamily="serif", zorder=5)
                            y_cursor += line_step
                        space_after = (p.space_after.pt / 72.0) if p.space_after else 0.06
                        y_cursor += space_after * 0.85

            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"Rendered PDF preview ({len(prs.slides)} pages): {pdf_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    render_pptx_to_pdf(
        root / "presentation" / "ICEFronT_2026_Gallstone_XAI.pptx",
        root / "presentation" / "ICEFronT_2026_Gallstone_XAI.pdf",
    )
