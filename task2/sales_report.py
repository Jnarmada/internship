"""
sales_report.py
---------------
Reads sales data from a CSV file, analyzes it, and generates
a formatted PDF report using ReportLab.

Usage:
    python sales_report.py                        # uses default sales_data.csv
    python sales_report.py my_data.csv            # custom input file
    python sales_report.py my_data.csv report.pdf # custom input + output
"""

import csv
import sys
import os
from datetime import datetime
from collections import defaultdict

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak
)


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_csv(filepath: str) -> list[dict]:
    """Read CSV into a list of row-dicts with type coercion."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    rows = []
    with open(filepath, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader, start=2):          # row 1 = header
            try:
                row["Units_Sold"] = int(row["Units_Sold"])
                row["Unit_Price"] = float(row["Unit_Price"])
                row["Revenue"]    = row["Units_Sold"] * row["Unit_Price"]
                row["Date"]       = datetime.strptime(row["Date"], "%Y-%m-%d")
                rows.append(row)
            except (ValueError, KeyError) as e:
                print(f"  ⚠  Skipping row {i}: {e}")
    return rows


# ─────────────────────────────────────────────
# 2. ANALYSIS
# ─────────────────────────────────────────────

def analyze(rows: list[dict]) -> dict:
    """Derive summary statistics from the loaded rows."""

    total_revenue   = sum(r["Revenue"]    for r in rows)
    total_units     = sum(r["Units_Sold"] for r in rows)
    num_transactions = len(rows)
    avg_order_value = total_revenue / num_transactions if num_transactions else 0

    # ── by product ──────────────────────────────────────────────────────────
    product_rev   = defaultdict(float)
    product_units = defaultdict(int)
    for r in rows:
        product_rev[r["Product"]]   += r["Revenue"]
        product_units[r["Product"]] += r["Units_Sold"]

    top_products = sorted(product_rev.items(), key=lambda x: x[1], reverse=True)

    # ── by category ─────────────────────────────────────────────────────────
    category_rev = defaultdict(float)
    for r in rows:
        category_rev[r["Category"]] += r["Revenue"]

    # ── by region ───────────────────────────────────────────────────────────
    region_rev = defaultdict(float)
    for r in rows:
        region_rev[r["Region"]] += r["Revenue"]

    top_regions = sorted(region_rev.items(), key=lambda x: x[1], reverse=True)

    # ── by salesperson ──────────────────────────────────────────────────────
    sales_rev   = defaultdict(float)
    sales_units = defaultdict(int)
    for r in rows:
        sales_rev[r["Salesperson"]]   += r["Revenue"]
        sales_units[r["Salesperson"]] += r["Units_Sold"]

    top_salespeople = sorted(sales_rev.items(), key=lambda x: x[1], reverse=True)

    # ── monthly trend ───────────────────────────────────────────────────────
    monthly_rev = defaultdict(float)
    for r in rows:
        key = r["Date"].strftime("%b %Y")
        monthly_rev[key] += r["Revenue"]

    # Sort months chronologically
    monthly_sorted = sorted(
        monthly_rev.items(),
        key=lambda x: datetime.strptime(x[0], "%b %Y")
    )

    # ── date range ──────────────────────────────────────────────────────────
    dates = [r["Date"] for r in rows]

    return {
        "total_revenue":      total_revenue,
        "total_units":        total_units,
        "num_transactions":   num_transactions,
        "avg_order_value":    avg_order_value,
        "top_products":       top_products,
        "product_units":      product_units,
        "category_rev":       dict(category_rev),
        "top_regions":        top_regions,
        "top_salespeople":    top_salespeople,
        "monthly_trend":      monthly_sorted,
        "date_from":          min(dates).strftime("%d %b %Y"),
        "date_to":            max(dates).strftime("%d %b %Y"),
    }


# ─────────────────────────────────────────────
# 3. PDF REPORT
# ─────────────────────────────────────────────

BRAND_BLUE  = colors.HexColor("#1A3C6E")
BRAND_TEAL  = colors.HexColor("#0D9488")
LIGHT_GRAY  = colors.HexColor("#F3F4F6")
MID_GRAY    = colors.HexColor("#9CA3AF")
WHITE       = colors.white
BLACK       = colors.HexColor("#111827")


def _styles():
    base = getSampleStyleSheet()

    custom = {
        "ReportTitle": ParagraphStyle(
            "ReportTitle", parent=base["Title"],
            fontSize=26, textColor=WHITE,
            spaceAfter=4, alignment=TA_LEFT,
            fontName="Helvetica-Bold"
        ),
        "ReportSubtitle": ParagraphStyle(
            "ReportSubtitle", parent=base["Normal"],
            fontSize=11, textColor=colors.HexColor("#CBD5E1"),
            spaceAfter=0, alignment=TA_LEFT,
            fontName="Helvetica"
        ),
        "SectionHeader": ParagraphStyle(
            "SectionHeader", parent=base["Heading1"],
            fontSize=13, textColor=BRAND_BLUE,
            spaceBefore=14, spaceAfter=6,
            fontName="Helvetica-Bold",
            borderPad=(0, 0, 2, 0)
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["Normal"],
            fontSize=9.5, textColor=BLACK,
            leading=14, spaceAfter=4,
            fontName="Helvetica"
        ),
        "Insight": ParagraphStyle(
            "Insight", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#374151"),
            leading=13, leftIndent=10, spaceAfter=3,
            fontName="Helvetica-Oblique"
        ),
        "Footer": ParagraphStyle(
            "Footer", parent=base["Normal"],
            fontSize=8, textColor=MID_GRAY,
            alignment=TA_CENTER, fontName="Helvetica"
        ),
    }
    return custom


def _kpi_table(stats: dict, styles: dict):
    """Four KPI cards in a single row."""
    def card(label, value):
        return [
            Paragraph(f'<font color="#0D9488"><b>{value}</b></font>', ParagraphStyle(
                "KV", fontSize=18, fontName="Helvetica-Bold",
                alignment=TA_CENTER, textColor=BRAND_TEAL
            )),
            Paragraph(label, ParagraphStyle(
                "KL", fontSize=8, fontName="Helvetica",
                alignment=TA_CENTER, textColor=MID_GRAY
            )),
        ]

    data = [[
        card("Total Revenue",     f"${stats['total_revenue']:,.0f}"),
        card("Units Sold",        f"{stats['total_units']:,}"),
        card("Transactions",      f"{stats['num_transactions']:,}"),
        card("Avg Order Value",   f"${stats['avg_order_value']:,.2f}"),
    ]]

    col_w = (letter[0] - 1.4 * inch) / 4
    tbl = Table(data, colWidths=[col_w] * 4, rowHeights=[55])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, -1), LIGHT_GRAY),
        ("BOX",         (0, 0), (-1, -1), 1, colors.HexColor("#E5E7EB")),
        ("INNERGRID",   (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",  (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING",(0,0), (-1, -1), 8),
        ("ROUNDEDCORNERS", [4]),
    ]))
    return tbl


def _product_table(stats: dict, styles: dict):
    header = ["Product", "Revenue", "Units Sold", "Avg Unit Rev", "% of Total"]
    rows = [header]
    for prod, rev in stats["top_products"]:
        units   = stats["product_units"][prod]
        avg_u   = rev / units if units else 0
        pct     = rev / stats["total_revenue"] * 100
        rows.append([
            prod,
            f"${rev:,.2f}",
            f"{units:,}",
            f"${avg_u:,.2f}",
            f"{pct:.1f}%",
        ])

    col_widths = [1.7*inch, 1.1*inch, 1.1*inch, 1.15*inch, 1.0*inch]
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  BRAND_BLUE),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("ALIGN",        (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN",        (0, 0), (0, -1),  "LEFT"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _regional_table(stats: dict, styles: dict):
    header = ["Region", "Revenue", "% of Total"]
    rows   = [header]
    for region, rev in stats["top_regions"]:
        pct = rev / stats["total_revenue"] * 100
        rows.append([region, f"${rev:,.2f}", f"{pct:.1f}%"])

    col_widths = [1.8*inch, 1.4*inch, 1.1*inch]
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  BRAND_TEAL),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("ALIGN",        (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN",        (0, 0), (0, -1),  "LEFT"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _sales_team_table(stats: dict, styles: dict):
    header = ["Salesperson", "Revenue", "Units Sold", "% of Total"]
    rows   = [header]
    for sp, rev in stats["top_salespeople"]:
        units = sum(
            r["Units_Sold"] for r in []   # placeholder; recalc below
        )
        pct = rev / stats["total_revenue"] * 100
        rows.append([sp, f"${rev:,.2f}", "—", f"{pct:.1f}%"])

    col_widths = [1.7*inch, 1.3*inch, 1.1*inch, 1.1*inch]
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  colors.HexColor("#4B5563")),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  WHITE),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_GRAY]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("ALIGN",        (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN",        (0, 0), (0, -1),  "LEFT"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def _monthly_bar_table(stats: dict, styles: dict):
    """ASCII-style bar chart rendered as a ReportLab table."""
    max_rev = max(v for _, v in stats["monthly_trend"]) if stats["monthly_trend"] else 1
    BAR_WIDTH = 200   # points
    rows = []
    for month, rev in stats["monthly_trend"]:
        bar_len = int((rev / max_rev) * BAR_WIDTH)
        bar_svg = f'<font color="#0D9488">{"█" * (bar_len // 8)}</font>'
        rows.append([
            Paragraph(month, ParagraphStyle("ml", fontSize=8.5, fontName="Helvetica")),
            Paragraph(bar_svg, ParagraphStyle("mb", fontSize=7, fontName="Helvetica")),
            Paragraph(f"${rev:,.0f}", ParagraphStyle(
                "mv", fontSize=8.5, fontName="Helvetica-Bold",
                alignment=TA_RIGHT)),
        ])

    tbl = Table(rows, colWidths=[0.85*inch, 3.6*inch, 1.0*inch])
    tbl.setStyle(TableStyle([
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LINEBELOW",    (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
    ]))
    return tbl


def _header_banner(canvas_obj, doc):
    """Blue banner drawn on every page."""
    canvas_obj.saveState()
    # Top banner
    canvas_obj.setFillColor(BRAND_BLUE)
    canvas_obj.rect(0, letter[1] - 0.45*inch, letter[0], 0.45*inch, fill=1, stroke=0)
    # Teal accent stripe
    canvas_obj.setFillColor(BRAND_TEAL)
    canvas_obj.rect(0, letter[1] - 0.5*inch, letter[0], 0.05*inch, fill=1, stroke=0)
    # Footer line
    canvas_obj.setFillColor(BRAND_BLUE)
    canvas_obj.rect(0, 0, letter[0], 0.35*inch, fill=1, stroke=0)
    canvas_obj.setFillColor(WHITE)
    canvas_obj.setFont("Helvetica", 7.5)
    canvas_obj.drawString(0.7*inch, 0.12*inch,
        f"Sales Analytics Report  •  Generated {datetime.now().strftime('%d %b %Y %H:%M')}")
    canvas_obj.drawRightString(letter[0] - 0.7*inch, 0.12*inch,
        f"Page {doc.page}")
    canvas_obj.restoreState()


def build_pdf(stats: dict, output_path: str, source_file: str):
    """Assemble all sections and write the PDF."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=0.7*inch, rightMargin=0.7*inch,
        topMargin=0.75*inch, bottomMargin=0.6*inch,
        title="Sales Analytics Report",
        author="sales_report.py",
    )

    styles = _styles()
    story  = []

    # ── Cover banner content (drawn by _header_banner; add space below it) ─
    story.append(Spacer(1, 0.15*inch))

    # Inline title block (white text on blue bg via a 1-cell table)
    title_data = [[
        Paragraph("Sales Analytics Report", styles["ReportTitle"]),
    ]]
    title_tbl = Table(title_data, colWidths=[letter[0] - 1.4*inch])
    title_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), BRAND_BLUE),
        ("TOPPADDING",    (0,0), (-1,-1), 14),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 14),
    ]))
    story.append(title_tbl)

    meta_data = [[
        Paragraph(
            f"Period: {stats['date_from']} – {stats['date_to']}  &nbsp;|&nbsp;  "
            f"Source: {os.path.basename(source_file)}  &nbsp;|&nbsp;  "
            f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}",
            ParagraphStyle("meta", fontSize=8.5, textColor=MID_GRAY,
                           fontName="Helvetica", alignment=TA_LEFT)
        )
    ]]
    meta_tbl = Table(meta_data, colWidths=[letter[0] - 1.4*inch])
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#EFF6FF")),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 14),
        ("BOX", (0,0), (-1,-1), 0.5, colors.HexColor("#BFDBFE")),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 16))

    # ── Section 1: KPI summary ──────────────────────────────────────────────
    story.append(Paragraph("Executive Summary", styles["SectionHeader"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE,
                             spaceAfter=8))
    story.append(_kpi_table(stats, styles))
    story.append(Spacer(1, 10))

    # Category split
    cat_lines = "  |  ".join(
        f"<b>{cat}</b>: ${rev:,.0f} ({rev/stats['total_revenue']*100:.1f}%)"
        for cat, rev in sorted(stats["category_rev"].items(),
                               key=lambda x: x[1], reverse=True)
    )
    story.append(Paragraph(f"Category split — {cat_lines}", styles["Body"]))
    story.append(Spacer(1, 14))

    # ── Section 2: Product Performance ─────────────────────────────────────
    story.append(Paragraph("Product Performance", styles["SectionHeader"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE,
                             spaceAfter=8))
    story.append(_product_table(stats, styles))

    top_prod, top_rev = stats["top_products"][0]
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"&#9656; <b>{top_prod}</b> leads revenue at <b>${top_rev:,.0f}</b> "
        f"({top_rev/stats['total_revenue']*100:.1f}% of total).",
        styles["Insight"]
    ))
    story.append(Spacer(1, 14))

    # ── Section 3: Monthly Trend ────────────────────────────────────────────
    story.append(Paragraph("Monthly Revenue Trend", styles["SectionHeader"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE,
                             spaceAfter=8))
    story.append(_monthly_bar_table(stats, styles))
    story.append(Spacer(1, 14))

    # ── Section 4: Regional Analysis ───────────────────────────────────────
    story.append(Paragraph("Regional Analysis", styles["SectionHeader"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE,
                             spaceAfter=8))
    story.append(_regional_table(stats, styles))
    story.append(Spacer(1, 6))
    top_region, tr_rev = stats["top_regions"][0]
    story.append(Paragraph(
        f"&#9656; <b>{top_region}</b> is the top-performing region with "
        f"<b>${tr_rev:,.0f}</b> in revenue.",
        styles["Insight"]
    ))
    story.append(Spacer(1, 14))

    # ── Section 5: Sales Team ───────────────────────────────────────────────
    story.append(Paragraph("Sales Team Performance", styles["SectionHeader"]))
    story.append(HRFlowable(width="100%", thickness=1, color=BRAND_BLUE,
                             spaceAfter=8))
    story.append(_sales_team_table(stats, styles))
    story.append(Spacer(1, 6))
    top_sp, sp_rev = stats["top_salespeople"][0]
    story.append(Paragraph(
        f"&#9656; <b>{top_sp}</b> is the top earner with "
        f"<b>${sp_rev:,.0f}</b> in closed revenue.",
        styles["Insight"]
    ))

    # ── Build ───────────────────────────────────────────────────────────────
    doc.build(story, onFirstPage=_header_banner, onLaterPages=_header_banner)
    print(f"\n  ✅  Report saved to: {output_path}\n")


# ─────────────────────────────────────────────
# 4. ENTRY POINT
# ─────────────────────────────────────────────

def main():
    input_file  = sys.argv[1] if len(sys.argv) > 1 else "sales_data.csv"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "sales_report.pdf"

    print(f"\n  📂  Loading data from : {input_file}")
    rows  = load_csv(input_file)
    print(f"      {len(rows)} valid rows loaded.")

    print("  🔍  Analysing …")
    stats = analyze(rows)

    print("  📄  Building PDF report …")
    build_pdf(stats, output_file, input_file)


if __name__ == "__main__":
    main()
