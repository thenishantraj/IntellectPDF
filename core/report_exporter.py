"""
Executive PDF & Chat Markdown Report Exporters for IntellectPDF.
"""

import io
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_pdf_report(
    doc_summary_name: str,
    stats: Dict[str, Any],
    analytics_data: Dict[str, Any],
    agent_outputs: Dict[str, str],
) -> bytes:
    """Compile an executive PDF briefing using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=40, bottomMargin=36
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E293B"), spaceAfter=6
    )
    sub_style = ParagraphStyle(
        "ReportSub", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#475569"), spaceAfter=14
    )
    h2_style = ParagraphStyle(
        "ReportH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#2563EB"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "ReportBody", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#0F172A"), spaceAfter=8
    )

    story: List[Any] = [
        Paragraph("IntellectPDF — Executive Document Intelligence Report", title_style),
        Paragraph(f"Corpus: {doc_summary_name}", sub_style),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1")),
        Spacer(1, 10),
    ]

    summary_rows = [
        ["Metric", "Value"],
        ["Indexed Files", str(stats.get("doc_count", 0))],
        ["Pages / Sheets", str(stats.get("total_pages", 0))],
        ["Extracted Words", f"{stats.get('total_tokens', 0):,}"],
        ["Vector Chunks", str(stats.get('total_chunks', 0))],
    ]
    tbl = Table(summary_rows, colWidths=[180, 320])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([tbl, Spacer(1, 12)])

    if analytics_data and analytics_data.get("summary"):
        story.append(Paragraph("Executive Summary", h2_style))
        story.append(Paragraph(str(analytics_data["summary"]).replace("\n", "<br/>"), body_style))

    for agent_name, content in (agent_outputs or {}).items():
        story.append(Paragraph(agent_name, h2_style))
        clean_txt = str(content).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
        story.append(Paragraph(clean_txt[:3500], body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
