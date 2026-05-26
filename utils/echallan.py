import logging
import os
import io
import tempfile
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import openpyxl
import openpyxl.utils
from openpyxl.styles import Font, PatternFill, Alignment

# ReportLab — PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image as RLImage,
)
from reportlab.platypus.flowables import KeepTogether

log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
_BASE       = os.path.join(os.path.dirname(__file__), "..", "data")
CHALLAN_DIR = os.path.join(_BASE, "challans")
PDF_DIR     = os.path.join(_BASE, "pdfs")
CROP_DIR    = os.path.join(_BASE, "crops")
EXCEL_PATH  = os.path.join(_BASE, "challans.xlsx")

EXCEL_HEADERS = [
    "Challan ID", "Date & Time", "Vehicle Type",
    "Track ID", "Number Plate", "Fine (INR)",
    "Text Receipt", "PDF Report",
]

# Headers for the "All Vehicles" sighting sheet (no violation data)
ALL_VEHICLES_HEADERS = [
    "Date & Time", "Vehicle Type", "Track ID", "Is Heavy Vehicle",
]

# ── Fine schedule ─────────────────────────────────────────────────────────────
FINE_SCHEDULE: dict[str, int] = {
    "truck":         5000,
    "bus":           4000,
    "tanker":        5000,
    "tractor":       5000,
    "heavy_vehicle": 5000,
    "van":           3000,
    "minibus":       3500,
}
DEFAULT_FINE   = 5000
CHALLAN_WIDTH  = 42

# ── PDF palette ───────────────────────────────────────────────────────────────
PDF_RED        = colors.HexColor("#C0392B")
PDF_DARK       = colors.HexColor("#1A1A2E")
PDF_GREY       = colors.HexColor("#F4F6F7")
PDF_BORDER     = colors.HexColor("#D5D8DC")
PDF_WHITE      = colors.white
PDF_ACCENT     = colors.HexColor("#2E86C1")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────
def _get_fine(vehicle: str) -> int:
    return FINE_SCHEDULE.get(vehicle.lower(), DEFAULT_FINE)


def _divider(char: str = "=") -> str:
    return char * CHALLAN_WIDTH


def _ensure_dirs() -> None:
    for d in [CHALLAN_DIR, PDF_DIR, CROP_DIR]:
        os.makedirs(d, exist_ok=True)


def _save_crop_image(
    image: np.ndarray,
    challan_id: str,
    suffix: str,
) -> Optional[str]:
    """Save a numpy BGR image to CROP_DIR and return its path."""
    if image is None or image.size == 0:
        return None
    _ensure_dirs()
    path = os.path.join(CROP_DIR, f"{challan_id}_{suffix}.jpg")
    try:
        cv2.imwrite(path, image)
        return path
    except Exception as e:
        log.warning("Could not save crop image: %s", e)
        return None


def _np_to_rl_image(
    img_bgr: Optional[np.ndarray],   # FIX: was np.ndarray, now Optional to match call sites
    max_w_mm: float,
    max_h_mm: float,
) -> Optional[RLImage]:
    """Convert a numpy BGR image to a ReportLab Image flowable."""
    if img_bgr is None or img_bgr.size == 0:
        return None
    try:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(img_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=90)
        buf.seek(0)

        # Scale to fit within max_w_mm × max_h_mm while keeping aspect ratio
        orig_w, orig_h = pil_img.size
        scale = min(
            (max_w_mm * mm) / orig_w,
            (max_h_mm * mm) / orig_h,
        )
        disp_w = orig_w * scale
        disp_h = orig_h * scale
        return RLImage(buf, width=disp_w, height=disp_h)
    except Exception as e:
        log.warning("Could not convert image for PDF: %s", e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Text receipt
# ─────────────────────────────────────────────────────────────────────────────
def _format_receipt(challan: dict) -> str:
    lines = [
        _divider(),
        "         SMART TRAFFIC SYSTEM",
        "            E-CHALLAN NOTICE",
        _divider(),
        f"  Challan No.  : {challan['challan_id']}",
        f"  Date & Time  : {challan['timestamp']}",
        _divider("-"),
        f"  Vehicle Type : {challan['vehicle'].upper()}",
        f"  Track ID     : {challan['track_id']}",
        f"  Number Plate : {challan['plate'] or 'UNKNOWN'}",
        _divider("-"),
        f"  Violation    : Heavy vehicle in restricted hours",
        f"  Fine Amount  : INR {challan['fine']:,}",
        _divider(),
        "  Pay within 30 days to avoid further action.",
        _divider(),
        "",
    ]
    return "\n".join(lines)


def _save_text_receipt(challan: dict) -> str:
    _ensure_dirs()
    path = os.path.join(CHALLAN_DIR, f"challan_{challan['challan_id']}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_format_receipt(challan))
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Excel
# ─────────────────────────────────────────────────────────────────────────────
def _save_to_excel(challan: dict) -> None:
    _ensure_dirs()
    os.makedirs(os.path.dirname(EXCEL_PATH), exist_ok=True)

    if os.path.exists(EXCEL_PATH):
        wb = openpyxl.load_workbook(EXCEL_PATH)
    else:
        wb = openpyxl.Workbook()

    # FIX: wb.active is typed Optional[Worksheet]; assert it is not None
    ws = wb.active
    assert ws is not None, "openpyxl returned None for active worksheet"

    if ws.max_row == 1 and ws.cell(row=1, column=1).value is None:
        ws.title = "Challans"
        hdr_fill = PatternFill("solid", fgColor="1F4E79")
        hdr_font = Font(bold=True, color="FFFFFF", size=11)
        for col, hdr in enumerate(EXCEL_HEADERS, 1):
            cell = ws.cell(row=1, column=col, value=hdr)
            cell.font      = hdr_font
            cell.fill      = hdr_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for col, w in enumerate([28, 22, 16, 12, 18, 14, 45, 45], 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = w

    ws.append([
        challan["challan_id"],
        challan["timestamp"],
        challan["vehicle"].upper(),
        challan["track_id"],
        challan["plate"],
        challan["fine"],
        challan.get("receipt_path") or "N/A",
        challan.get("pdf_path")     or "N/A",
    ])

    last_row = ws.max_row
    fill = PatternFill("solid", fgColor="D9E1F2" if last_row % 2 == 0 else "FFFFFF")
    for col in range(1, len(EXCEL_HEADERS) + 1):
        c = ws.cell(row=last_row, column=col)
        c.fill      = fill
        c.alignment = Alignment(horizontal="center")

    try:
        wb.save(EXCEL_PATH)
    except OSError:
        log.error("Failed to save Excel.", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# PDF generation
# ─────────────────────────────────────────────────────────────────────────────
def _build_pdf(
    challan: dict,
    vehicle_crop: Optional[np.ndarray],
    plate_crop: Optional[np.ndarray],
) -> str:
    """
    Generate a professional PDF e-challan report.

    Layout:
        • Header bar      — "SMART TRAFFIC SYSTEM  |  E-CHALLAN"
        • Challan details — two-column table
        • Violation info  — fine, restriction, timestamp
        • Evidence        — vehicle crop image + plate crop image side by side
        • Footer          — payment instructions
    """
    _ensure_dirs()
    pdf_path = os.path.join(PDF_DIR, f"challan_{challan['challan_id']}.pdf")

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=15*mm, rightMargin=15*mm,
        topMargin=12*mm,  bottomMargin=15*mm,
    )

    W = A4[0] - 30*mm   # usable page width

    styles = getSampleStyleSheet()
    story  = []

    # ── Style definitions ─────────────────────────────────────────────────
    s_title = ParagraphStyle(
        "ChallanTitle",
        fontSize=18, fontName="Helvetica-Bold",
        textColor=PDF_WHITE, alignment=TA_CENTER,
        spaceAfter=0,
    )
    s_subtitle = ParagraphStyle(
        "ChallanSub",
        fontSize=10, fontName="Helvetica",
        textColor=PDF_WHITE, alignment=TA_CENTER,
        spaceAfter=0,
    )
    s_section = ParagraphStyle(
        "Section",
        fontSize=11, fontName="Helvetica-Bold",
        textColor=PDF_DARK, spaceBefore=6, spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "Body",
        fontSize=10, fontName="Helvetica",
        textColor=PDF_DARK, leading=16,
    )
    s_plate = ParagraphStyle(
        "Plate",
        fontSize=22, fontName="Helvetica-Bold",
        textColor=PDF_RED, alignment=TA_CENTER,
        spaceBefore=4, spaceAfter=4,
    )
    s_footer = ParagraphStyle(
        "Footer",
        fontSize=8, fontName="Helvetica-Oblique",
        textColor=colors.grey, alignment=TA_CENTER,
    )
    s_cap = ParagraphStyle(
        "Caption",
        fontSize=8, fontName="Helvetica-Oblique",
        textColor=colors.grey, alignment=TA_CENTER,
        spaceBefore=2,
    )

    # ── 1. Header banner ─────────────────────────────────────────────────
    header_data = [[
        Paragraph("SMART TRAFFIC SYSTEM", s_title),
        Paragraph("ELECTRONIC CHALLAN NOTICE", s_subtitle),
    ]]
    header_table = Table(header_data, colWidths=[W])
    header_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, -1), PDF_RED),
        ("ROWBACKGROUNDS",(0, 0),(-1, -1), [PDF_RED]),
        ("TOPPADDING",   (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 10),
        ("LEFTPADDING",  (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 6*mm))

    # ── 2. Challan info table ─────────────────────────────────────────────
    story.append(Paragraph("CHALLAN DETAILS", s_section))
    story.append(HRFlowable(width="100%", thickness=1, color=PDF_BORDER))
    story.append(Spacer(1, 3*mm))

    info_rows = [
        ["Challan ID",   challan["challan_id"],
         "Date & Time",  challan["timestamp"]],
        ["Vehicle Type", challan["vehicle"].upper(),
         "Track ID",     str(challan["track_id"])],
        ["Fine Amount",  f"INR {challan['fine']:,}",
         "Status",       "UNPAID"],
    ]

    col_w = W / 4
    info_table = Table(info_rows, colWidths=[col_w*1.1, col_w*1.4, col_w*0.9, col_w*0.6])
    info_table.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 10),
        ("FONTNAME",      (0, 0), (0, -1),  "Helvetica-Bold"),
        ("FONTNAME",      (2, 0), (2, -1),  "Helvetica-Bold"),
        ("TEXTCOLOR",     (0, 0), (0, -1),  PDF_DARK),
        ("TEXTCOLOR",     (2, 0), (2, -1),  PDF_DARK),
        ("BACKGROUND",    (0, 0), (-1, -1), PDF_GREY),
        ("ROWBACKGROUNDS",(0, 0), (-1, -1), [PDF_GREY, PDF_WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.5, PDF_BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 5*mm))

    # ── 3. Number plate highlight ─────────────────────────────────────────
    story.append(Paragraph("DETECTED NUMBER PLATE", s_section))
    story.append(HRFlowable(width="100%", thickness=1, color=PDF_BORDER))
    story.append(Spacer(1, 2*mm))

    plate_display = challan["plate"] or "NOT DETECTED"
    plate_box = Table(
        [[Paragraph(plate_display, s_plate)]],
        colWidths=[W],
    )
    plate_box.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, -1), PDF_GREY),
        ("BOX",          (0, 0), (-1, -1), 2, PDF_RED),
        ("TOPPADDING",   (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 8),
    ]))
    story.append(plate_box)
    story.append(Spacer(1, 5*mm))

    # ── 4. Violation details ──────────────────────────────────────────────
    story.append(Paragraph("VIOLATION DETAILS", s_section))
    story.append(HRFlowable(width="100%", thickness=1, color=PDF_BORDER))
    story.append(Spacer(1, 3*mm))

    viol_rows = [
        ["Violation Type", "Heavy vehicle detected during restricted hours"],
        ["Restriction",    "No heavy vehicles allowed during notified hours"],
        ["Fine Imposed",   f"INR {challan['fine']:,}"],
        ["Payment Due",    "Within 30 days of challan date"],
    ]
    viol_table = Table(viol_rows, colWidths=[W * 0.3, W * 0.7])
    viol_table.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (0, -1),  "Helvetica-Bold"),
        ("FONTNAME",      (1, 0), (1, -1),  "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS",(0, 0), (-1, -1), [PDF_GREY, PDF_WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.5, PDF_BORDER),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 8),
        ("TEXTCOLOR",     (0, 0), (-1, -1), PDF_DARK),
    ]))
    story.append(viol_table)
    story.append(Spacer(1, 6*mm))

    # ── 5. Evidence images ────────────────────────────────────────────────
    story.append(Paragraph("EVIDENCE", s_section))
    story.append(HRFlowable(width="100%", thickness=1, color=PDF_BORDER))
    story.append(Spacer(1, 3*mm))

    # Convert crops to ReportLab images
    # FIX: vehicle_crop / plate_crop are Optional[np.ndarray]; _np_to_rl_image now accepts that
    half_w_mm = (W / mm - 10) / 2   # half usable width in mm with gap

    rl_vehicle = _np_to_rl_image(vehicle_crop, max_w_mm=half_w_mm, max_h_mm=60)
    rl_plate   = _np_to_rl_image(plate_crop,   max_w_mm=half_w_mm, max_h_mm=40)

    # Build evidence table — vehicle left, plate right
    if rl_vehicle is not None or rl_plate is not None:
        cell_vehicle: list = []
        if rl_vehicle is not None:
            cell_vehicle.append(rl_vehicle)
            cell_vehicle.append(Paragraph("Vehicle Crop (Best Frame)", s_cap))
        else:
            cell_vehicle.append(Paragraph("Vehicle image not available", s_cap))

        cell_plate: list = []
        if rl_plate is not None:
            cell_plate.append(rl_plate)
            cell_plate.append(Paragraph("Number Plate Crop (Best Read)", s_cap))
        else:
            cell_plate.append(Paragraph("Plate image not available", s_cap))

        ev_table = Table(
            [[cell_vehicle, cell_plate]],
            colWidths=[W / 2 - 3*mm, W / 2 - 3*mm],
        )
        ev_table.setStyle(TableStyle([
            ("BACKGROUND",   (0, 0), (-1, -1), PDF_GREY),
            ("BOX",          (0, 0), (-1, -1), 0.5, PDF_BORDER),
            ("INNERGRID",    (0, 0), (-1, -1), 0.5, PDF_BORDER),
            ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING",   (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 8),
            ("LEFTPADDING",  (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(KeepTogether(ev_table))
    else:
        story.append(Paragraph("No evidence images captured.", s_body))

    story.append(Spacer(1, 8*mm))

    # ── 6. Footer ─────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1, color=PDF_BORDER))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        "This is a system-generated e-challan. Pay the fine within 30 days "
        "at any designated traffic office or online portal to avoid further action. "
        "For disputes, contact the traffic enforcement authority with this Challan ID.",
        s_footer,
    ))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        f"Generated by Smart Traffic System  |  {challan['timestamp']}",
        s_footer,
    ))

    # ── Build ─────────────────────────────────────────────────────────────
    try:
        doc.build(story)
        log.info("PDF saved → %s", pdf_path)
        return pdf_path
    except Exception:
        log.error("PDF generation failed.", exc_info=True)
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# All-vehicles sheet — written ONCE per session at the end
# ─────────────────────────────────────────────────────────────────────────────
def write_all_vehicles_sheet(sightings: list[dict]) -> None:
    """
    Write every vehicle seen during the session to the 'All Vehicles' sheet,
    then append a summary totals block at the bottom.

    Call this ONCE at the end of a session (in track_video's finally block).

    Each entry in `sightings` is a dict:
        { "timestamp": str, "vehicle": str, "track_id": int, "is_heavy": bool }
    """
    if not sightings:
        log.warning("No vehicle sightings to write.")
        return

    _ensure_dirs()
    os.makedirs(os.path.dirname(EXCEL_PATH), exist_ok=True)

    if os.path.exists(EXCEL_PATH):
        wb = openpyxl.load_workbook(EXCEL_PATH)
    else:
        wb = openpyxl.Workbook()

    # ── Remove old sheet if it exists, then recreate fresh ───────────────
    if "All Vehicles" in wb.sheetnames:
        del wb["All Vehicles"]
    ws = wb.create_sheet("All Vehicles")

    # ── Column header row ─────────────────────────────────────────────────
    hdr_fill = PatternFill("solid", fgColor="2E7D32")
    hdr_font = Font(bold=True, color="FFFFFF", size=11)
    for col, hdr in enumerate(ALL_VEHICLES_HEADERS, 1):
        cell = ws.cell(row=1, column=col, value=hdr)
        cell.font      = hdr_font
        cell.fill      = hdr_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for col, w in enumerate([22, 20, 12, 16], 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = w

    # ── Data rows ─────────────────────────────────────────────────────────
    from collections import Counter
    counts: Counter = Counter()

    for idx, s in enumerate(sightings):
        vtype = s["vehicle"].upper()
        counts[vtype] += 1
        row_num = idx + 2   # row 1 is header

        is_heavy = s["is_heavy"]
        bg = ("FFF3E0" if row_num % 2 == 0 else "FFE0B2") if is_heavy              else ("E8F5E9" if row_num % 2 == 0 else "FFFFFF")
        row_fill = PatternFill("solid", fgColor=bg)

        ws.append([
            s["timestamp"],
            vtype,
            s["track_id"],
            "YES" if is_heavy else "NO",
        ])
        for col in range(1, len(ALL_VEHICLES_HEADERS) + 1):
            c = ws.cell(row=row_num, column=col)
            c.fill      = row_fill
            c.alignment = Alignment(horizontal="center")

    data_last_row = ws.max_row

    # ── Summary block ─────────────────────────────────────────────────────
    KNOWN_ORDER = ["BUS", "MINIBUS", "CAR", "BIKE", "MOTORCYCLE",
                   "TRUCK", "TANKER", "VAN", "TRACTOR", "HEAVY_VEHICLE"]
    ordered_types = [t for t in KNOWN_ORDER if t in counts]
    other_types   = sorted(t for t in counts if t not in KNOWN_ORDER)
    all_types     = ordered_types + other_types

    # 1. Blank gap row
    ws.append([""] * len(ALL_VEHICLES_HEADERS))
    blank_row = ws.max_row
    for col in range(1, len(ALL_VEHICLES_HEADERS) + 1):
        ws.cell(row=blank_row, column=col).fill = PatternFill("solid", fgColor="FFFFFF")  # type: ignore[union-attr]

    # 2. "VEHICLE TYPE SUMMARY" header (spans visually — no merge needed)
    summary_hdr_fill = PatternFill("solid", fgColor="1F4E79")
    summary_hdr_font = Font(bold=True, color="FFFFFF", size=12)
    ws.append(["VEHICLE TYPE SUMMARY"] + [""] * (len(ALL_VEHICLES_HEADERS) - 1))
    hdr_row = ws.max_row
    for col in range(1, len(ALL_VEHICLES_HEADERS) + 1):
        _hc = ws.cell(row=hdr_row, column=col)
        _hc.fill      = summary_hdr_fill   # type: ignore[union-attr]
        _hc.font      = summary_hdr_font   # type: ignore[union-attr]
        _hc.alignment = Alignment(horizontal="center", vertical="center")  # type: ignore[union-attr]

    # 3. Sub-header
    sub_fill = PatternFill("solid", fgColor="2E75B6")
    sub_font = Font(bold=True, color="FFFFFF", size=10)
    ws.append(["Vehicle Type", "Count"] + [""] * (len(ALL_VEHICLES_HEADERS) - 2))
    sub_row = ws.max_row
    for col in range(1, 3):
        _sh = ws.cell(row=sub_row, column=col)
        _sh.font      = sub_font           # type: ignore[union-attr]
        _sh.fill      = sub_fill           # type: ignore[union-attr]
        _sh.alignment = Alignment(horizontal="center")  # type: ignore[union-attr]

    # 4. Per-type rows
    grand_total = 0
    for idx, vtype in enumerate(all_types):
        cnt        = counts[vtype]
        grand_total += cnt
        bg_color   = "D9E1F2" if idx % 2 == 0 else "FFFFFF"
        row_fill   = PatternFill("solid", fgColor=bg_color)
        ws.append([vtype, cnt] + [""] * (len(ALL_VEHICLES_HEADERS) - 2))
        type_row = ws.max_row
        for col in range(1, 3):
            _tc = ws.cell(row=type_row, column=col)
            _tc.fill      = row_fill       # type: ignore[union-attr]
            _tc.alignment = Alignment(horizontal="center")  # type: ignore[union-attr]
            _tc.font      = Font(size=10)  # type: ignore[union-attr]

    # 5. Grand total row
    total_fill = PatternFill("solid", fgColor="1F4E79")
    total_font = Font(bold=True, color="FFFFFF", size=11)
    ws.append(["TOTAL", grand_total] + [""] * (len(ALL_VEHICLES_HEADERS) - 2))
    total_row = ws.max_row
    for col in range(1, 3):
        _gc = ws.cell(row=total_row, column=col)
        _gc.fill      = total_fill         # type: ignore[union-attr]
        _gc.font      = total_font         # type: ignore[union-attr]
        _gc.alignment = Alignment(horizontal="center")  # type: ignore[union-attr]

    try:
        wb.save(EXCEL_PATH)
        log.info("All Vehicles sheet written — %d sightings, %d types.",
                 len(sightings), len(all_types))
    except OSError:
        log.error("Failed to save All Vehicles sheet.", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Public API

# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def generate_challan(
    vehicle: str,
    track_id: int,
    plate: Optional[str] = None,
    vehicle_crop: Optional[np.ndarray] = None,
    plate_crop: Optional[np.ndarray] = None,
) -> dict:
    """
    Generate and persist a full e-challan for a traffic violation.

    Args:
        vehicle:      Vehicle class label (e.g. 'truck', 'bus').
        track_id:     BoTSORT tracking ID.
        plate:        Detected number plate string, or None / 'UNKNOWN'.
        vehicle_crop: numpy BGR image of the full vehicle (best sharpness frame).
        plate_crop:   numpy BGR image of the plate region (best OCR frame).

    Returns:
        Challan dict with keys:
            challan_id, vehicle, track_id, plate, fine,
            timestamp, receipt_path, pdf_path,
            vehicle_crop_path, plate_crop_path.
    """
    now        = datetime.now()
    challan_id = f"{now.strftime('%Y%m%d%H%M%S')}-{track_id}"

    challan = {
        "challan_id":        challan_id,
        "vehicle":           vehicle,
        "track_id":          track_id,
        "plate":             plate or "UNKNOWN",
        "fine":              _get_fine(vehicle),
        "timestamp":         now.strftime("%Y-%m-%d %H:%M:%S"),
        "receipt_path":      None,
        "pdf_path":          None,
        "vehicle_crop_path": None,
        "plate_crop_path":   None,
    }

    # ── Save raw crop images ───────────────────────────────────────────────
    if vehicle_crop is not None:
        challan["vehicle_crop_path"] = _save_crop_image(
            vehicle_crop, challan_id, "vehicle")

    if plate_crop is not None:
        challan["plate_crop_path"] = _save_crop_image(
            plate_crop, challan_id, "plate")

    # ── Text receipt ──────────────────────────────────────────────────────
    try:
        challan["receipt_path"] = _save_text_receipt(challan)
        log.info("Challan saved → %s", challan["receipt_path"])
    except OSError:
        log.error("Failed to save text receipt.", exc_info=True)

    # ── PDF report ────────────────────────────────────────────────────────
    try:
        challan["pdf_path"] = _build_pdf(challan, vehicle_crop, plate_crop)
    except Exception:
        log.error("PDF generation failed for challan %s.", challan_id, exc_info=True)

    # ── Excel log ─────────────────────────────────────────────────────────
    _save_to_excel(challan)

    log.info(
        "E-Challan | id=%s vehicle=%s track_id=%d plate=%s fine=INR %d",
        challan_id, vehicle, track_id, challan["plate"], challan["fine"],
    )

    return challan