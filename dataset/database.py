import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "violations.db")
EXCEL_PATH = os.path.join(os.path.dirname(__file__), "violations.xlsx")

SESSION_ID: str = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------

def init_database() -> None:
    """Create the violations table and indexes if they don't exist."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS violations (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id   TEXT    NOT NULL,
                vehicle_type TEXT    NOT NULL,
                track_id     INTEGER NOT NULL,
                number_plate TEXT    NOT NULL DEFAULT 'UNKNOWN',
                date         TEXT    NOT NULL,
                time         TEXT    NOT NULL,
                location     TEXT    NOT NULL DEFAULT 'N/A'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_session  ON violations (session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_plate    ON violations (number_plate);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_track    ON violations (track_id);")
    log.info("Database ready -> %s", DB_PATH)


# Auto-init on import
init_database()


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def insert_violation(
    vehicle: str,
    track_id: int,
    plate: str,
    time: Optional[str] = None,
    location: str = "N/A",
) -> int | None:                         
    """
    Insert one violation record for the current session.

    Args:
        vehicle:   Vehicle class label (e.g. 'truck', 'bus').
        track_id:  BoTSORT tracking ID.
        plate:     ANPR result or 'UNKNOWN'.
        time:      ISO timestamp; defaults to now.
        location:  Camera ID or location label (optional).

    Returns:
        Row ID of the inserted record, or None if insert failed.
    """
    now = datetime.fromisoformat(time) if time else datetime.now()
    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO violations
                (session_id, vehicle_type, track_id, number_plate, date, time, location)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                SESSION_ID,
                vehicle,
                track_id,
                plate,
                now.strftime("%Y-%m-%d"),
                now.strftime("%H:%M:%S"),
                location,
            ),
        )
    log.debug("Saved violation -- track_id=%d plate=%s", track_id, plate)
    return cursor.lastrowid


def clear_database() -> None:
    """
    Delete all violation records.
    Called at the start of each run in track_video.py -- kept for compatibility.
    Consider switching to append-only mode by removing this call.
    """
    with _connect() as conn:
        deleted = conn.execute("DELETE FROM violations").rowcount
    log.warning("clear_database() removed %d records.", deleted)


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def get_violations(session_id: Optional[str] = None) -> list[dict]:
    """
    Return violations as a list of dicts.

    Args:
        session_id: Filter to one session, or None for all records.
                    Pass SESSION_ID to get only the current run.
    """
    with _connect() as conn:
        if session_id:
            rows = conn.execute(
                "SELECT * FROM violations WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM violations ORDER BY id"
            ).fetchall()
    return [dict(row) for row in rows]


def get_summary() -> list[dict]:
    """Per-session aggregated stats: total violations, unique vehicles, unique plates."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                session_id,
                COUNT(*)                       AS total_violations,
                COUNT(DISTINCT track_id)       AS unique_vehicles,
                COUNT(DISTINCT number_plate)   AS unique_plates,
                MIN(date || ' ' || time)       AS first_seen,
                MAX(date || ' ' || time)       AS last_seen
            FROM violations
            GROUP BY session_id
            ORDER BY first_seen DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_to_excel(path: Optional[str] = None) -> str:
    """
    Export all violations + a session summary sheet to an Excel file.

    Args:
        path: Destination .xlsx path. Defaults to EXCEL_PATH.

    Returns:
        Absolute path to the written file, or empty string if no records.
    """
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required for Excel export.\n"
            "Install it with:  pip install openpyxl"
        ) from exc

    records = get_violations()
    if not records:
        log.warning("No records to export.")
        return ""

    dest = os.path.abspath(path or EXCEL_PATH)
    wb = openpyxl.Workbook()

    # Sheet 1 - all violations
    ws1 = wb.active
    assert ws1 is not None, "Workbook has no active sheet"   # ✅ FIX 2
    ws1.title = "Violations"
    _write_sheet(
        ws1,
        headers=["ID", "Session", "Vehicle Type", "Track ID",
                 "Number Plate", "Date", "Time", "Location"],
        rows=[
            [r["id"], r["session_id"], r["vehicle_type"], r["track_id"],
             r["number_plate"], r["date"], r["time"], r["location"]]
            for r in records
        ],
    )

    # Sheet 2 - session summary
    ws2 = wb.create_sheet("Session Summary")
    _write_sheet(
        ws2,
        headers=["Session ID", "Total Violations",
                 "Unique Vehicles", "Unique Plates", "First Seen", "Last Seen"],
        rows=[
            [s["session_id"], s["total_violations"], s["unique_vehicles"],
             s["unique_plates"], s["first_seen"], s["last_seen"]]
            for s in get_summary()
        ],
    )

    wb.save(dest)
    log.info("Excel report saved -> %s (%d records)", dest, len(records))
    return dest


# ---------------------------------------------------------------------------
# Excel helpers
# ---------------------------------------------------------------------------

def _write_sheet(ws, headers: list, rows: list) -> None:
    """Write a styled header row followed by data rows, then auto-fit columns."""
    from openpyxl.styles import Alignment, Font, PatternFill

    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF", size=11)
        cell.fill = PatternFill("solid", fgColor="1F3864")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 22

    for row in rows:
        ws.append(row)

    for col_cells in ws.columns:
        width = max(
            (len(str(c.value)) for c in col_cells if c.value is not None),
            default=12,
        )
        ws.column_dimensions[col_cells[0].column_letter].width = min(width + 2, 40)