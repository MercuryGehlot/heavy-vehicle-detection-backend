"""
Smart Traffic Violation Detector
=================================
Key features:
  • IoU-based deduplication    : prevents double-counting overlapping detections
  • Occlusion-aware tracking   : suppresses detections when heavily occluded
  • Confidence boosting        : heavy-vehicle classes use lower threshold
  • Track-history smoothing    : sliding window of bboxes eliminates jitter
  • Sticky violation state     : track_id never re-evaluated once violated
  • Delayed challan            : waits CHALLAN_WAIT_FRAMES sharp frames before
                                 issuing challan so ANPR voter has time to read
  • Best-frame capture         : saves sharpest vehicle crop + plate crop for PDF
  • PDF evidence report        : per-challan PDF with vehicle image + plate image

FIX (plate crop missing in PDF):
  • _extract_plate_crop now accepts a configurable conf threshold
  • process_violation retries plate extraction at lower conf if sharp frame fails
  • Heuristic bottom-strip fallback for heavily decorated Indian trucks/buses
    where the plate YOLO model struggles due to artwork/dirt on the rear panel
"""

import argparse
import datetime
import logging
from collections import defaultdict, deque
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from dataset.database import clear_database, export_to_excel, insert_violation
from utils.anpr import PlateVoter, detect_number_plate
from utils.echallan import generate_challan, write_all_vehicles_sheet
from utils.time_check import is_restricted_time
from utils.vehicle_filter import is_heavy_vehicle

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH     = "models/yolov8m.pt"
TRACKER_CONFIG = "botsort.yaml"
WINDOW_TITLE   = "Smart Traffic System"

FRAME_SKIP          = 3       # process every Nth frame
MIN_CONFIDENCE      = 0.55    # general vehicles
HEAVY_CONFIDENCE    = 0.40    # lower bar for trucks/buses
BOX_THICKNESS       = 2
VIOLATION_THICKNESS = 3
FONT                = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE          = 0.6
FONT_SCALE_HUD      = 0.7

# ── ANPR challan delay ────────────────────────────────────────────────────────
CHALLAN_WAIT_FRAMES = 25
CHALLAN_MIN_FRAMES  = 5

# ── Colors (BGR) ──────────────────────────────────────────────────────────────
COLOR_NORMAL    = (180, 180, 180)
COLOR_HEAVY     = (255, 100,   0)
COLOR_VIOLATION = (  0,   0, 255)
COLOR_OCCLUDED  = ( 50, 200, 255)
COLOR_READING   = (  0, 200, 100)

HUD_POS = {
    "total":      (20,  40),
    "heavy":      (20,  70),
    "violations": (20, 100),
    "occluded":   (20, 130),
}

# ── Deduplication / occlusion ─────────────────────────────────────────────────
IOU_DEDUP_THRESHOLD = 0.45
MIN_VISIBLE_RATIO   = 0.35
BLUR_THRESHOLD      = 60.0
SMOOTH_WINDOW       = 6

# ── Vehicle crop padding ──────────────────────────────────────────────────────
# Expands the bounding box by this fraction of the box's own dimensions.
# 0.20 = 20% extra on each side → ensures full vehicle body is captured.
VEHICLE_CROP_PAD_RATIO = 0.20
# Minimum absolute pixel padding as a fallback for very small boxes.
VEHICLE_CROP_PAD_MIN   = 30

# ── Plate crop extraction thresholds ─────────────────────────────────────────
# Primary: used on sharp frames — high confidence, precise detection
PLATE_CONF_PRIMARY  = 0.35
# Fallback: used when primary yields no crop — lower bar, still usable for PDF
PLATE_CONF_FALLBACK = 0.20
# Heuristic: fraction of vehicle height from bottom where plate region starts
# Indian vehicles (trucks/buses) almost always have the plate in bottom 30%
PLATE_HEURISTIC_TOP_RATIO  = 0.68   # crop starts at 68% down the vehicle
PLATE_HEURISTIC_SIDE_RATIO = 0.08   # trim 8% from each side

EXIT_KEY = 27

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────
def _box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection_area(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def iou(a, b):
    inter = _intersection_area(a, b)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def visible_ratio(target_box, occluder_boxes):
    area = _box_area(target_box)
    if area == 0:
        return 0.0
    covered = sum(_intersection_area(target_box, ob) for ob in occluder_boxes)
    covered = min(covered, area)
    return 1.0 - covered / area


def smooth_box(history: deque):
    arr = np.array(list(history), dtype=np.float32)
    return tuple(int(v) for v in arr.mean(axis=0))


# ──────────────────────────────────────────────────────────────────────────────
# Image quality
# ──────────────────────────────────────────────────────────────────────────────
def _sharpness(crop: np.ndarray) -> float:
    """Return Laplacian variance — higher = sharper."""
    if crop is None or crop.size == 0:
        return 0.0
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def is_sharp_enough(crop: np.ndarray) -> bool:
    return _sharpness(crop) >= BLUR_THRESHOLD


# ──────────────────────────────────────────────────────────────────────────────
# Per-frame deduplication (NMS-style, confidence-aware)
# ──────────────────────────────────────────────────────────────────────────────
def deduplicate_detections(raw_detections):
    dets = sorted(
        raw_detections,
        key=lambda d: (is_heavy_vehicle(d["label"]), d["conf"]),
        reverse=True,
    )
    kept       = []
    suppressed = set()

    for i, d in enumerate(dets):
        if i in suppressed:
            continue
        kept.append(d)
        for j, d2 in enumerate(dets):
            if j <= i or j in suppressed:
                continue
            if iou(d["box"], d2["box"]) >= IOU_DEDUP_THRESHOLD:
                if is_heavy_vehicle(d2["label"]) and not is_heavy_vehicle(d["label"]):
                    continue
                suppressed.add(j)

    return kept


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────
def _draw_box(frame, pt1, pt2, color, thickness=BOX_THICKNESS):
    cv2.rectangle(frame, pt1, pt2, color, thickness)


def _draw_label(frame, text, origin, color, scale=FONT_SCALE):
    cv2.putText(frame, text, (origin[0] + 1, origin[1] + 1),
                FONT, scale, (0, 0, 0), BOX_THICKNESS + 1, cv2.LINE_AA)
    cv2.putText(frame, text, origin,
                FONT, scale, color, BOX_THICKNESS, cv2.LINE_AA)


def draw_vehicle(frame, box, label, plate="", occluded=False, reading=False):
    x1, y1, x2, y2 = box
    if occluded:
        color = COLOR_OCCLUDED
        tag   = f"[OCCLUDED] {label}"
    elif reading:
        color = COLOR_READING
        tag   = label
    else:
        color = COLOR_HEAVY
        tag   = label
    _draw_box(frame, (x1, y1), (x2, y2), color)
    _draw_label(frame, tag, (x1, y1 - 10), color)
    if plate:
        _draw_label(frame, plate, (x1, y2 + 18), color)


def draw_violation(frame, box, label, plate=""):
    x1, y1, x2, y2 = box
    _draw_box(frame, (x1, y1), (x2, y2), COLOR_VIOLATION, VIOLATION_THICKNESS)
    _draw_label(frame, f"VIOLATION: {label}", (x1, y1 - 30), COLOR_VIOLATION)
    if plate:
        _draw_label(frame, plate, (x1, y1 - 10), COLOR_VIOLATION)


def draw_hud(frame, total, heavy, violations, occluded):
    _draw_label(frame, f"Total Vehicles  : {total}",
                HUD_POS["total"], (255, 255, 255), FONT_SCALE_HUD)
    _draw_label(frame, f"Heavy Vehicles  : {heavy}",
                HUD_POS["heavy"], COLOR_HEAVY, FONT_SCALE_HUD)
    _draw_label(frame, f"Violations      : {violations}",
                HUD_POS["violations"], COLOR_VIOLATION, FONT_SCALE_HUD)
    _draw_label(frame, f"Occluded Heavy  : {occluded}",
                HUD_POS["occluded"], COLOR_OCCLUDED, FONT_SCALE_HUD)


# ──────────────────────────────────────────────────────────────────────────────
# Crop helpers
# ──────────────────────────────────────────────────────────────────────────────
def _get_crop(
    frame: np.ndarray,
    box: tuple,
    pad: int = 12,
) -> np.ndarray:
    """
    Tight crop used for ANPR plate reading — small fixed padding only.
    """
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2  = box
    return frame[
        max(0, y1 - pad):min(h_frame, y2 + pad),
        max(0, x1 - pad):min(w_frame, x2 + pad),
    ].copy()


def _get_vehicle_crop(
    frame: np.ndarray,
    box: tuple,
) -> np.ndarray:
    """
    Full-vehicle crop for PDF evidence.

    Expands the bounding box by VEHICLE_CROP_PAD_RATIO of the box dimensions
    on every side so the complete vehicle body (including wheels, roof, bumpers)
    is always fully enclosed in the saved image.
    """
    h_frame, w_frame = frame.shape[:2]
    x1, y1, x2, y2  = box

    box_w = x2 - x1
    box_h = y2 - y1

    pad_x = max(int(box_w * VEHICLE_CROP_PAD_RATIO), VEHICLE_CROP_PAD_MIN)
    pad_y = max(int(box_h * VEHICLE_CROP_PAD_RATIO), VEHICLE_CROP_PAD_MIN)

    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(w_frame, x2 + pad_x)
    crop_y2 = min(h_frame, y2 + pad_y)

    return frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()


def _heuristic_plate_crop(vehicle_crop: np.ndarray) -> Optional[np.ndarray]:
    """
    FIX: Fallback plate crop for heavily decorated Indian trucks/buses.

    When the plate YOLO model fails (due to decorative artwork, dirt, distance,
    or low confidence on Indian vehicles), this function cuts the bottom portion
    of the vehicle crop — where Indian number plates are almost always located.

    Works reliably for rear-facing CCTV views of:
      • Indian trucks (bottom rear panel)
      • Buses (rear lower fascia)
      • Tippers (rear tailgate bottom)

    Returns a sub-image of the vehicle's bottom strip, or None if the crop
    is too small to produce a meaningful result.
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return None
    h, w = vehicle_crop.shape[:2]
    if h < 40 or w < 60:
        return None

    top  = int(h * PLATE_HEURISTIC_TOP_RATIO)
    left = int(w * PLATE_HEURISTIC_SIDE_RATIO)
    right = w - left

    strip = vehicle_crop[top:h, left:right]
    if strip.size == 0:
        return None
    return strip.copy()


def _extract_plate_crop(
    vehicle_crop: np.ndarray,
    plate_model,
    conf: float = PLATE_CONF_PRIMARY,
) -> Optional[np.ndarray]:
    """
    Run the plate YOLO detector on the vehicle crop and return
    the plate sub-image with the highest confidence.

    Args:
        vehicle_crop: BGR numpy array of the vehicle region.
        plate_model:  Loaded YOLO plate detection model.
        conf:         Minimum confidence for plate detection.
                      Use PLATE_CONF_PRIMARY (0.35) for sharp frames,
                      PLATE_CONF_FALLBACK (0.20) for a softer retry.

    Returns:
        Cropped plate image as numpy array, or None if not found.

    FIX: conf is now a parameter so callers can retry at lower threshold
    without duplicating this function.
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return None
    if plate_model is None:
        return None
    try:
        result = plate_model(vehicle_crop, conf=conf, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None
        best_box  = None
        best_conf = 0.0
        for box in result.boxes:
            c = float(box.conf[0])
            if c > best_conf:
                best_conf = c
                best_box  = box
        if best_box is None:
            return None
        x1, y1, x2, y2 = map(int, best_box.xyxy[0])
        pw, ph = x2 - x1, y2 - y1
        if pw < 30 or ph < 10:
            return None
        return vehicle_crop[max(0, y1):y2, max(0, x1):x2].copy()
    except Exception:
        return None


def _get_best_plate_crop(
    vehicle_crop: np.ndarray,
    anpr_crop: np.ndarray,
    plate_model,
    is_sharp: bool,
) -> Optional[np.ndarray]:
    """
    FIX: Three-tier plate crop strategy to ensure the PDF always has an image.

    Tier 1 — Primary YOLO (high conf, sharp frames only):
        Fast, precise. Works well on clean plates in good lighting.

    Tier 2 — Fallback YOLO (lower conf, any frame):
        Catches plates that primary missed due to artwork, dirt, or distance.
        Still model-based so the crop is well-localised.

    Tier 3 — Heuristic bottom-strip:
        Geometry-based cut of the bottom 32% of the vehicle crop.
        Works on Indian trucks/buses regardless of YOLO model performance
        because Indian plates are always at the rear bottom by regulation.

    Returns the first non-None result from the three tiers.
    """
    plate_crop: Optional[np.ndarray] = None

    # ── Tier 1: Primary YOLO on tight ANPR crop (sharp frames only) ──────────
    if is_sharp and plate_model is not None:
        plate_crop = _extract_plate_crop(anpr_crop, plate_model, conf=PLATE_CONF_PRIMARY)
        if plate_crop is not None:
            log.debug("Plate crop: Tier 1 (primary YOLO, sharp frame)")
            return plate_crop

    # ── Tier 2: Fallback YOLO on full vehicle crop at lower confidence ────────
    if plate_model is not None:
        # Try on full vehicle crop — larger image gives model more context
        plate_crop = _extract_plate_crop(vehicle_crop, plate_model, conf=PLATE_CONF_FALLBACK)
        if plate_crop is not None:
            log.debug("Plate crop: Tier 2 (fallback YOLO, lower conf)")
            return plate_crop

        # Also try on the tight anpr crop at lower conf
        plate_crop = _extract_plate_crop(anpr_crop, plate_model, conf=PLATE_CONF_FALLBACK)
        if plate_crop is not None:
            log.debug("Plate crop: Tier 2b (fallback YOLO on anpr crop)")
            return plate_crop

    # ── Tier 3: Heuristic bottom-strip — always works on Indian vehicles ──────
    plate_crop = _heuristic_plate_crop(vehicle_crop)
    if plate_crop is not None:
        log.debug("Plate crop: Tier 3 (heuristic bottom-strip)")
        return plate_crop

    log.debug("Plate crop: all three tiers failed — returning None")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Best-frame store  (track_id → sharpest image seen so far)
# ──────────────────────────────────────────────────────────────────────────────
class BestFrameStore:
    """
    Keeps the sharpest vehicle crop and associated plate crop
    seen across all frames for each track_id.
    """

    def __init__(self):
        self._vehicle_crop: dict[int, np.ndarray] = {}
        self._plate_crop:   dict[int, np.ndarray] = {}
        self._sharpness:    dict[int, float]       = {}

    def update(
        self,
        track_id:     int,
        vehicle_crop: np.ndarray,
        plate_crop:   Optional[np.ndarray],
    ) -> None:
        s = _sharpness(vehicle_crop)
        if s > self._sharpness.get(track_id, -1):
            self._sharpness[track_id]    = s
            self._vehicle_crop[track_id] = vehicle_crop.copy()
            # FIX: Only replace existing plate crop if the new one is non-None.
            # Previously a sharp frame with no plate detection would overwrite
            # a valid plate crop captured in an earlier (slightly less sharp) frame.
            if plate_crop is not None:
                self._plate_crop[track_id] = plate_crop.copy()

    def update_plate_crop_if_missing(
        self,
        track_id:  int,
        plate_crop: Optional[np.ndarray],
    ) -> None:
        """
        FIX: Set plate crop only if we don't have one yet for this track.
        Called after the three-tier extraction so a heuristic crop is stored
        even when the vehicle frame wasn't the sharpest we've seen.
        """
        if plate_crop is not None and track_id not in self._plate_crop:
            self._plate_crop[track_id] = plate_crop.copy()

    def get_vehicle(self, track_id: int) -> Optional[np.ndarray]:
        return self._vehicle_crop.get(track_id)

    def get_plate(self, track_id: int) -> Optional[np.ndarray]:
        return self._plate_crop.get(track_id)

    def has_plate(self, track_id: int) -> bool:
        return track_id in self._plate_crop

    def clear(self, track_id: int) -> None:
        self._vehicle_crop.pop(track_id, None)
        self._plate_crop.pop(track_id, None)
        self._sharpness.pop(track_id, None)


# ──────────────────────────────────────────────────────────────────────────────
# Violation processing
# ──────────────────────────────────────────────────────────────────────────────
def process_violation(
    frame:        np.ndarray,
    box:          tuple,
    label:        str,
    track_id:     int,
    voter:        PlateVoter,
    state:        dict,
    plate_model,
) -> tuple[str, bool]:
    """
    Per-frame violation handler.

    Each frame:
      1. Tight crop (ANPR) + Full crop (PDF evidence)
      2. Run detect_number_plate() on tight crop → add to voter
      3. Three-tier plate sub-image extraction (YOLO primary → YOLO fallback
         → heuristic bottom-strip) — guarantees a plate image in the PDF
      4. Update BestFrameStore with sharpest full-vehicle frame
      5. Commit challan when ready (valid plate + min frames, OR timeout)

    Returns: (plate_text, challan_issued)
    """
    # Tight crop → ANPR OCR only (smaller = faster + more accurate for OCR)
    anpr_crop = _get_crop(frame, box)

    # Full crop → PDF evidence image (full vehicle body visible)
    vehicle_crop = _get_vehicle_crop(frame, box)

    sharp = is_sharp_enough(anpr_crop)

    # ── Step 1: ANPR OCR (only on sharp frames — bad frames hurt accuracy) ────
    if sharp:
        try:
            plate_read = detect_number_plate(anpr_crop)
            voter.add(track_id, plate_read)
        except Exception:
            pass

    # ── Step 2: Plate crop for PDF — three-tier strategy ─────────────────────
    # FIX: This now runs on EVERY frame (not just sharp ones) and tries
    # three fallback levels to guarantee a plate image in the challan PDF.
    plate_crop = _get_best_plate_crop(vehicle_crop, anpr_crop, plate_model, sharp)

    # ── Step 3: Update best-frame store ──────────────────────────────────────
    # update() only replaces vehicle crop if this frame is sharper.
    # It only replaces plate crop if the new plate_crop is non-None (fixed above).
    state["best_frames"].update(track_id, vehicle_crop, plate_crop)

    # FIX: If BestFrameStore still has no plate crop for this track (meaning
    # the sharpest frame so far also yielded no plate), store the heuristic
    # crop from this frame as a fallback — better than nothing in the PDF.
    if not state["best_frames"].has_plate(track_id) and plate_crop is not None:
        state["best_frames"].update_plate_crop_if_missing(track_id, plate_crop)

    # ── Step 4: Frame counter & commit decision ───────────────────────────────
    count = state["anpr_frame_count"].get(track_id, 0) + 1
    state["anpr_frame_count"][track_id] = count

    has_valid     = voter.has_valid(track_id)
    should_commit = (has_valid and count >= CHALLAN_MIN_FRAMES) or \
                    (count >= CHALLAN_WAIT_FRAMES)

    if should_commit:
        plate_text   = voter.best(track_id) or "UNKNOWN"
        best_vehicle = state["best_frames"].get_vehicle(track_id)
        best_plate   = state["best_frames"].get_plate(track_id)
        timestamp    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ── DB insert ─────────────────────────────────────────────────────────
        try:
            insert_violation(
                vehicle=label,
                track_id=track_id,
                plate=plate_text,
                time=timestamp,
            )
        except Exception:
            log.error("DB insert failed track_id=%d.", track_id, exc_info=True)

        # ── Generate challan + PDF ────────────────────────────────────────────
        try:
            generate_challan(
                vehicle=label,
                track_id=track_id,
                plate=plate_text,
                vehicle_crop=best_vehicle,   # full vehicle frame
                plate_crop=best_plate,       # plate crop (YOLO or heuristic)
            )
        except Exception:
            log.error("Challan gen failed track_id=%d.", track_id, exc_info=True)

        log.info(
            "E-Challan | vehicle=%s track_id=%d plate=%s frames_waited=%d "
            "plate_crop_available=%s",
            label, track_id, plate_text, count,
            "YES" if best_plate is not None else "NO",
        )

        state["best_frames"].clear(track_id)
        return plate_text, True   # ✅ committed

    current_best = voter.best(track_id) or ""
    log.debug(
        "ANPR accumulating track=%d frames=%d/%d plate_so_far=%s",
        track_id, count, CHALLAN_WAIT_FRAMES, current_best,
    )
    return current_best, False    # ⏳ waiting


# ──────────────────────────────────────────────────────────────────────────────
# Per-frame processing
# ──────────────────────────────────────────────────────────────────────────────
def process_frame(frame, results, model_names, state, plate_model):
    boxes = results[0].boxes
    if boxes is None or boxes.id is None:
        return

    # ── 1. Collect raw detections ──────────────────────────────────────────
    raw = []
    for i in range(len(boxes)):
        cls      = int(boxes.cls[i])
        conf     = float(boxes.conf[i])
        label    = model_names[cls]
        track_id = int(boxes.id[i])
        x1, y1, x2, y2 = map(int, boxes.xyxy[i])

        min_conf = HEAVY_CONFIDENCE if is_heavy_vehicle(label) else MIN_CONFIDENCE
        if conf < min_conf:
            continue

        raw.append({
            "box":      (x1, y1, x2, y2),
            "conf":     conf,
            "cls":      cls,
            "label":    label,
            "track_id": track_id,
        })

    # ── 2. Deduplicate ────────────────────────────────────────────────────
    dets = deduplicate_detections(raw)

    # ── 3. Occlusion lookup ───────────────────────────────────────────────
    all_boxes_in_frame = [d["box"] for d in dets]

    # ── 4. Process each detection ─────────────────────────────────────────
    occluded_count = 0
    voter          = state["voter"]

    for d in dets:
        track_id = d["track_id"]
        label    = d["label"]
        box      = d["box"]

        state["bbox_history"][track_id].append(box)
        smooth = smooth_box(state["bbox_history"][track_id])

        if track_id not in state["counted_ids"]:
            state["counted_ids"].add(track_id)
            state["total_vehicles"] += 1
            state["vehicle_sightings"].append({
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "vehicle":   label,
                "track_id":  track_id,
                "is_heavy":  is_heavy_vehicle(label),
            })

        if not is_heavy_vehicle(label):
            x1, y1, x2, y2 = smooth
            _draw_box(frame, (x1, y1), (x2, y2), COLOR_NORMAL)
            _draw_label(frame, label, (x1, y1 - 10), COLOR_NORMAL)
            continue

        # ── Occlusion ─────────────────────────────────────────────────────
        other_boxes = [b for b in all_boxes_in_frame if b != box]
        vis         = visible_ratio(box, other_boxes)
        is_occluded = vis < MIN_VISIBLE_RATIO

        if is_occluded:
            occluded_count += 1
            draw_vehicle(frame, smooth, label, occluded=True)
            continue

        if track_id not in state["violated_ids"] and \
           track_id not in state["heavy_ids"]:
            state["heavy_ids"].add(track_id)
            state["heavy_vehicle_count"] += 1

        # ── Already committed — just draw ─────────────────────────────────
        if track_id in state["violated_ids"]:
            plate = voter.best(track_id) or ""
            draw_violation(frame, smooth, label, plate)
            continue

        # ── Violation zone ────────────────────────────────────────────────
        if is_restricted_time():
            plate, issued = process_violation(
                frame, smooth, label, track_id, voter, state, plate_model)

            if issued:
                state["violated_ids"].add(track_id)
                state["violation_count"] += 1
                draw_violation(frame, smooth, label, plate)
            else:
                display = f"Reading... {plate}" if plate else "Reading..."
                draw_vehicle(frame, smooth, label,
                             plate=display, reading=True)

        else:
            # Outside restricted time — passive ANPR + best-frame capture
            anpr_crop    = _get_crop(frame, smooth)
            vehicle_crop = _get_vehicle_crop(frame, smooth)
            sharp        = is_sharp_enough(anpr_crop)

            if sharp:
                try:
                    plate_read = detect_number_plate(anpr_crop)
                    voter.add(track_id, plate_read)
                except Exception:
                    pass

            # FIX: Use three-tier extraction here too (not just in restricted zone)
            plate_crop = _get_best_plate_crop(vehicle_crop, anpr_crop, plate_model, sharp)
            state["best_frames"].update(track_id, vehicle_crop, plate_crop)
            state["best_frames"].update_plate_crop_if_missing(track_id, plate_crop)

            plate = voter.best(track_id) or ""
            draw_vehicle(frame, smooth, label, plate)

    state["occluded_heavy_count"] = occluded_count


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────
def track_video(video_path) -> None:
    log.info("Loading HV model: %s", MODEL_PATH)
    model = YOLO(MODEL_PATH)

    PLATE_MODEL_PATH = "models/npbest.pt"
    try:
        plate_model = YOLO(PLATE_MODEL_PATH)
        log.info("Plate model loaded: %s", PLATE_MODEL_PATH)
    except Exception:
        plate_model = None
        log.warning("Plate model not found — heuristic plate crops will be used.")

    log.warning("Clearing existing violation records.")
    clear_database()

    state = {
        "counted_ids":          set(),
        "heavy_ids":            set(),
        "violated_ids":         set(),
        "total_vehicles":       0,
        "heavy_vehicle_count":  0,
        "violation_count":      0,
        "occluded_heavy_count": 0,
        "voter":                PlateVoter(),
        "bbox_history":         defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW)),
        "anpr_frame_count":     {},
        "best_frames":          BestFrameStore(),
        "vehicle_sightings":    [],
    }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = 0
    log.info("Starting detection loop …")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                continue

            try:
                results = model.track(
                    frame,
                    persist=True,
                    tracker=TRACKER_CONFIG,
                    conf=HEAVY_CONFIDENCE,
                    iou=0.4,
                    agnostic_nms=True,
                    verbose=False,
                )
            except Exception:
                log.warning("Tracking failed on frame %d.", frame_count,
                            exc_info=True)
                continue

            process_frame(frame, results, model.names, state, plate_model)

            draw_hud(
                frame,
                state["total_vehicles"],
                state["heavy_vehicle_count"],
                state["violation_count"],
                state["occluded_heavy_count"],
            )

            cv2.imshow(WINDOW_TITLE, frame)
            if cv2.waitKey(1) == EXIT_KEY:
                log.info("ESC pressed — stopping.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        log.info(
            "Session complete — total=%d  heavy=%d  violations=%d",
            state["total_vehicles"],
            state["heavy_vehicle_count"],
            state["violation_count"],
        )
        try:
            export_to_excel()
            log.info("Excel report saved.")
        except Exception:
            log.error("Excel export failed.", exc_info=True)

        try:
            write_all_vehicles_sheet(state["vehicle_sightings"])
            log.info("All Vehicles sheet saved.")
        except Exception:
            log.error("All Vehicles sheet export failed.", exc_info=True)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description="Smart Traffic Violation Detector")
    p.add_argument("--video", type=str, default="0",
                   help="Video file path or 0 for webcam (default: 0)")
    return p.parse_args()


if __name__ == "__main__":
    args   = _parse_args()
    source = 0 if args.video == "0" else args.video
    track_video(source)