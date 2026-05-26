import logging
import re
import os
import time
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
PLATE_MODEL_PATH   = "models/npbest.pt"
OCR_MIN_CONFIDENCE = 0.30
PLATE_UPSCALE_W    = 640
USE_GPU            = False
VOTER_WINDOW       = 30
DEBUG_CROPS        = False
DEBUG_DIR          = "debug_crops"

PLATE_MIN_ASPECT   = 1.8
PLATE_MAX_ASPECT   = 7.0
PLATE_MIN_W        = 60
PLATE_MIN_H        = 15
PLATE_YOLO_CONF    = 0.40

# ── Garbage text filter ───────────────────────────────────────────────────────
# FIX 1: Use \b word boundaries so "NON" doesn't block plates like "MH43CM0359"
# and match whole words only — "NONRTRANSPORT" was blocking valid plates
_GARBAGE_WORDS = re.compile(
    r'\b(TRANSPORT|SCHOOL|AMBULANCE|POLICE|FIRESERVICE|ASHOK|LEYLAND|'
    r'VOLVO|EICHER|BHARAT|BENZ|CARGO|DIESEL|PETROL|PERMIT|'
    r'ENGINE|CAUTION|DANGER|GOVERNMENT|KMPH|WARNING|'
    r'NOTICE|PARKING|RESERVED|NONTRANSPORT|SCHOOLBUS)\b',
    re.IGNORECASE,
)

# ── Indian Plate Regex ────────────────────────────────────────────────────────
_PATTERNS = [
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{4}$'),   # DL01AB1234
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{2}[0-9]{4}$'),      # HR26CQ6869
    re.compile(r'^[A-Z]{2}[0-9][A-Z][A-Z]{1,2}[0-9]{4}$'),  # DL7CD5017
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{3,4}$'),  # short
    re.compile(r'^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$'),          # BH series
    re.compile(r'^[A-Z]{2}[0-9]{2}[A-Z][0-9]{4}$'),         # AP10A0658
]
_LENIENT = re.compile(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$')

# ── Char substitution ─────────────────────────────────────────────────────────
# FIX 2: Split into TWO tables — one for digit positions, one for letter positions
# The old single DIGIT_SUBS had "D":"0" and "U":"0" which broke state codes
# like DL (Delhi), UP (Uttar Pradesh), etc.

# Used ONLY at digit positions (district code pos 2,3 and serial number last 4)
DIGIT_POS_SUBS = {
    "O": "0", "I": "1", "S": "5", "B": "8", "G": "6",
    "Z": "2", "Q": "0", "T": "7", "J": "1", "L": "1",
    "U": "0", "D": "0",   # safe here — digits can't be D or U
}

# Used ONLY at letter positions (state code pos 0,1 and series code middle)
LETTER_POS_SUBS = {
    "0": "O", "1": "I", "5": "S", "8": "B",
    "6": "G", "2": "Z", "7": "T",
    # Do NOT include digit→letter subs that break valid state letters
}

# Keep old names for backward compat with any external references
DIGIT_SUBS  = DIGIT_POS_SUBS
LETTER_SUBS = LETTER_POS_SUBS

# ── Lazy singletons ───────────────────────────────────────────────────────────
_plate_model             = None
_easy_reader             = None
_fast_ocr                = None
_paddle_ocr              = None
_fast_ocr_unavailable    = False
_paddle_ocr_unavailable  = False
_easy_reader_unavailable = False


def _get_model():
    global _plate_model
    if _plate_model is None:
        _plate_model = YOLO(PLATE_MODEL_PATH)
    return _plate_model


def _get_fast_plate():
    """
    fast-plate-ocr v1.1.0 exports LicensePlateRecognizer.
    Confirmed by: python -c "import fast_plate_ocr; print(dir(fast_plate_ocr))"
    → ['LicensePlateRecognizer', 'PlatePrediction', 'core', 'inference']
    """
    global _fast_ocr, _fast_ocr_unavailable
    if _fast_ocr_unavailable:
        return None
    if _fast_ocr is None:
        try:
            from fast_plate_ocr import LicensePlateRecognizer   # ✅ CORRECT CLASS
            _fast_ocr = LicensePlateRecognizer(
                "global-plates-mobile-vit-v2-model",
                device="cpu",
            )
            log.info("fast-plate-ocr ready (LicensePlateRecognizer).")
        except Exception as e:
            log.warning("fast-plate-ocr unavailable: %s", e)
            _fast_ocr_unavailable = True
    return _fast_ocr


def _get_paddle():
    """
    PaddleOCR v3.x compatible.
    v3 removed: show_log, use_gpu, det_db_score_mode, rec_algorithm
    v3 added:   logging_level (use logging.WARNING to suppress output)
    """
    global _paddle_ocr, _paddle_ocr_unavailable
    if _paddle_ocr_unavailable:
        return None
    if _paddle_ocr is None:
        try:
            import logging as _logging
            from paddleocr import PaddleOCR
            import inspect

            # Detect which args this version actually accepts
            valid_params = set(inspect.signature(PaddleOCR.__init__).parameters)

            kwargs = {"use_angle_cls": False, "lang": "en"}

            # v2 params
            if "show_log"           in valid_params:
                kwargs["show_log"]           = False
            if "use_gpu"            in valid_params:
                kwargs["use_gpu"]            = USE_GPU
            if "det_db_score_mode"  in valid_params:
                kwargs["det_db_score_mode"]  = "slow"
            if "rec_algorithm"      in valid_params:
                kwargs["rec_algorithm"]      = "SVTR_LCNet"

            # v3 params
            if "logging_level"      in valid_params:
                kwargs["logging_level"]      = _logging.WARNING

            _paddle_ocr = PaddleOCR(**kwargs)
            log.info("PaddleOCR ready.")
        except Exception as e:
            log.warning("PaddleOCR unavailable: %s", e)
            _paddle_ocr_unavailable = True
    return _paddle_ocr


def _get_easy():
    global _easy_reader, _easy_reader_unavailable
    if _easy_reader_unavailable:
        return None
    if _easy_reader is None:
        try:
            import easyocr
            _easy_reader = easyocr.Reader(["en"], gpu=USE_GPU, recognizer=True)
            log.info("EasyOCR ready.")
        except Exception as e:
            log.warning("EasyOCR unavailable: %s", e)
            _easy_reader_unavailable = True
    return _easy_reader


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _is_garbage(text: str) -> bool:
    if not text:
        return True
    # FIX 3: Only match whole words — old regex matched "NON" inside "MH43CM0359"
    # because "NON" appeared in merged garbage strings like "NONTRANSPORT"
    # Now we use \b boundaries so partial matches inside plate strings are ignored
    if _GARBAGE_WORDS.search(text):
        return True
    clean = re.sub(r'[^A-Z0-9]', '', text.upper())
    if len(clean) > 12:
        return True
    if len(clean) < 4:
        return True
    return False


def _is_valid(text: str) -> bool:
    if not text or len(text) < 6:
        return False
    return any(p.match(text) for p in _PATTERNS)


def _is_partial(text: str) -> bool:
    if not text or len(text) < 5:
        return False
    return bool(_LENIENT.match(text))


def _clean(raw: str) -> str:
    """
    Position-aware char correction for Indian plates.

    FIX 4: Use position-specific substitution tables.
    Old code used a single DIGIT_SUBS for ALL positions which caused:
      - "MH43CM0359" → "HH43CH0359"  (M treated as digit-like at pos 0)
      - "MH14LL0646" → "MH14IL1064"  (L→1 at series letter position)

    Indian plate structure:
      [0,1]     = state code    → MUST be letters  (MH, DL, HR, AP, TS...)
      [2,3]     = district code → MUST be digits   (14, 43, 26...)
      [4..n-4]  = series code   → MUST be letters  (LL, CM, CQ, AB...)
      [n-4..n]  = serial no.    → MUST be digits   (0646, 0359, 6869...)
    """
    s = re.sub(r'[^A-Z0-9]', '', raw.upper())
    if len(s) < 6:
        return s

    result = list(s)
    n      = len(result)

    # Pos 0, 1 → state code — must be LETTERS
    # Use LETTER_POS_SUBS: converts digits that look like letters (0→O, 1→I...)
    for i in [0, 1]:
        if i < n and result[i].isdigit():
            result[i] = LETTER_POS_SUBS.get(result[i], result[i])

    # Pos 2, 3 → district code — must be DIGITS
    # Use DIGIT_POS_SUBS: converts letters that look like digits (O→0, I→1, L→1...)
    for i in [2, 3]:
        if i < n and result[i].isalpha():
            result[i] = DIGIT_POS_SUBS.get(result[i], result[i])

    # Last 4 → serial number — must be DIGITS
    # Safe to use aggressive DIGIT_POS_SUBS (L→1, U→0, D→0 etc.)
    for i in range(max(0, n - 4), n):
        if result[i].isalpha():
            result[i] = DIGIT_POS_SUBS.get(result[i], result[i])

    # Middle (pos 4 to n-4) → series code — must be LETTERS
    # Only convert digit chars that look like letters (0→O, 1→I...)
    # Do NOT use aggressive subs here — LL, CM, AB are valid series codes
    mid_end = max(0, n - 4)
    for i in range(4, mid_end):
        if result[i].isdigit():
            result[i] = LETTER_POS_SUBS.get(result[i], result[i])

    return "".join(result)


def _merge_tokens(tokens: list[str]) -> str:
    """
    Join tokens and find best plate substring.

    FIX 5: Try each token individually first before merging.
    Old code concatenated ALL tokens immediately, creating long garbage strings
    like 'TC05ODLTCDSOITDL...' which confused the sliding window.
    Now: single token → adjacent pair → full merge (fallback only).
    """
    # Strip to alphanumeric only, drop empty and garbage tokens
    clean_tokens = []
    for t in tokens:
        c = re.sub(r'[^A-Z0-9]', '', t.upper())
        if 4 <= len(c) <= 12:   # plate chars are between 4–12
            clean_tokens.append(c)

    if not clean_tokens:
        # Fallback: use original merge if all tokens filtered out
        merged = "".join(re.sub(r'[^A-Z0-9]', '', t.upper()) for t in tokens)
        for length in [10, 9, 8, 7, 6]:
            for start in range(len(merged) - length + 1):
                candidate = merged[start:start + length]
                cleaned   = _clean(candidate)
                if _is_valid(cleaned):
                    return cleaned
        for start in range(min(4, len(merged))):
            candidate = merged[start:]
            if _is_valid(candidate) or _is_partial(candidate):
                return candidate
        return merged

    # Pass 1 — try each token individually (best quality, no merging noise)
    for token in clean_tokens:
        cleaned = _clean(token)
        if _is_valid(cleaned):
            return cleaned

    # Pass 2 — try adjacent token pairs
    for i in range(len(clean_tokens) - 1):
        combined = clean_tokens[i] + clean_tokens[i + 1]
        for length in [10, 9, 8, 7, 6]:
            for start in range(len(combined) - length + 1):
                candidate = combined[start:start + length]
                cleaned   = _clean(candidate)
                if _is_valid(cleaned):
                    return cleaned

    # Pass 3 — full merge sliding window (original logic, last resort)
    merged = "".join(clean_tokens)
    for length in [10, 9, 8, 7, 6]:
        for start in range(len(merged) - length + 1):
            candidate = merged[start:start + length]
            cleaned   = _clean(candidate)
            if _is_valid(cleaned):
                return cleaned

    # Fallback offsets
    for start in range(min(4, len(merged))):
        candidate = merged[start:]
        if _is_valid(candidate) or _is_partial(candidate):
            return candidate

    return merged


def _strip_logo_region(plate_bgr: np.ndarray) -> np.ndarray:
    """Remove HSRP/maker logo from left edge."""
    h, w        = plate_bgr.shape[:2]
    left_region = plate_bgr[:, :w // 5]
    gray        = cv2.cvtColor(left_region, cv2.COLOR_BGR2GRAY)
    _, thresh   = cv2.threshold(gray, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect        = cw / max(ch, 1)
        area_ratio    = (cw * ch) / (h * (w // 5))
        if 0.6 < aspect < 1.6 and area_ratio > 0.20:
            logo_right = x + cw
            if logo_right > w * 0.15:
                return plate_bgr
            return plate_bgr[:, logo_right:]
    return plate_bgr


def _preprocess_variants(plate_img: np.ndarray) -> list[np.ndarray]:
    """Generate 7 image variants for OCR robustness."""
    h, w = plate_img.shape[:2]
    if w < PLATE_UPSCALE_W:
        scale     = PLATE_UPSCALE_W / w
        plate_img = cv2.resize(plate_img,
                               (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_LANCZOS4)

    gray     = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

    adaptive     = cv2.adaptiveThreshold(denoised, 255,
                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                       cv2.THRESH_BINARY, 15, 4)
    _, otsu      = cv2.threshold(denoised, 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv_adaptive = cv2.bitwise_not(adaptive)
    kernel       = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    morph        = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel)
    sharp_k      = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened    = cv2.filter2D(adaptive, -1, sharp_k)

    # 0=BGR original, 1=adaptive, 2=otsu, 3=clahe, 4=inverted, 5=morph, 6=sharp
    return [plate_img, adaptive, otsu, enhanced,
            inv_adaptive, morph, sharpened]


# ═══════════════════════════════════════════════════════════════════════════════
# OCR engines
# ═══════════════════════════════════════════════════════════════════════════════
def _ocr_fast_plate(bgr_img: np.ndarray) -> list[tuple[str, float]]:
    ocr = _get_fast_plate()
    if ocr is None:
        return []
    try:
        results = ocr.run(bgr_img)
        out = []
        for r in (results or []):
            text = str(r).strip() if r else ""
            if text and not _is_garbage(text):
                out.append((text, 0.9))
        return out
    except Exception as e:
        log.debug("fast-plate-ocr error: %s", e)
        return []


def _ocr_paddle(gray_img: np.ndarray) -> list[tuple[str, float]]:
    """PaddleOCR v3.x — handles both old and new output formats."""
    ocr = _get_paddle()
    if ocr is None:
        return []
    try:
        result = ocr.ocr(gray_img, cls=False)
        out = []
        if result and result[0]:
            for line in result[0]:
                if not line:
                    continue
                try:
                    # v2 format: [[box], [text, conf]]
                    # v3 format: [[box], [text, conf]] (same but sometimes nested)
                    text_info = line[1]
                    if isinstance(text_info, (list, tuple)):
                        text = str(text_info[0])
                        conf = float(text_info[1]) if len(text_info) > 1 else 0.5
                    else:
                        text = str(text_info)
                        conf = 0.5
                    if not _is_garbage(text):
                        out.append((text, conf))
                except Exception:
                    continue
        return out
    except Exception as e:
        log.debug("PaddleOCR error: %s", e)
        return []


def _ocr_easy(gray_img: np.ndarray) -> list[tuple[str, float]]:
    ocr = _get_easy()
    if ocr is None:
        return []
    try:
        result = ocr.readtext(gray_img, detail=1, paragraph=False)
        return [
            (text, float(conf))
            for (_, text, conf) in result
            if not _is_garbage(text)
        ]
    except Exception as e:
        log.debug("EasyOCR error: %s", e)
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Candidate scoring
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class Candidate:
    text:    str
    score:   float
    is_full: bool


def _score_candidate(text: str, conf: float) -> Candidate:
    full    = _is_valid(text)
    partial = _is_partial(text)
    if full:
        score = 1000.0 + conf
    elif partial:
        score = 500.0 + len(text) * 10 + conf
    else:
        score = 0.0
    return Candidate(text=text, score=score, is_full=full)


def _best_candidate(candidates: list[Candidate]) -> str | None:
    if not candidates:
        return None
    best = max(candidates, key=lambda c: c.score)
    return best.text if best.score > 0 else None


# ═══════════════════════════════════════════════════════════════════════════════
# Debug
# ═══════════════════════════════════════════════════════════════════════════════
def _save_debug(images: dict[str, np.ndarray]) -> None:
    if not DEBUG_CROPS:
        return
    os.makedirs(DEBUG_DIR, exist_ok=True)
    ts = int(time.time() * 1000)
    for name, img in images.items():
        cv2.imwrite(f"{DEBUG_DIR}/{name}_{ts}.jpg", img)


# ═══════════════════════════════════════════════════════════════════════════════
# PlateVoter
# ═══════════════════════════════════════════════════════════════════════════════
class PlateVoter:
    """
    Multi-frame voter.
    Collects plate reads across frames and returns the most reliable result.
    Exposes has_valid() so botsort_tracker knows when to commit a challan.
    """

    def __init__(self, window: int = VOTER_WINDOW):
        self._buf:    dict[int, list[str]] = {}
        self._window  = window

    def add(self, track_id: int, plate: str | None) -> None:
        if not plate or _is_garbage(plate):
            return
        buf = self._buf.setdefault(track_id, [])
        buf.append(plate)
        if len(buf) > self._window:
            buf.pop(0)

    def best(self, track_id: int) -> str | None:
        buf = self._buf.get(track_id, [])
        if not buf:
            return None

        # Priority 1 — any full valid plate (most frequent wins)
        full = [p for p in buf if _is_valid(p)]
        if full:
            winner, _ = Counter(full).most_common(1)[0]
            return winner

        # Priority 2 — partial plate seen 2+ times
        partial = [p for p in buf if _is_partial(p)]
        if partial:
            winner, count = Counter(partial).most_common(1)[0]
            if count >= 2:
                return winner

        # Priority 3 — any single partial read
        if partial:
            return Counter(partial).most_common(1)[0][0]

        return None

    def has_valid(self, track_id: int) -> bool:
        """True if we have at least one full valid plate read for this track."""
        return any(_is_valid(p) for p in self._buf.get(track_id, []))

    def frame_count(self, track_id: int) -> int:
        """How many plate reads have been collected for this track."""
        return len(self._buf.get(track_id, []))

    def clear(self, track_id: int) -> None:
        self._buf.pop(track_id, None)


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════
def detect_number_plate(vehicle_crop: np.ndarray) -> str | None:
    """
    Full ANPR pipeline on a vehicle crop image.
    Returns plate string or None.

    Pipeline:
        1. YOLOv8 plate detector
        2. Logo stripper
        3. 7 preprocessing variants
        4. 3 OCR engines (fast-plate → paddle → easyocr)
        5. Token merger with sliding window
        6. Position-aware char correction
        7. Candidate scorer
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return None

    try:
        plate_results = _get_model()(
            vehicle_crop,
            conf=PLATE_YOLO_CONF,
            verbose=False,
        )[0]
    except Exception:
        log.error("Plate YOLO failed.", exc_info=True)
        return None

    if not plate_results.boxes:
        return None

    all_candidates: list[Candidate] = []

    for box in plate_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pw, ph = x2 - x1, y2 - y1

        # Geometry filter
        if pw < PLATE_MIN_W or ph < PLATE_MIN_H:
            continue
        aspect = pw / max(ph, 1)
        if not (PLATE_MIN_ASPECT <= aspect <= PLATE_MAX_ASPECT):
            continue

        plate_crop = vehicle_crop[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue

        plate_clean = _strip_logo_region(plate_crop)
        variants    = _preprocess_variants(plate_clean)

        _save_debug({
            "raw":      plate_crop,
            "stripped": plate_clean,
            "adaptive": variants[1],
            "otsu":     variants[2],
            "clahe":    variants[3],
        })

        raw_hits: list[tuple[str, float]] = []

        # Engine 1 — fast-plate-ocr (best if available)
        raw_hits += _ocr_fast_plate(variants[0])

        # Engines 2 & 3 — paddle + easyocr on all variants
        for i, variant_img in enumerate(variants[1:], start=1):
            raw_hits += _ocr_paddle(variant_img)
            raw_hits += _ocr_easy(variant_img)

            # Early exit — stop as soon as we get a valid plate
            good = [h[0] for h in raw_hits if h[1] >= OCR_MIN_CONFIDENCE]
            if good:
                merged  = _merge_tokens(good)
                cleaned = _clean(merged)
                if _is_valid(cleaned):
                    log.info("Early exit variant %d: %s", i, cleaned)
                    return cleaned

        # Final merge strategy
        good_hits = [h[0] for h in raw_hits if h[1] >= OCR_MIN_CONFIDENCE]
        if good_hits:
            merged  = _merge_tokens(good_hits)
            cleaned = _clean(merged)
            if not _is_garbage(cleaned):
                log.info("Merged candidate: %s", cleaned)
                cand = _score_candidate(cleaned, 0.8)
                all_candidates.append(cand)
                if cand.is_full:
                    return cleaned

        # Score individually as fallback
        for raw_text, conf in raw_hits:
            if conf < OCR_MIN_CONFIDENCE:
                continue
            stripped = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
            if _is_garbage(raw_text) or len(stripped) < 5:
                continue
            cleaned = _clean(stripped)
            cand    = _score_candidate(cleaned, conf)
            if cand.score > 0:
                all_candidates.append(cand)

    result = _best_candidate(all_candidates)
    if result:
        log.info("Best candidate: %s", result)
    else:
        log.debug("No plate readable from crop.")
    return result