
import logging
from datetime import datetime, time
from typing import Optional

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration — edit these to change the restricted schedule
# ---------------------------------------------------------------------------

RESTRICTED_WINDOWS: list[tuple[str, int, int]] = [
    ("morning", 8,  14),
    ("evening", 14, 21),   
]


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _current_window(hour: Optional[int] = None) -> Optional[str]:
    
    h = hour if hour is not None else datetime.now().hour
    for name, start, end in RESTRICTED_WINDOWS:
        if start <= h < end:
            return name
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def is_restricted_time(hour: Optional[int] = None) -> bool:
   
    window = _current_window(hour)

    if window:
        log.debug("Restricted window active: %s (hour=%d)",
                  window, hour if hour is not None else datetime.now().hour)
        return True

    log.debug("No restriction active (hour=%d)",
              hour if hour is not None else datetime.now().hour)
    return False


def active_window_name() -> Optional[str]:
    
    return _current_window()