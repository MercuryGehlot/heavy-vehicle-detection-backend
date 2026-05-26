

import logging

log = logging.getLogger(__name__)


HEAVY_VEHICLES: frozenset[str] = frozenset({
    "truck",
    "bus",
    "tractor",
    "trailer",
    "tanker",
})



# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def is_heavy_vehicle(label: str) -> bool:
   
    normalised = label.lower()
    
    result = normalised in HEAVY_VEHICLES
    if result:
        log.debug("Heavy vehicle detected: %s", label)
    return result


def get_heavy_vehicle_labels() -> list[str]:
    """Return a sorted list of all heavy vehicle labels in the filter."""
    return sorted(HEAVY_VEHICLES)