"""Session timing ("killzones") for NSE, expressed in IST.

ICT's original killzones target FX/US sessions. For NSE index options
(09:15-15:30 IST) we use locally meaningful windows. The opening drive and the
final power hour are typically the highest-probability scalping windows; the
midday lull is low-probability and excluded by default.

Candle timestamps are stored in UTC; we convert to IST (UTC+5:30) for the test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional, Tuple

IST = timezone(timedelta(hours=5, minutes=30))

# name -> (start, end) in IST
DEFAULT_KILLZONES: Dict[str, Tuple[time, time]] = {
    "open_drive": (time(9, 15), time(9, 45)),
    "morning": (time(9, 45), time(11, 0)),
    "midday": (time(11, 0), time(13, 0)),      # low-prob, off by default
    "afternoon": (time(13, 0), time(14, 30)),
    "power_hour": (time(14, 30), time(15, 15)),
}


@dataclass
class KillzoneConfig:
    zones: Dict[str, Tuple[time, time]] = field(
        default_factory=lambda: dict(DEFAULT_KILLZONES)
    )
    # Only these windows are tradable when `enforce` is True.
    allowed: List[str] = field(
        default_factory=lambda: ["open_drive", "morning", "afternoon", "power_hour"]
    )
    enforce: bool = True


def _to_ist(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(IST)


def active_killzone(ts: datetime, cfg: Optional[KillzoneConfig] = None) -> Optional[str]:
    """Return the name of the killzone containing `ts`, or None."""
    cfg = cfg or KillzoneConfig()
    local = _to_ist(ts).time()
    for name, (start, end) in cfg.zones.items():
        if start <= local < end:
            return name
    return None


def in_killzone(ts: datetime, cfg: Optional[KillzoneConfig] = None) -> bool:
    """True if `ts` falls in an allowed killzone (or enforcement is off)."""
    cfg = cfg or KillzoneConfig()
    if not cfg.enforce:
        return True
    name = active_killzone(ts, cfg)
    return name is not None and name in cfg.allowed
