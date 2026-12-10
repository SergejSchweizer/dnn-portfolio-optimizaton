"""Shared, validated record shapes for collected price data."""
from dataclasses import asdict, dataclass
from datetime import date
import math
from typing import NotRequired, TypedDict

from .config import END_DATE, FUNDS, START_DATE


@dataclass(frozen=True)
class PriceObservation:
    run_id: str
    date: date
    symbol: str
    adjusted_close: float | None

    def __post_init__(self):
        if not self.run_id:
            raise ValueError("run_id is required")
        if self.symbol not in FUNDS:
            raise ValueError(f"Unknown ETF symbol: {self.symbol}")
        if not START_DATE <= self.date <= END_DATE:
            raise ValueError("date is outside the test interval")
        if self.adjusted_close is not None and (
            not math.isfinite(float(self.adjusted_close)) or float(self.adjusted_close) <= 0
        ):
            raise ValueError("adjusted_close must be finite and positive or None")

    def to_dict(self):
        return asdict(self)


class Issue(TypedDict):
    symbol: str | None
    category: str
    message: str
    date: NotRequired[str]


class CollectionReport(TypedDict):
    run_id: str
    sample_role: str
    source: str
    retrieved_at_utc: str
    requested_interval: dict[str, str]
    source_interval: dict[str, str]
    symbols: dict[str, str]
    price_field: str
    adjustment_convention: str
    download_settings: dict[str, object]
    versions: dict[str, str]
    calendar: str
    status: str
    per_symbol: dict[str, dict[str, object]]
    issues: list[Issue]
    outputs: dict[str, str]
