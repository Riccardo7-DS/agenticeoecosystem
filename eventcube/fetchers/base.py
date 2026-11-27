"""What every data source provides: a list of acquisitions inside the event window, and the raster of one of them."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ..config import Product
from ..event import Event


@dataclass(frozen=True)
class Acquisition:
    """One image to produce: a product of one satellite at one time."""
    product: Product
    satellite: str               # file-name field, e.g. "S2A", "MSG4"
    time: datetime               # sensing time (UTC)
    source_ids: tuple[str, ...] = ()     # source product identifiers this image is made from
    orbit: str = ""              # "ASCENDING" / "DESCENDING" for polar orbiters


class Fetcher(ABC):
    """A data source. search() is cheap and lists what exists; fetch() downloads one acquisition onto its target grid."""

    @abstractmethod
    def search(self, event: Event, start: datetime, end: datetime) -> list[Acquisition]:
        """Acquisitions of this source over the event between start and end (UTC)."""

    @abstractmethod
    def fetch(self, event: Event, acquisition: Acquisition) -> np.ndarray:
        """float32 array (band, y, x) on event.grid(acquisition.product); NaN where there is no data."""
