"""Data sources. FETCHERS maps a --satellites group to the fetchers that serve it."""
from .cdse import CdseFetcher
from .eumetsat import EumetsatFetcher
from .impactmesh import ImpactMeshFetcher
from ..config import PRODUCTS

FETCHERS = {
    "S1": [ImpactMeshFetcher(PRODUCTS["SAR/IMRTC"]), CdseFetcher(PRODUCTS["SAR/VVVH"])],
    "S2": [ImpactMeshFetcher(PRODUCTS["MSI/IML2A"]), CdseFetcher(PRODUCTS["MSI/RGB"])],
    "S3": [CdseFetcher(PRODUCTS["OLCI/RGB"]), CdseFetcher(PRODUCTS["SLSTR/BT37"])],
    "GEO": [EumetsatFetcher()],
    "LABEL": [ImpactMeshFetcher(PRODUCTS["EMS/BURNMASK"]), ImpactMeshFetcher(PRODUCTS["COPDEM/ELEVATION"])],
}
