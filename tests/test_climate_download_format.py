"""fetch_era5_land lets the model ask for an unzipped file, and changes nothing by default."""
import asyncio
import importlib.util
from pathlib import Path

import pytest

for module in ("xarray", "cdsapi", "rioxarray", "fastmcp"):
    pytest.importorskip(module)

# Loaded from its file: the servers package imports every other server's dependencies.
SOURCE = Path(__file__).resolve().parents[1] / "src/agenticeoecosystem/servers/climate/server.py"
spec = importlib.util.spec_from_file_location("climate_server_under_test", SOURCE)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


@pytest.mark.parametrize("options, expected", [
    ({}, None), ({"download_format": "unarchived"}, "unarchived"), ({"download_format": "zip"}, "zip")])
def test_download_format_is_sent_only_when_chosen(monkeypatch, options, expected):
    sent = {}

    async def fetch(dataset, request, output_filename):
        sent.update(request)
        return "ok"

    monkeypatch.setattr(server, "_internal_fetch_and_inspect", fetch)
    arguments = {"variable": "total_precipitation", "year": "2023", "month": "01", **options}
    asyncio.run(server.mcp.call_tool("fetch_era5_land", arguments))
    assert sent["data_format"] == "netcdf"
    assert sent.get("download_format") == expected
