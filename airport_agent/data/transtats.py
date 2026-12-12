"""Download BTS T-100 Segment (All Carriers) yearly exports from TranStats.

TranStats has no REST API for route-level T-100, only an ASP.NET download form,
so we submit that form the same way a browser does.
"""
from __future__ import annotations

import re
from pathlib import Path

import requests

from ..config import RAW_DIR

URL = "https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FMG&QO_fu146_anzr=Nv4%20Pn44vr45"

COLUMNS = [
    "YEAR", "MONTH", "ORIGIN", "ORIGIN_STATE_ABR", "DEST", "DEST_COUNTRY",
    "UNIQUE_CARRIER", "CLASS", "DEPARTURES_SCHEDULED", "DEPARTURES_PERFORMED",
    "SEATS", "PASSENGERS", "FREIGHT", "DISTANCE", "RAMP_TO_RAMP", "AIR_TIME",
]


def file_for(year: int) -> Path:
    return RAW_DIR / f"t100_segment_all_carriers_{year}.zip"


def download_year(year: int, session: requests.Session | None = None) -> Path:
    session = session or requests.Session()
    page = session.get(URL, timeout=60)
    page.raise_for_status()

    # ASP.NET rejects the POST unless we send back the page's hidden state fields.
    form = _hidden_fields(page.text)
    form.update({
        "cboGeography": "All",
        "cboYear": str(year),
        "cboPeriod": "All",
        "chkDownloadZip": "on",
        "btnDownload": "Download",
    })
    form.update({col: "on" for col in COLUMNS})

    resp = session.post(URL, data=form, timeout=600)
    resp.raise_for_status()
    if not resp.content.startswith(b"PK"):  # zip magic bytes
        raise RuntimeError(f"TranStats did not return a zip for {year}")

    path = file_for(year)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path


def _hidden_fields(html: str) -> dict[str, str]:
    fields = {}
    for tag in re.findall(r'<input[^>]+type="hidden"[^>]*>', html, flags=re.I):
        name = re.search(r'name="([^"]+)"', tag)
        value = re.search(r'value="([^"]*)"', tag)
        if name:
            fields[name.group(1)] = value.group(1) if value else ""
    return fields
