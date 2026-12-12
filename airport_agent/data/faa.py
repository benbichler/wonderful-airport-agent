"""Live FAA airport status: delays, ground stops, ground delay programs.

This is a snapshot of right now, so we show it as context but keep it out of
the score. One stormy afternoon shouldn't move a long-term investment ranking.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import requests

URL = "https://nasstatus.faa.gov/api/airport-status-information"
CACHE_SECONDS = 120

_last_fetch = {"at": 0.0, "data": None}


def fetch_all() -> dict:
    if _last_fetch["data"] and time.time() - _last_fetch["at"] < CACHE_SECONDS:
        return _last_fetch["data"]

    resp = requests.get(URL, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    events = []
    for delay_type in root.iter("Delay_type"):
        kind = (delay_type.findtext("Name") or "").strip()
        # Each event (ground stop, delay, closure...) has an <ARPT> child with the
        # airport code. The other fields differ by event type, so copy them all.
        for el in delay_type.iter():
            if el.find("ARPT") is None:
                continue
            event = {"type": kind}
            for child in el.iter():
                if child is not el and child.text and child.text.strip():
                    event[child.tag.lower()] = child.text.strip()
            events.append(event)

    data = {"updated": (root.findtext("Update_Time") or "").strip(), "events": events}
    _last_fetch.update(at=time.time(), data=data)
    return data


def status_for(codes: list[str]) -> dict:
    try:
        data = fetch_all()
    except Exception as e:
        return {"available": False, "error": f"FAA status unavailable: {e}"}

    result = {}
    for code in codes:
        events = [e for e in data["events"] if e.get("arpt", "").upper() == code.upper()]
        result[code] = events or "no active delays"
    return {"available": True, "faa_updated": data["updated"], "airports": result,
            "note": "Live snapshot, not used in the score."}
