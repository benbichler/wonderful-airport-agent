"""Small synthetic T-100-shaped dataset with known properties, for tests and offline demo."""
import pandas as pd

# airport: (state, base monthly pax 2019, growth per year, load factor, seats/dep, ground min)
AIRPORTS = {
    "HOT": ("MA", 400_000, 0.06, 0.90, 180, 40),   # full, growing, congested
    "MID": ("CT", 150_000, 0.02, 0.80, 140, 30),
    "COLD": ("VT", 60_000, -0.03, 0.65, 90, 22),  # empty, shrinking
    "HUB": ("CA", 900_000, 0.03, 0.86, 170, 38),
}

def make_segments(last_year: int = 2025) -> pd.DataFrame:
    rows = []
    for y in range(2019, last_year + 1):
        for mth in range(1, 13):
            for apt, (st, base, g, lf, spd, gm) in AIRPORTS.items():
                pax = base * (1 + g) ** (y - 2019)
                for dest, dist, share in [("XSH", 400, 0.5), ("XMD", 1500, 0.4), ("XLG", 3500, 0.1)]:
                    p = pax * share
                    seats = p / lf
                    deps = seats / spd
                    rows.append(dict(year=y, month=mth, origin=apt, dest=dest, origin_state=st, dest_country="US",
                                     carrier="ZZ", service="passenger", departures_scheduled=deps * 1.01,
                                     departures_performed=deps, seats=seats, passengers=p, freight_lbs=0.0,
                                     distance_mi=float(dist), ramp_minutes=deps * (dist / 8 + gm),
                                     air_minutes=deps * dist / 8))
            # cargo flights out of HUB on a long route
            rows.append(dict(year=y, month=mth, origin="HUB", dest="XCG", origin_state="CA", dest_country="JP",
                             carrier="CC", service="cargo", departures_scheduled=300, departures_performed=300,
                             seats=0.0, passengers=0.0, freight_lbs=3e7, distance_mi=5000.0,
                             ramp_minutes=300 * 650, air_minutes=300 * 620))
    return pd.DataFrame(rows)


# airport: (NAS delay share, weather disruption share, taxi-out minutes)
DELAYS = {"HOT": (0.12, 0.01, 22), "MID": (0.06, 0.01, 16), "COLD": (0.03, 0.04, 12), "HUB": (0.09, 0.01, 20)}


def make_ontime() -> pd.DataFrame:
    rows = []
    for mth in range(1, 13):
        for apt, (nas, wx, taxi) in DELAYS.items():
            n = 1000
            rows.append(dict(airport=apt, year=2025, month=mth, scheduled=n, departed=n, dep_delayed=n * 0.2,
                             taxi_out_minutes=n * taxi, weather_cancelled=0, nas_cancelled=0,
                             arrivals=n, nas_delayed=n * nas, weather_delayed=n * wx))
    return pd.DataFrame(rows)
