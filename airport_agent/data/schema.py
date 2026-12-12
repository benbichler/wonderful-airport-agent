# Columns every data source is mapped to, so the scoring code never depends on
# where the data came from. One row = one month, one carrier, one route.
SEGMENT_COLUMNS = {
    "year": "int",
    "month": "int",
    "origin": "str",
    "dest": "str",
    "origin_state": "str",   # empty for foreign airports
    "dest_country": "str",
    "carrier": "str",
    "service": "str",        # "passenger" or "cargo"
    "departures_scheduled": "float",
    "departures_performed": "float",
    "seats": "float",
    "passengers": "float",
    "freight_lbs": "float",
    "distance_mi": "float",
    "ramp_minutes": "float",  # gate to gate, summed over all departures
    "air_minutes": "float",   # wheels up to wheels down, summed
}

# BTS service class: F/L carry passengers, G/P are all-cargo flights.
PASSENGER_CLASSES = {"F", "L"}
CARGO_CLASSES = {"G", "P"}

REGIONS = {
    "new england": ["ME", "NH", "VT", "MA", "RI", "CT"],
    "mid-atlantic": ["NY", "NJ", "PA"],
    "southeast": ["DE", "MD", "DC", "VA", "WV", "NC", "SC", "GA", "FL"],
    "midwest": ["OH", "MI", "IN", "IL", "WI", "MN", "IA", "MO", "ND", "SD", "NE", "KS"],
    "south central": ["KY", "TN", "AL", "MS", "AR", "LA", "OK", "TX"],
    "mountain": ["MT", "ID", "WY", "CO", "NM", "AZ", "UT", "NV"],
    "pacific": ["WA", "OR", "CA", "AK", "HI"],
    "california": ["CA"],
}
