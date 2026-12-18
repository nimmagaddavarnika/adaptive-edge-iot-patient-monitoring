"""Parser for the ESP32 serial line format (see firmware/combined_sensor.ino).

DATA,timestamp,finger,ir,bpm,avg_bpm,ax,ay,az,gx,gy,gz,ecgLeadsOff,ecgRaw,ecgSmoothed,buzzer,hrv
"""

FIELDS = [
    ("timestamp", int), ("finger", int), ("ir", int), ("bpm", float), ("avg_bpm", int),
    ("ax", int), ("ay", int), ("az", int), ("gx", int), ("gy", int), ("gz", int),
    ("ecg_leads_off", int), ("ecg_raw", int), ("ecg_smoothed", int),
    ("buzzer", int), ("hrv", float),
]
FIELD_NAMES = [name for name, _ in FIELDS]
EXPECTED_PARTS = len(FIELDS) + 1  # + the "DATA" tag


def parse_line(line: str) -> dict | None:
    """Return a record dict, or None for non-data / malformed / header lines."""
    line = line.strip()
    if not line.startswith("DATA,"):
        return None
    parts = line.split(",")
    if len(parts) != EXPECTED_PARTS:
        return None
    try:
        return {name: cast(float(v)) if cast is int else cast(v)
                for (name, cast), v in zip(FIELDS, parts[1:])}
    except ValueError:  # e.g. the header line "DATA,timestamp,finger,..."
        return None


def format_line(record: dict) -> str:
    """Inverse of parse_line — used by the simulator so it speaks the firmware protocol."""
    values = []
    for name, cast in FIELDS:
        v = record[name]
        values.append(f"{v:.2f}" if cast is float else str(int(v)))
    return "DATA," + ",".join(values)
