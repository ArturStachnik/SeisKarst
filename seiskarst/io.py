"""
Input / output helpers so the two products are driven by FILES, never by editing
code. A site B deployment provides:

  * a folder of MiniSEED  -- one file per sensor (a 1- or 3-component recording),
  * a sensors CSV         -- id, east, north, elevation (any metric CRS, e.g. UTM),
  * a YAML config         -- channels, band, baseline window, thresholds.

Sensor identity: by default a sensor's id is the MiniSEED station code
(``trace.stats.station``); if that is empty the file stem is used. The id is what
links a recording to its row in the coordinates CSV.
"""
import os
import glob
import csv
import obspy


def load_config(path):
    """Load a YAML config into a dict. Falls back to JSON if PyYAML is absent."""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        import json
        return json.loads(text)


def find_recordings(data_dir, pattern="*.mseed"):
    """Return {sensor_id: filepath} for every MiniSEED file in ``data_dir``.

    sensor_id = the station code of the first trace, else the file stem.
    """
    out = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "**", pattern), recursive=True)):
        try:
            st = obspy.read(f, headonly=True)
        except Exception:
            continue
        sta = st[0].stats.station.strip()
        sid = sta if sta else os.path.splitext(os.path.basename(f))[0]
        out[sid] = f
    return out


def read_coords(csv_path):
    """Read a sensor-coordinate CSV.

    Expected columns (case-insensitive, in any order): id, east, north, elevation.
    Synonyms accepted: id/name/station; east/x/est; north/y/nord; elevation/alt/z.
    Returns {sensor_id: (east, north, elevation)}.
    """
    syn = {"id": {"id", "name", "station", "sensor", "id point"},
           "east": {"east", "x", "est", "easting", "lon_m"},
           "north": {"north", "y", "nord", "northing", "lat_m"},
           "elev": {"elevation", "alt", "altitude", "z", "depth"}}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        sniff = fh.read(2048); fh.seek(0)
        delim = ";" if sniff.count(";") > sniff.count(",") else ","
        rows = list(csv.reader(fh, delimiter=delim))
    header = [h.strip().lower() for h in rows[0]]

    def col(key):
        for i, h in enumerate(header):
            if h in syn[key]:
                return i
        raise ValueError(f"coordinates CSV missing a '{key}' column (have {header})")
    ci, ce, cn, cz = col("id"), col("east"), col("north"), col("elev")
    coords = {}
    for r in rows[1:]:
        if len(r) <= max(ci, ce, cn, cz) or not r[ci].strip():
            continue
        coords[r[ci].strip()] = (float(r[ce]), float(r[cn]), float(r[cz]))
    return coords
