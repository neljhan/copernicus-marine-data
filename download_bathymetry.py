#!/usr/bin/env python3

import gzip
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

MIN_LAT = float(os.getenv("MIN_LAT", "-14"))
MAX_LAT = float(os.getenv("MAX_LAT", "2"))
MIN_LON = float(os.getenv("MIN_LON", "141"))
MAX_LON = float(os.getenv("MAX_LON", "160"))

GEBCO_VERSION = "GEBCO_2026"

OPENDAP_URL = (
    "https://dap.ceda.ac.uk/thredds/dodsC/"
    "bodc/gebco/global/gebco_2026/ice_surface_elevation/netcdf/GEBCO_2026.nc"
)

OUTPUT_FILE = Path("bathymetry.json.gz")
TEMP_FILE = Path("bathymetry.json.gz.tmp")


def validate_gzip_json(filepath):

    print("Validating compressed JSON...")

    with gzip.open(filepath, "rt", encoding="utf-8") as gz:
        data = json.load(gz)

    bathy = data["datasets"]["bathymetry"]
    elevation = bathy["variables"]["elevation"]
    dimensions = bathy["dimensions"]

    if len(elevation["values"]) != dimensions["lat"]:
        raise ValueError("Latitude dimension mismatch")

    if any(
        len(row) != dimensions["lon"]
        for row in elevation["values"]
    ):
        raise ValueError("Longitude dimension mismatch")

    if "attributes" not in bathy:
        raise ValueError("Missing bathymetry attributes")

    print("JSON VALIDATION SUCCESSFUL")


def main():

    print("GEBCO BATHYMETRY DOWNLOADER")
    print("Latitude:", MIN_LAT, "to", MAX_LAT)
    print("Longitude:", MIN_LON, "to", MAX_LON)

    if not (-90 <= MIN_LAT < MAX_LAT <= 90):
        raise ValueError("Invalid latitude coverage")

    if not (-180 <= MIN_LON < MAX_LON <= 360):
        raise ValueError("Invalid longitude coverage")

    print("Connecting to GEBCO CEDA OPeNDAP...")

    with xr.open_dataset(
        OPENDAP_URL,
        engine="pydap",
        decode_cf=False
    ) as remote:

        lat_all = np.asarray(remote["lat"].values)
        lon_all = np.asarray(remote["lon"].values)

        lat_idx = np.flatnonzero(
            (lat_all >= MIN_LAT) & (lat_all <= MAX_LAT)
        )

        lon_idx = np.flatnonzero(
            (lon_all >= MIN_LON) & (lon_all <= MAX_LON)
        )

        if not lat_idx.size or not lon_idx.size:
            raise RuntimeError("No GEBCO cells found")

        lat_start = int(lat_idx[0])
        lat_stop = int(lat_idx[-1]) + 1

        lon_start = int(lon_idx[0])
        lon_stop = int(lon_idx[-1]) + 1

        lat = lat_all[lat_start:lat_stop]
        lon = lon_all[lon_start:lon_stop]

        print("Grid:", len(lat), "x", len(lon))

        elevation = remote["elevation"].isel(
            lat=slice(lat_start, lat_stop),
            lon=slice(lon_start, lon_stop)
        ).load().values

    metadata = {
        "source": "GEBCO",
        "grid_version": GEBCO_VERSION,
        "latitude": [MIN_LAT, MAX_LAT],
        "longitude": [MIN_LON, MAX_LON],
        "native_resolution_arc_seconds": 15,
        "elevation_units": "m",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "attribution": (
            "GEBCO Bathymetric Compilation Group 2026, "
            "GEBCO_2026 Grid, "
            "doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa"
        ),
        "disclaimer": (
            "Not for navigation or any purpose relating to safety at sea."
        )
    }

    print("Writing compressed JSON...")

    with gzip.open(
        TEMP_FILE,
        "wt",
        encoding="utf-8",
        compresslevel=9
    ) as gz:

        gz.write('{"metadata":')
        json.dump(metadata, gz, separators=(",", ":"))

        gz.write(',"datasets":{"bathymetry":{')

        gz.write('"dimensions":')

        json.dump(
            {"lat": len(lat), "lon": len(lon)},
            gz,
            separators=(",", ":")
        )

        gz.write(',"coordinates":')

        json.dump({
            "lat": {
                "dimensions": ["lat"],
                "values": lat.tolist()
            },
            "lon": {
                "dimensions": ["lon"],
                "values": lon.tolist()
            }
        }, gz, separators=(",", ":"))

        gz.write(',"variables":{"elevation":{')

        gz.write('"dimensions":["lat","lon"],"values":[')

        for i, row in enumerate(elevation):

            if i:
                gz.write(",")

            values = []

            for value in row:

                if np.ma.is_masked(value):
                    values.append(None)

                elif not np.isfinite(value):
                    values.append(None)

                else:
                    value = int(value)

                    if value == -32768:
                        values.append(None)
                    else:
                        values.append(value)

            json.dump(values, gz, separators=(",", ":"))

        # Close values, elevation and variables.
        # Attributes belong inside bathymetry.

        gz.write(
            ']}},"attributes":'
            '{"long_name":"Elevation relative to sea level",'
            '"units":"m","source":"GEBCO"}}}}'
        )

    print("Checking output file...")

    validate_gzip_json(TEMP_FILE)

    TEMP_FILE.replace(OUTPUT_FILE)

    print()
    print("DOWNLOAD COMPLETED")
    print("Output:", OUTPUT_FILE)
    print("Grid:", len(lat), "x", len(lon))
    print("Compressed size:", OUTPUT_FILE.stat().st_size, "bytes")


if __name__ == "__main__":

    try:
        main()

    except Exception:

        if TEMP_FILE.exists():
            TEMP_FILE.unlink()

        raise
