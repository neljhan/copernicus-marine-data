import os
import json
import gzip
import shutil
import tempfile
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr
import copernicusmarine


# ============================================================
# CONFIGURATION
# ============================================================

USERNAME = os.environ["COPERNICUS_USERNAME"]
PASSWORD = os.environ["COPERNICUS_PASSWORD"]

# Default date: yesterday (UTC).
# Can be overridden using DOWNLOAD_DATE environment variable.
DOWNLOAD_DATE = os.getenv(
    "DOWNLOAD_DATE",
    (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
)

# Default geographic coverage.
# These values can be changed for other fishing regions.
MIN_LAT = float(os.getenv("MIN_LAT", "-14"))
MAX_LAT = float(os.getenv("MAX_LAT", "2"))
MIN_LON = float(os.getenv("MIN_LON", "141"))
MAX_LON = float(os.getenv("MAX_LON", "160"))

# Default depth range.
MIN_DEPTH = float(os.getenv("MIN_DEPTH", "0"))
MAX_DEPTH = float(os.getenv("MAX_DEPTH", "200"))

OUTPUT_FILE = Path("data.json.gz")
BACKUP_FILE = Path("previous.json.gz")


# ============================================================
# VALIDATION
# ============================================================

if not (-90 <= MIN_LAT < MAX_LAT <= 90):
    raise ValueError("Invalid latitude range.")

if not (-180 <= MIN_LON < MAX_LON <= 360):
    raise ValueError("Invalid longitude range.")

if not (0 <= MIN_DEPTH < MAX_DEPTH <= 200):
    raise ValueError("Depth must be between 0 and 200 meters.")

datetime.strptime(DOWNLOAD_DATE, "%Y-%m-%d")


# ============================================================
# COPERNICUS DATASETS
# Same dataset IDs and variables as the Electron project.
# ============================================================

DATASETS = {
    "temperature": {
        "dataset_id": "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
        "variables": ["thetao"]
    },

    "salinity": {
        "dataset_id": "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m",
        "variables": ["so"]
    },

    "currents": {
        "dataset_id": "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m",
        "variables": ["uo", "vo"]
    },

    "vertical_velocity": {
        "dataset_id": "cmems_mod_glo_phy-wcur_anfc_0.083deg_P1D-m",
        "variables": ["wo"]
    },

    "chlorophyll": {
        "dataset_id": "cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m",
        "variables": ["chl"]
    },

    "oxygen": {
        "dataset_id": "cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m",
        "variables": ["o2"]
    },

    "nitrate": {
        "dataset_id": "cmems_mod_glo_bgc-nut_anfc_0.25deg_P1D-m",
        "variables": ["no3"]
    }
}


# ============================================================
# JSON CONVERSION
# ============================================================

def convert_value(value):

    if isinstance(value, np.ndarray):
        return [convert_value(v) for v in value.tolist()]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.datetime64):
        return str(value)

    if isinstance(value, np.generic):
        return convert_value(value.item())

    if isinstance(value, (list, tuple)):
        return [convert_value(v) for v in value]

    if isinstance(value, dict):
        return {
            str(k): convert_value(v)
            for k, v in value.items()
        }

    if value is None or isinstance(value, (str, int, bool)):
        return value

    return str(value)


def dataset_to_json(ds):

    result = {
        "dimensions": {
            name: int(size)
            for name, size in ds.sizes.items()
        },
        "coordinates": {},
        "variables": {},
        "attributes": convert_value(dict(ds.attrs))
    }

    for name, coord in ds.coords.items():
        result["coordinates"][name] = {
            "dimensions": list(coord.dims),
            "values": convert_value(coord.values)
        }

    for name, variable in ds.data_vars.items():
        result["variables"][name] = {
            "dimensions": list(variable.dims),
            "values": convert_value(variable.values),
            "attributes": convert_value(dict(variable.attrs))
        }

    return result


# ============================================================
# DOWNLOAD AND CONVERT
# ============================================================

def main():

    print("========================================")
    print("COPERNICUS MARINE DATA DOWNLOADER")
    print("========================================")
    print("Date:", DOWNLOAD_DATE)
    print("Latitude:", MIN_LAT, "to", MAX_LAT)
    print("Longitude:", MIN_LON, "to", MAX_LON)
    print("Depth:", MIN_DEPTH, "to", MAX_DEPTH)
    print("========================================")

    output_data = {
        "metadata": {
            "date": DOWNLOAD_DATE,
            "latitude": [MIN_LAT, MAX_LAT],
            "longitude": [MIN_LON, MAX_LON],
            "depth": [MIN_DEPTH, MAX_DEPTH],
            "variables": [
                "thetao", "so", "uo", "vo",
                "wo", "chl", "o2", "no3"
            ],
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat()
        },
        "datasets": {}
    }

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        for name, config in DATASETS.items():

            print(f"\nDownloading: {name}")

            filename = f"{name}.nc"

            copernicusmarine.subset(
                dataset_id=config["dataset_id"],
                username=USERNAME,
                password=PASSWORD,
                variables=config["variables"],

                minimum_longitude=MIN_LON,
                maximum_longitude=MAX_LON,
                minimum_latitude=MIN_LAT,
                maximum_latitude=MAX_LAT,

                minimum_depth=MIN_DEPTH,
                maximum_depth=MAX_DEPTH,

                start_datetime=DOWNLOAD_DATE,
                end_datetime=DOWNLOAD_DATE,

                output_directory=str(temp_path),
                output_filename=filename,

                file_format="netcdf",
                overwrite=True,
                disable_progress_bar=True
            )

            nc_file = temp_path / filename

            if not nc_file.exists():
                raise FileNotFoundError(
                    f"Downloaded NetCDF not found: {nc_file}"
                )

            print(f"Reading: {filename}")

            with xr.open_dataset(nc_file) as ds:
                ds.load()
                output_data["datasets"][name] = dataset_to_json(ds)

            print(f"Completed: {name}")

            nc_file.unlink()

    # Preserve previous successful output.
    if OUTPUT_FILE.exists():
        shutil.copy2(OUTPUT_FILE, BACKUP_FILE)

    # Write compressed JSON.
    temp_output = OUTPUT_FILE.with_suffix(".tmp")

    with gzip.open(temp_output, "wt", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False
        )

    temp_output.replace(OUTPUT_FILE)

    print("\n========================================")
    print("DOWNLOAD COMPLETED")
    print("Output:", OUTPUT_FILE)
    print("Datasets:", len(output_data["datasets"]))
    print("Variables: 8")
    print("========================================")


if __name__ == "__main__":
    main()
