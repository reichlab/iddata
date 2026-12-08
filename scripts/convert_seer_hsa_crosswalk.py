# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas", "xlrd"]
# ///
"""Convert the NCI SEER county-to-HSA crosswalk from .xls to the CSV that iddata reads from S3.

The upstream file is an Excel workbook; iddata only uses its "HSA (NCI Modified)" sheet. This script
reshapes that sheet without cleaning it: it drops the unparsable header row, names the columns, and
zero-pads FIPS codes. Data fixes (placeholder codes, stale FIPS, AK/HI) stay in
`iddata.ancillary.population._load_hsa_populations`.

Usage:
    uv run scripts/convert_seer_hsa_crosswalk.py [output_path]

Then upload the output to s3://infectious-disease-data/data-raw/fips-mappings/seer_hsa_crosswalk.csv
"""

import sys

import pandas as pd

SEER_HSA_CROSSWALK_URL = "https://seer.cancer.gov/seerstat/variables/countyattribs/Health.Service.Areas.xls"


def convert(source: str = SEER_HSA_CROSSWALK_URL) -> pd.DataFrame:
    raw = pd.read_excel(source, sheet_name="HSA (NCI Modified)", header=None, engine="xlrd", dtype=str)
    return (
        raw.iloc[1:]  # header row is not in a clean, parsable format
        .rename(columns={0: "hsa_id", 1: "hsa_name", 2: "state_county", 3: "fips"})
        .assign(
            hsa_id=lambda x: x["hsa_id"].str.strip(),
            fips=lambda x: x["fips"].str.strip().str.zfill(5),
        )[["hsa_id", "hsa_name", "state_county", "fips"]]
    )


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else "seer_hsa_crosswalk.csv"
    convert().to_csv(out_path, index=False)
    print(f"Wrote {out_path}")
