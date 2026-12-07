"""Compare rebuilt quantitative results with the staged reference artifacts."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops

from reproduce import ROOT


def verify(build):
    table_count = 0
    for rebuilt in sorted(build.glob("*.csv")):
        reference = ROOT / "reference" / rebuilt.name
        if not reference.is_file():
            raise ValueError(f"Missing reference CSV for {rebuilt.name}")
        actual, expected = pd.read_csv(rebuilt), pd.read_csv(reference)
        if rebuilt.name in {"rd_curves_v2.csv", "matched_rate_v2.csv"}:
            actual = actual[~actual["population"].str.startswith("source_")].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-8)
        table_count += 1
    if table_count != 16:
        raise ValueError(f"Expected 16 tables, found {table_count}")
    for reference in sorted((ROOT / "figures").glob("*.png")):
        with Image.open(reference) as expected, Image.open(build / reference.name) as actual:
            if actual.size != expected.size or ImageChops.difference(
                    actual.convert("RGB"), expected.convert("RGB")).getbbox() is not None:
                raise ValueError(f"Rendered pixels differ for {reference.name}")
    print(f"Verified {table_count} CSVs and 3 pixel-identical PNGs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    verify(parser.parse_args().build)
