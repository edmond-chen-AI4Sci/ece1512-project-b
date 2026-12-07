"""Rebuild the quantitative report tables and plots without images or training."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_core import (
    MODEL_KEYS, ablation_intervals, bootstrap_match, contrasts, plot_baseline_rd,
    rate_curves, require, restoration_results, save_curve,
)

ROOT = Path(__file__).resolve().parent


def config(name):
    return json.loads((ROOT / "config" / f"{name}.json").read_text(encoding="utf-8"))


def read_frozen_metrics():
    manifest = config("split")
    groups = {sample: group for sample, group, _ in manifest["splits"]["test"]}
    metrics = {}
    for file, keys in (("jpeg", ["profile", "quality"]), ("restoration", ["quality"]),
                       ("learned", ["method"])):
        frame = pd.read_csv(ROOT / "inputs" / f"{file}.csv.gz", float_precision="round_trip")
        for _, block in frame.groupby(keys):
            require(len(block) == len(groups) and set(block["sample"]) == set(groups),
                    f"Each {file} operating point must cover exactly the test manifest")
        metrics[file] = frame.assign(source=frame["sample"].map(groups))
    jpeg = metrics["jpeg"]
    byte_columns = ["scan_bytes", "dqt_bytes", "dht_bytes", "structural_bytes", "container_bytes"]
    require(jpeg["file_bytes"].equals(jpeg[byte_columns].sum(axis=1)), "JPEG accounting mismatch")
    learned = metrics["learned"]
    require((learned["file_bytes"] - learned["payload_bytes"] == 135).all(),
            "Learned container accounting mismatch")
    require(learned["pixels"].nunique() == jpeg["pixels"].nunique() == 1
            and jpeg["pixels"].iat[0] == learned["pixels"].iat[0], "Crop grid mismatch")
    return jpeg, metrics["restoration"], learned


def report_tables(rates, matches, restoration, bands):
    full = restoration.query("population == 'all'")
    table_i = full[["quality", "input_bpp", "jpeg_psnr", "restored_psnr", "jpeg_ssim", "restored_ssim"]]
    gains = restoration[restoration["population"].isin(["all", "BY73", "others"])]
    gains = gains.pivot(index="quality", columns="population", values=["psnr_gain", "ssim_gain"])
    gains.columns = [f"{metric}_{population}" for metric, population in gains.columns]
    table_ii = gains.reset_index().merge(bands, on="quality")
    all_rates = rates.query("population == 'all'")
    jpeg15 = all_rates.query("quality == 15")
    baseline = all_rates.query("method == 'baseline'").copy()
    baseline["mean_container_bytes"] = baseline["mean_file_bytes"] - baseline["mean_payload_bytes"]
    byte_fields = ["profile", "method", "mean_payload_bytes", "mean_dqt_bytes", "mean_dht_bytes",
                   "mean_structural_bytes", "mean_container_bytes", "mean_file_bytes"]
    table_iii = pd.concat([jpeg15, baseline])[byte_fields]
    table_iv = all_rates.query("profile == 'learned'")[
        ["method", "estimated_bpp", "payload_bpp", "file_bpp", "psnr", "ssim"]
    ].copy()
    variants = config("compression")["variants"]
    table_iv["rate_weight"] = table_iv["method"].map(lambda key: variants[key]["rate_weight"])
    table_iv["straight_through"] = table_iv["method"].map(lambda key: variants[key]["straight_through"])
    comparable = matches[matches["model"].isin(MODEL_KEYS)]
    columns = ["comparison", "model", "learned_bpp", "overlap", "delta_psnr", "delta_ssim"]
    return {
        "table_I_restoration": table_i,
        "table_II_source_sensitivity": table_ii,
        "table_III_byte_accounting": table_iii,
        "table_IV_learned_settings": table_iv,
        "table_V_matched_all": comparable.query("population == 'all'")[columns],
        "table_VI_matched_without_by73": comparable.query("population == 'others'")[columns],
    }


def run(output, *, figures=True):
    """Write CSVs and plots into the requested directory and return the frames."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = config("split")["test_group_order"]
    settings = config("runs")
    selected = settings["learned_checkpoints"]
    jpeg, restoration, learned = read_frozen_metrics()
    require(set(learned["method"]) == set(selected), "Learned run registry mismatch")
    table_sets = pd.read_csv(ROOT / "inputs/jpeg_table_sets.csv")
    weights = np.random.default_rng(settings["bootstrap_seed"]).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=settings["bootstrap_draws"]
    )
    rates = rate_curves(jpeg, table_sets, learned, selected)
    matches = contrasts(rates)
    intervals, composition = bootstrap_match(jpeg, learned, table_sets, selected, names, weights)
    sensitivity, restoration_bands = restoration_results(restoration, weights, names)
    coverage = composition.groupby(["model", "overlap"]).agg(
        draws=("replicate", "size"), by73_any=("BY73_draw_count", lambda count: (count > 0).sum()),
        mean_by73_draws=("BY73_draw_count", "mean"),
        mean_by73_patch_weight=("BY73_patch_weight", "mean"),
        min_by73_patch_weight=("BY73_patch_weight", "min"),
        max_by73_patch_weight=("BY73_patch_weight", "max"),
    ).reset_index()
    spatial = pd.read_csv(ROOT / "inputs/spatial_color.csv.gz")
    by73 = {sample for sample, group, _ in config("split")["splits"]["test"] if group == "BY73"}
    spatial["population"] = np.where(spatial["sample"].isin(by73), "BY73", "other eight")
    spatial_columns = ["rmse", "red_bias", "green_bias", "blue_bias", "magenta_bias", "reference_blue"]
    spatial_groups = spatial.groupby(["population", "method", "region"])
    color = spatial_groups[spatial_columns].mean()
    color.insert(0, "images", spatial_groups.size())

    header = pd.read_csv(ROOT / "inputs/ecvq_header.csv.gz")
    header_columns = ["magic_bytes", "length_field_bytes", "json_bytes", "model_id_hex_bytes",
                      "other_json_bytes", "total_header_bytes", "index_bits"]
    frames = {
        "rd_curves_v2": rates, "matched_rate_v2": matches, "paired_match_bootstrap_v2": intervals,
        "default_file_coverage": coverage, "paired_ablation_bootstrap": ablation_intervals(learned, names, weights),
        "coverage_by_by73_draw_count": composition.groupby(
            ["model", "BY73_draw_count", "overlap"]).size().rename("draws").reset_index(),
        "restoration_by_source": sensitivity, "restoration_source_bootstrap": restoration_bands,
        "spatial_color_summary": color.reset_index(),
        "ecvq_header_layout": header[header_columns].drop_duplicates(),
        **report_tables(rates, matches, sensitivity, restoration_bands),
    }
    for name, frame in frames.items():
        missing = "N/A" if name.startswith(("table_V_", "table_VI_")) else ""
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.10g", na_rep=missing)
    if figures:
        full = rates.query("population == 'all'")
        plot_baseline_rd(full, output / "baseline_rd.png", low_rate=True)
        plot_baseline_rd(full, output / "baseline_rd_full.png", low_rate=False)
        save_curve(sensitivity.query("population == 'all'").to_dict("records"), output)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    records = run(args.output)
    manifest = config("split")
    print(f'Rebuilt {len(records)} tables and 3 figures from {manifest["used_counts"]["test"]} crops.')
    print(records["default_file_coverage"][["model", "overlap", "draws"]].to_string(index=False))


if __name__ == "__main__":
    main()
