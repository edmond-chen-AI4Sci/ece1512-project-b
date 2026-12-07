"""Recompute the report analysis from the frozen per-crop measurements."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN_MODELS = ("rate_high", "baseline", "rate_low")
MODEL_KEYS = ("baseline", "rate_low")
METRICS = ("psnr", "ssim")
QUALITIES = (10, 15, 20, 25, 30)



RATE_MODES = {
    "file_default": ("default", "file_bpp", "file_bpp"),
    "payload_default": ("default", "payload_bpp", "payload_bpp"),
    "file_optimized": ("optimized", "file_bpp", "file_bpp"),
    "payload_optimized": ("optimized", "payload_bpp", "payload_bpp"),
    "shared_tables_and_checkpoint": ("default", "shared_bpp", "shared_bpp"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def populations(frame):
    yield "all", frame
    yield "BY73", frame[frame["source"] == "BY73"]
    yield "others", frame[frame["source"] != "BY73"]
    for group, data in frame.groupby("source"):
        yield f"source_{group}", data


def bpp(total_bytes, pixels):
    return 8.0 * total_bytes / pixels


def rate_curves(jpeg, table_sets, learned, selected):
    results = []
    sets = table_sets.set_index(["profile", "quality"])
    for population, frame in populations(jpeg):
        for (profile, quality), group in frame.groupby(["profile", "quality"]):
            catalog = sets.loc[(profile, quality)]
            share = ["dqt_bytes"] if profile == "optimized" else ["dqt_bytes", "dht_bytes"]
            total_file = group["file_bytes"].sum()
            repeat_bytes = group[share].sum().sum()
            shared_once = catalog["shared_dqt_bytes"] + catalog["shared_dht_bytes"]
            pixels = group["pixels"].sum()
            results.append(dict(
                population=population, profile=profile, method=f"JPEG Q{quality}", quality=quality,
                images=len(group), pixels=pixels,
                file_bpp=bpp(total_file, pixels), payload_bpp=bpp(group["scan_bytes"].sum(), pixels),
                shared_bpp=bpp(total_file - repeat_bytes + shared_once, pixels),
                shared_asset_bytes=int(shared_once), estimated_bpp=np.nan,
                psnr=group["psnr"].mean(), ssim=group["ssim"].mean(),
                mean_file_bytes=group["file_bytes"].mean(),
                mean_payload_bytes=group["scan_bytes"].mean(),
                mean_dqt_bytes=group["dqt_bytes"].mean(), mean_dht_bytes=group["dht_bytes"].mean(),
                mean_structural_bytes=group["structural_bytes"].mean(),
                mean_container_bytes=group["container_bytes"].mean()))
    for population, frame in populations(learned):
        for method, group in frame.groupby("method"):
            checkpoint = selected[method]["checkpoint_bytes"]
            pixels = group["pixels"].sum()
            file_bytes = group["file_bytes"].sum()
            results.append(dict(
                population=population, profile="learned", method=method, quality=np.nan,
                images=len(group), pixels=pixels,
                file_bpp=bpp(file_bytes, pixels), payload_bpp=bpp(group["payload_bytes"].sum(), pixels),
                shared_bpp=bpp(file_bytes + checkpoint, pixels), shared_asset_bytes=checkpoint,
                estimated_bpp=np.average(group["estimated_bpp"], weights=group["pixels"]),
                psnr=group["psnr"].mean(), ssim=group["ssim"].mean(),
                mean_file_bytes=group["file_bytes"].mean(),
                mean_payload_bytes=group["payload_bytes"].mean()))
    return pd.DataFrame(results)


def compare_in_overlap(curve, x_column, x):
    curve = curve.sort_values(x_column)
    rates = curve[x_column].to_numpy()
    result = {"jpeg_min_bpp": rates[0], "jpeg_max_bpp": rates[-1]}
    if not rates[0] <= x <= rates[-1]:
        return dict(result, overlap=False, jpeg_q_left=None, jpeg_q_right=None,
                    jpeg_psnr=None, jpeg_ssim=None)
    right = min(max(np.searchsorted(rates, x, side="right"), 1), len(rates) - 1)
    left = right - 1
    result.update(overlap=True, jpeg_q_left=int(curve["quality"].iloc[left]),
                  jpeg_q_right=int(curve["quality"].iloc[right]))
    result.update({f"jpeg_{metric}": np.interp(x, rates, curve[metric])
                   for metric in ("psnr", "ssim")})
    return result


def contrasts(curves):
    rows = []
    for population, group in curves.groupby("population", sort=False):
        models = group[group["profile"] == "learned"]
        for label, (jpeg_profile, jpeg_rate, dnn_rate) in RATE_MODES.items():
            jpeg = group[group["profile"] == jpeg_profile]
            for model in models.itertuples(index=False):
                x = getattr(model, dnn_rate)
                match = compare_in_overlap(jpeg, jpeg_rate, x)
                rows.append(dict(population=population, comparison=label, model=model.method,
                                 learned_bpp=x, learned_psnr=model.psnr, learned_ssim=model.ssim,
                                 **match,
                                 delta_psnr=model.psnr - match["jpeg_psnr"] if match["overlap"] else None,
                                 delta_ssim=model.ssim - match["jpeg_ssim"] if match["overlap"] else None))
    return pd.DataFrame(rows)


def restoration_results(restoration, weights, names):
    frame = restoration.assign(psnr_gain=restoration["restored_psnr"] - restoration["jpeg_psnr"],
                               ssim_gain=restoration["restored_ssim"] - restoration["jpeg_ssim"])
    rows, bands = [], []
    for name, group in populations(frame):
        for quality, subset in group.groupby("quality"):
            rows.append(dict(population=name, quality=quality, images=len(subset),
                             groups=subset["source"].nunique(), input_bpp=subset["input_bpp"].mean(),
                             jpeg_psnr=subset["jpeg_psnr"].mean(), restored_psnr=subset["restored_psnr"].mean(),
                             jpeg_ssim=subset["jpeg_ssim"].mean(), restored_ssim=subset["restored_ssim"].mean(),
                             psnr_gain=subset["psnr_gain"].mean(), ssim_gain=subset["ssim_gain"].mean(),
                             psnr_improved=int((subset["psnr_gain"] > 0).sum()),
                             ssim_improved=int((subset["ssim_gain"] > 0).sum())))
    for q, group in frame.groupby("quality"):
        grouped = group.groupby("source").agg(
            n=("sample", "size"), psnr_gain=("psnr_gain", "sum"), ssim_gain=("ssim_gain", "sum")
        ).reindex(names)
        count = weights @ grouped["n"].to_numpy()
        row = dict(quality=q, replicates=len(weights))
        for metric in ("psnr_gain", "ssim_gain"):
            estimate = (weights @ grouped[metric].to_numpy()) / count
            row[f"{metric}_lo"], row[f"{metric}_hi"] = np.quantile(estimate, [0.025, 0.975])
        bands.append(row)
    return pd.DataFrame(rows), pd.DataFrame(bands)


def means_per_draw(frame, names, weights, columns):
    sums = frame.groupby("source")[columns].sum().reindex(names)
    if sums.isna().any().any():
        raise ValueError("Unpaired source groups in the frozen test set")
    return weights @ sums.to_numpy()


def bootstrap_match(jpeg, learned, table_sets, selected, names, weights):
    groups = learned[learned["method"] == "baseline"].groupby("source").size().reindex(names).to_numpy()
    patch_count = weights @ groups
    by73_ordinal = names.index("BY73")
    by73_draws = weights[:, by73_ordinal]
    by73_weight = by73_draws * groups[by73_ordinal] / patch_count
    shared = table_sets.set_index(["profile", "quality"])
    rows, draws = [], []
    for mode, (profile, jpeg_rate, model_rate) in RATE_MODES.items():
        group = jpeg[jpeg["profile"] == profile].copy()
        group["rate_bytes"] = group["scan_bytes"] if jpeg_rate == "payload_bpp" else group["file_bytes"]
        if jpeg_rate == "shared_bpp":
            group["rate_bytes"] -= group["dqt_bytes"] + group["dht_bytes"]
        points = []
        for quality, qgroup in group.groupby("quality"):
            matrix = means_per_draw(qgroup, names, weights, ["rate_bytes", "psnr", "ssim", "pixels"])
            if jpeg_rate == "shared_bpp":
                table_set = shared.loc[(profile, quality)]
                matrix[:, 0] += table_set["shared_dqt_bytes"] + table_set["shared_dht_bytes"]
            points.append(matrix)
        j = np.stack(points, axis=1)
        j_rate = 8 * j[:, :, 0] / j[:, :, 3]
        jpeg_metrics = j[:, :, 1:3] / patch_count[:, None, None]
        for name in MODEL_KEYS:
            source = learned[learned["method"] == name]
            bytes_name = "payload_bytes" if model_rate == "payload_bpp" else "file_bytes"
            d = means_per_draw(source, names, weights, [bytes_name, "psnr", "ssim", "pixels"])
            if model_rate == "shared_bpp":
                d[:, 0] += selected[name]["checkpoint_bytes"]
            x = 8 * d[:, 0] / d[:, 3]
            min_rate, max_rate = j_rate.min(axis=1), j_rate.max(axis=1)
            overlap = (x >= min_rate) & (x <= max_rate)
            gaps = np.full((len(weights), 2), np.nan)
            for i in np.flatnonzero(overlap):
                order = np.argsort(j_rate[i])
                estimate = [np.interp(x[i], j_rate[i, order], jpeg_metrics[i, order, k]) for k in (0, 1)]
                gaps[i] = d[i, 1:3] / patch_count[i] - estimate
            row = dict(model=name, comparison=mode, draws=len(weights), in_overlap=int(overlap.sum()))
            for col, metric in enumerate(METRICS):
                lo, hi = np.quantile(gaps[overlap, col], [0.025, 0.975]) if overlap.any() else (np.nan, np.nan)
                row[f"{metric}_lo"], row[f"{metric}_hi"] = lo, hi
            rows.append(row)
            if mode == "file_default":
                draws.append(pd.DataFrame({
                    "model": name, "replicate": np.arange(len(weights)), "BY73_draw_count": by73_draws,
                    "BY73_patch_weight": by73_weight, "test_patches": patch_count,
                    "learned_file_bpp": x, "jpeg_support_min": min_rate, "jpeg_support_max": max_rate,
                    "overlap": overlap, "gap_psnr": gaps[:, 0], "gap_ssim": gaps[:, 1],
                }))
    return pd.DataFrame(rows), pd.concat(draws, ignore_index=True)


def ablation_intervals(learned, names, weights):
    pairs = learned.pivot(index=["sample", "source"], columns="method",
                          values=["psnr", "ssim", "file_bytes", "pixels"]).reset_index()
    rows = []
    for model in ("no_rate", "fully_soft"):
        values = pd.DataFrame({
            "source": pairs["source"], "count": 1,
            "psnr": pairs["psnr"][model] - pairs["psnr"]["baseline"],
            "ssim": pairs["ssim"][model] - pairs["ssim"]["baseline"],
            "file_bpp": 8 * (pairs["file_bytes"][model] - pairs["file_bytes"]["baseline"])
                        / pairs["pixels"]["baseline"],
        })
        matrix = means_per_draw(values, names, weights, ["count", "psnr", "ssim", "file_bpp"])
        for n, metric in enumerate(("psnr", "ssim", "file_bpp"), start=1):
            lo, hi = np.quantile(matrix[:, n] / matrix[:, 0], [0.025, 0.975])
            rows.append(dict(model=model, metric=metric, point=values[metric].mean(), lo=lo, hi=hi,
                             bootstrap_draws=len(weights)))
    return pd.DataFrame(rows)


def plot_baseline_rd(data, destination, *, low_rate):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex="row")
    for r, cost in enumerate(("file_bpp", "payload_bpp")):
        j = data[data["profile"] == "default"].sort_values(cost)
        opt = data[data["profile"] == "optimized"].sort_values(cost)
        learned = data[data["profile"] == "learned"].set_index("method")
        main = learned.loc[list(MAIN_MODELS)].sort_values(cost)
        base = learned.loc["baseline"]
        low = max(j[cost].min(), main[cost].min())
        high = min(j[cost].max(), main[cost].max())
        for c, (metric, ylabel) in enumerate(zip(METRICS, ("Mean PSNR (dB)", "Mean RGB SSIM"))):
            ax = axes[r, c]
            if low < high:
                ax.axvspan(low, high, lw=0, color="#dce5ee", label="Default JPEG overlap with three rate weights")
            ax.plot(j[cost], j[metric], "o-", ms=4, color="#29567f", label="JPEG, default Huffman")
            ax.plot(opt[cost], opt[metric], "o--", ms=3.3, color="#388376", label="JPEG, optimized Huffman")
            ax.plot(main[cost], main[metric], "s--", ms=4, color="#a64b2d", label="Teaching codec, varying rate weight")
            for model, marker, color, label in (
                ("no_rate", "v", "#66438c", "No rate penalty"),
                ("fully_soft", "D", "#408164", "Fully soft forward"),
            ):
                ax.scatter(learned.loc[model, cost], learned.loc[model, metric], c=color,
                           s=24, marker=marker, label=label, zorder=4)
            ax.scatter(base[cost], base[metric], marker="o", facecolor="white", edgecolor="#8b341b",
                       linewidth=1.7, s=45, label=r"Main teaching model ($\lambda=0.01$)", zorder=5)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Complete file (bits/input pixel)" if r == 0 else "Stored coded payload (bits/input pixel)")
            ax.grid(alpha=0.20)
            if low_rate:
                ax.set_xlim(0, 1.6)
                ax.set_ylim((19, 34) if metric == "psnr" else (0.55, 0.93))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.4, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(destination, dpi=205)
    plt.close(fig)


def save_curve(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    for axis, metric, name in zip(axes, ("psnr", "ssim"), ("Mean PSNR (dB)", "Mean RGB SSIM")):
        for key, label in (("jpeg", "JPEG"), ("restored", "Residual CNN")):
            axis.plot(QUALITIES, [r[f"{key}_{metric}"] for r in rows], "o-", label=label)
        axis.set(xlabel="JPEG quality factor", ylabel=name, xticks=QUALITIES)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "restoration_metrics.png", dpi=180)
    plt.close(fig)
