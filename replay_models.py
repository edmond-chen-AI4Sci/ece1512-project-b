"""Replay the manuscript's five visual cases with separately obtained inputs."""

import argparse
import hashlib
import importlib.util
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, features

from analysis_core import bpp, plt, require
from jpeg_audit import marker_account, split_baseline, table_blob, DHT, DQT
from reproduce import config, read_frozen_metrics
from student_compression import soft_quantize
from student_metrics import psnr_rgb, rgb_array, ssim_rgb

STARTER_ROOT = "ECE1512_Student_Project"
STARTER_HASH = "122fed51ea447e35db133ef64c79dca65f1fbfcf0eca3e022f74d51c9021ad9c"


def find_data(root, split):
    """Resolve the recorded split without exposing source filenames in the package."""
    records = config("split")
    paths = {}
    for folder, count in records["official_counts"].items():
        images = sorted((root / folder).rglob("*.png"))
        require(len(images) == count, f"Expected {count:,} PNGs in {folder}/")
        for path in images:
            key = hashlib.sha256(path.relative_to(root).as_posix().encode()).hexdigest()
            paths[key] = path
    require(all(key in paths for _, _, key in records["splits"][split]),
            "The archive paths do not match the frozen split")
    return {sample: paths[key] for sample, _, key in records["splits"][split]}


def checked_helpers(archive, destination):
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == STARTER_HASH,
            "Starter ZIP checksum differs from the course archive used in these experiments")
    files = ("jpeg_restoration_notebook/model.py", "dnn_compression_notebook/model.py",
             "dnn_compression_notebook/codec.py", "dnn_compression_notebook/arithmetic.py")
    with ZipFile(archive) as course:
        for name in files:
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(course.read(f"{STARTER_ROOT}/{name}"))
    return destination


def import_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_image(path, size):
    with Image.open(path) as image:
        image = image.convert("RGB")
    w, h = image.size
    if min(w, h) < size:
        scale = size / min(w, h)
        image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
    w, h = image.size
    x, y = (w - size) // 2, (h - size) // 2
    image = image.crop((x, y, x + size, y + size))
    return image, rgb_tensor(image)


def rgb_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)[None]


def jpeg_roundtrip(image, quality, *, optimize=False):
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=int(quality), subsampling=0, optimize=optimize)
    with Image.open(stream) as jpeg:
        decoded = rgb_tensor(jpeg.convert("RGB"))
    return stream.getvalue(), decoded


def verify_jpeg(stream, expected):
    side = int(expected.pixels ** 0.5)
    segments, scan = split_baseline(stream, side, side)
    counts = marker_account(segments, scan)
    require(len(stream) == expected.file_bytes
            and all(getattr(expected, name) == size for name, size in counts.items()),
            "JPEG marker accounting differs from the frozen row")
    for table, field in ((DQT, "dqt_sha256"), (DHT, "dht_sha256")):
        require(hashlib.sha256(table_blob(segments, table)).hexdigest() == getattr(expected, field),
                f"JPEG {field} differs from the frozen table")


def check_metrics(prediction, original, psnr, ssim, *, floor=1e-12):
    np.testing.assert_allclose(
        [psnr_rgb(prediction, original, mse_floor=floor).item(), ssim_rgb(prediction, original).item()],
        [psnr, ssim], rtol=0, atol=0.001,
    )


def draw_panels(rows, size, destination, *, fontsize, dpi):
    fig, axes = plt.subplots(len(rows), 3, figsize=size)
    for row, axes_row in zip(rows, axes):
        for (value, label), axis in zip(row, axes_row):
            axis.imshow(rgb_array(value[0]))
            axis.set_title(label, fontsize=fontsize)
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(destination, dpi=dpi)
    plt.close(fig)


def checkpoint_path(root, part, entry):
    path = root / entry
    expected = config("checkpoint_hashes")[part]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Checkpoint mismatch for {part}")
    return path


def restore_cases(paths, helpers, weights, jpeg, rows, output):
    settings = config("restoration")
    module = import_helper("course_restoration", helpers / "jpeg_restoration_notebook/model.py")
    model = module.ResidualRestorationCNN(settings["channels"], settings["depth"])
    path = checkpoint_path(weights, "restoration", config("runs")["restoration_checkpoint"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    model.eval()
    q30 = rows.query("quality == 30").assign(gain=lambda r: r["restored_psnr"] - r["jpeg_psnr"])
    selected = (rows.query("quality == 10").iloc[0], q30.loc[q30["gain"].idxmin()])
    panels = []
    audit = jpeg.set_index(["sample", "profile", "quality"])
    for row in selected:
        image, clean = clean_image(paths[row["sample"]], settings["patch_size"])
        quality = int(row["quality"])
        stream, degraded = jpeg_roundtrip(image, quality)
        verify_jpeg(stream, audit.loc[(row["sample"], "default", quality)])
        optimized, _ = jpeg_roundtrip(image, quality, optimize=True)
        verify_jpeg(optimized, audit.loc[(row["sample"], "optimized", quality)])
        restored = model(degraded)
        rate = bpp(len(stream), settings["patch_size"] ** 2)
        np.testing.assert_allclose(rate, row["input_bpp"], rtol=0, atol=1e-12)
        check_metrics(degraded, clean, row["jpeg_psnr"], row["jpeg_ssim"], floor=1e-10)
        check_metrics(restored, clean, row["restored_psnr"], row["restored_ssim"], floor=1e-10)
        panels.append([
            (clean, "Original (BY73)" if row["source"] == "BY73" else "Original"),
            (degraded, f"JPEG Q{quality}\n{row['jpeg_psnr']:.2f} dB / {row['jpeg_ssim']:.3f}"),
            (restored, f"Restored at {rate:.2f} input bpp\n{row['restored_psnr']:.2f} dB / "
                       f"{row['restored_ssim']:.3f}"),
        ])
    if output:
        draw_panels(panels, (7.6, 4.8), output / "restoration_examples.png", fontsize=9, dpi=205)
    return len(panels)


def compression_cases(paths, helpers, weights, jpeg, rows, output):
    settings = config("compression")
    selected = config("runs")
    path = checkpoint_path(weights, "baseline", selected["learned_checkpoints"]["baseline"]["checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    directory = helpers / "dnn_compression_notebook"
    architecture = import_helper("course_compression", directory / "model.py")
    sys.path.insert(0, str(directory))
    try:
        codec = import_helper("course_codec", directory / "codec.py")
    finally:
        sys.path.pop(0)
    model = architecture.CompressionModel(soft_quantize, **state["model_config"]).eval()
    model.load_state_dict(state["state_dict"])
    panels = []
    audit = jpeg.set_index(["sample", "profile", "quality"])
    reference = rows.query("method == 'baseline'").set_index("sample")
    for sample, quality in selected["learned_figure_samples"]:
        image, clean = clean_image(paths[sample], settings["patch_size"])
        jpeg_stream, degraded = jpeg_roundtrip(image, quality)
        jpeg_record = audit.loc[(sample, "default", quality)]
        verify_jpeg(jpeg_stream, jpeg_record)
        optimized, _ = jpeg_roundtrip(image, quality, optimize=True)
        verify_jpeg(optimized, audit.loc[(sample, "optimized", quality)])
        record = reference.loc[sample]
        stream = codec.compress(model, clean)
        restored = codec.decompress(model, stream)
        require(stream[:4] == b"ECV1" and len(stream) == record.file_bytes
                and codec.payload_size(stream) == record.payload_bytes, "Learned file/payload mismatch")
        check_metrics(degraded, clean, jpeg_record.psnr, jpeg_record.ssim)
        check_metrics(restored, clean, record.psnr, record.ssim)
        def label(name, result):
            return (f"{name}\n{bpp(result.file_bytes, result.pixels):.2f} file bpp"
                    f" / {result.psnr:.2f} dB / {result.ssim:.3f}")
        panels.append([
            (clean, "Original (BY73)" if record.source == "BY73" else "Original"),
            (degraded, label(f"JPEG Q{quality}", jpeg_record)),
            (restored, label("RDVQ-inspired teaching codec", record)),
        ])
    if output:
        draw_panels(panels, (7.8, 7.6), output / "codec_reconstruction_examples.png", fontsize=8, dpi=200)
    return len(panels)


@torch.inference_mode()
def replay(starter, data, weights, *, part="both", output=None):
    require(features.version_feature("libjpeg_turbo") == config("jpeg_audit")["libjpeg_turbo"],
            "Use Pillow 11.3.0 linked with libjpeg-turbo 3.1.1")
    torch.set_num_threads(4)
    paths = find_data(Path(data), "test")
    jpeg, restoration, learned = read_frozen_metrics()
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
    runs = {}
    with TemporaryDirectory() as tmp:
        helpers = checked_helpers(Path(starter), Path(tmp))
        if part in ("restoration", "both"):
            runs["restoration"] = restore_cases(paths, helpers, Path(weights), jpeg, restoration, output)
        if part in ("compression", "both"):
            runs["compression"] = compression_cases(paths, helpers, Path(weights), jpeg, learned, output)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Frozen results root containing best.pt files")
    parser.add_argument("--part", choices=("restoration", "compression", "both"), default="both")
    parser.add_argument("--output", type=Path, help="Optional local output for regenerated visual panels")
    args = parser.parse_args()
    print("Verified report cases:", replay(args.starter, args.data, args.weights,
                                         part=args.part, output=args.output))


if __name__ == "__main__":
    main()
