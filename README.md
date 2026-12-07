# ECE1512 Project B

JPEG restoration with a residual CNN and an RDVQ-inspired teaching codec. Both experiments use the same 1,512 held-out RGB crops from nine source groups. The source groups come from filename prefixes.

## Reproduce the tables and curves

Use Python 3.11 or 3.12 with a virtual environment, then run from this directory.

```sh
python -m pip install -r requirements.txt
python reproduce.py --output build
python verify.py build
```

Open the two completed analysis notebooks in `notebooks/` with `python -m jupyter lab` after installing `requirements-notebooks.txt`. They cover restoration at Q=10, 15, 20, 25 and 30, and learned compression with both ablations and all five matched-rate conventions. `inputs/` contains the frozen per-crop measurements with opaque IDs. `config/` records the ordered split, seeds and run settings. `reference/` and `figures/` hold the checked CSVs and quantitative plots. Out-of-range rate matches are N/A. Estimated rate, stored payload rate and complete-file rate use separate columns.

## Replay the models and visual examples

1. Download [ADPPatches](https://huggingface.co/datasets/LeonYe/ADPPatches/resolve/main/data_1um_bicubic.zip?download=true) and extract it under `.local/` so `.local/data_1um_bicubic/` contains `train/`, `val/` and `test/`. The manifest resolves each crop by the SHA-256 of its relative POSIX path.
2. Get [Project_B_Starter_Code.zip from Quercus](https://q.utoronto.ca/courses/445498/modules/items/8289971) and place it in `.local/`. Its archive root is `ECE1512_Student_Project/`. The replay reads four required helpers from the original archive in a temporary directory.
3. Use the original run's retained checkpoints. For visual replay, put the corresponding files at `.local/frozen/restoration/best.pt` and `.local/frozen/compression/baseline/best.pt`, or pass the existing run's `results/` directory as `--weights`. The additional variant paths are listed in `config/runs.json`. There is no verified external checkpoint download.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python replay_models.py --starter .local/Project_B_Starter_Code.zip --data .local/data_1um_bicubic --weights .local/frozen --output build/visuals
```

Replay checks five cases on CPU without training. Pillow 11.3.0 with libjpeg-turbo 3.1.1 matches the original JPEG encoder. Omit `--output` for a read-only model check. Course files, checkpoints and image-bearing figures stay outside the repository. The university's [ADP data terms](https://www.dsp.utoronto.ca/projects/ADP/Downloads/EULA_Original.pdf#page=2) restrict image redistribution.
