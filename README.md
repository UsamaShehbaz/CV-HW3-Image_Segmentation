# Computer Vision HW3 - Image Segmentation

Usama Shahbaz (VR566144) | Fall 2026

This project compares K-means, diagonal Gaussian mixtures (GMM), and Ward agglomerative clustering on BSDS500, using RGB features alone and RGB features combined with normalized pixel coordinates. Each image is segmented independently. Ground-truth annotations are used only for evaluation; they are not used to fit the clustering models. Graph cuts are outside the scope of this implementation.

## Dataset

Download the official Berkeley Segmentation Dataset (BSDS500) from the [Berkeley grouping project](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html). The archive is [BSR_bsds500.tgz](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz). Extract it and pass the path to `BSR/BSDS500/data`, which contains the image and `groundTruth` directories.

See Berkeley's [dataset information and usage terms](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/). The dataset images and annotations are not redistributed in this repository.

## Environment and running

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run the stages in order:

```bash
python run_me.py --data "path/to/BSR/BSDS500/data" --stage validate
python run_me.py --data "path/to/BSR/BSDS500/data" --stage test
python run_me.py --data "path/to/BSR/BSDS500/data" --stage figures
```

Alternatively, use `--stage all`. Validation selects one positive spatial weight for each method using mean Hungarian-matched mIoU. The test stage loads that fixed configuration and evaluates the official test split; test labels are not used for tuning.

Reference label maps are resized with nearest-neighbour interpolation, while RGB images use bilinear interpolation. All methods use the same resizing, random seed, and sample size. Reported segmentation time excludes disk I/O and evaluation. Runtime depends on hardware and software versions, and numerical results may vary slightly across platforms. The script uses a fixed random seed and one numerical thread per process. Exact environment details and selected weights are recorded in `results/config.json`.

## Repository contents

- `run_me.py`: data loading, clustering, evaluation, and figure generation.
- `requirements.txt`: Python dependencies.
- `splits/train.txt`, `splits/val.txt`, `splits/test.txt`: official image IDs for each split.
- `results/validation_per_image.csv` and `results/validation_summary.csv`: validation results used for model selection.
- `results/test_per_image.csv` and `results/metrics_results.csv`: per-image and aggregate test results.
- `results/config.json`: reproducibility settings and selected spatial weights.
- `results/segmentation_examples.png`, `results/metrics_comparison.png`, and `results/examples.json`: qualitative examples and metric comparison.

## Evaluation notes

Cluster IDs are arbitrary region identifiers, not semantic classes or connected components. For matched IoU, total IoU is maximized with one-to-one Hungarian matching and divided by the larger of the predicted and reference region counts; unmatched regions contribute zero. ARI is computed from pixel contingency counts. Boundary F is the harmonic mean of symmetric, tolerance-based boundary precision and recall on resized maps, using a tolerance of 0.75% of the image diagonal. Scores are averaged across annotations for each image and then across images.

## Reproducing and checking the submission

Download or clone this repository, install the listed dependencies, and run the commands above with the local BSDS500 data path. Check that the generated CSV files and PNG figures are present after the relevant stages finish. The report PDF is submitted separately; the repository contains the code and supporting experimental outputs.
