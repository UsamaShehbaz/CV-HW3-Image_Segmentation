# Computer Vision HW3 - Image Segmentation

Usama Shahbaz (VR566144) | Fall 2026

This project compares K-means, diagonal Gaussian mixtures (GMM), and Ward agglomerative clustering on BSDS500, for RGB-only and RGB + normalized pixel coordinates. Each image is segmented independently using its RGB values; annotations are used only to score predictions. Graph cuts are not included.

## Dataset

Use the official Berkeley distribution: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html
Download https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz and extract. The argument to the script must point to BSR/BSDS500/data, which contains images and groundTruth subfolders.
See Berkeley's dataset usage information (non-commercial research/education): https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/
The raw images and annotations are not redistributed in this project. See the report for citations.

## Environment and running

Create a Python virtual environment and install requirements.txt. The precise Python and package versions used for measured outcomes, configuration, seed, and selected weights are recorded in results/config.json.

```
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_me.py --data "path/to/BSR/BSDS500/data" --stage validate
python run_me.py --data "path/to/BSR/BSDS500/data" --stage test
python run_me.py --data "path/to/BSR/BSDS500/data" --stage figures
```

Alternatively run --stage all. The validation step selects one positive spatial weight per approach, using average Hungarian-matched mIoU only. The test stage loads the fixed configuration and evaluates the official test split. No test-label tuning. Reference label maps are resized nearest-neighbor; RGB images bilinear. All methods use identical resizing, seed and sample size. The reported segmentation time excludes disk IO and evaluation. Results may vary modestly with software and hardware; runtime is machine-dependent. Underlying numerical routines may differ slightly across platforms. The script runs with a fixed random seed and one numerical thread per process.

## Outputs
- splits/train.txt, val.txt, test.txt: official image IDs.
- results/validation_per_image.csv and validation_summary.csv: validation selection evidence.
- results/config.json: reproducibility settings and selected spatial weights.
- results/test_per_image.csv, metrics_results.csv: final scores, runtime and output-label counts.
- results/segmentation_examples.png, metrics_comparison.png, examples.json: figures and IDs.
- Source: run_me.py (loading, clustering, evaluation, figures).

Region labels refer to cluster identities, not semantic labels or connected components. For matched IoU we maximize total IoU by Hungarian one-to-one matching and divide by max(predicted count, reference count); unmatched regions contribute zero. ARI uses pixel contingency counts. Boundary F is harmonic mean of symmetric tolerance-based boundary precision and recall on resized maps, with tolerance 0.75% of image diagonal. Scores are averaged across annotations for each image, then across images.

## Uploading to GitHub

Open https://github.com/UsamaShehbaz/CV-HW3-Image_Segmentation while signed in as a user who can write to the repository. Upload the contents of this project folder (not a nested folder or the raw BSDS500 data), including run_me.py, README.md, requirements.txt, .gitignore, splits/, and results/. If using Git, clone the repository and copy these files into the clone, then use git add, git commit and git push. Confirm the README renders, the result CSVs and plots open, and the report's repository URL is accessible. The report PDF is a separate assignment submission.
