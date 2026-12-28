# MultiScale MIL Inference

A patient-level classification pipeline for bone lesions using whole-slide pathology images (WSIs), multiscale H-Optimus-1 embeddings, and DualPool Multiple Instance Learning (MIL).

The pipeline consists of three stages:

1. Aligned multiscale patch extraction.
2. Feature extraction using the H-Optimus-1 foundation model.
3. Patient-level classification using trained MIL models.

The complete pipeline can run locally on Linux or as a single SLURM job on an HPC cluster.

## 1. Prepare your inputs

### System requirements

- Linux with Bash
- Python 3.11 with `venv`
- Git and Git LFS
- CUDA-compatible GPU (strongly recommended)
- SLURM (optional)
- Hugging Face account with model access, if required

On Windows, use WSL2 with a Linux distribution and keep the project and large outputs on its Linux filesystem where possible. Native Windows and macOS are not validated.

CPU execution is supported but can take substantially longer.

### Clone the repository

```bash
git lfs install

git clone https://github.com/Lillie-amsterdamumc/MultiScale_MIL_Inferences.git

cd MultiScale_MIL_Inferences

git lfs pull
```

### Input directory structure

Arrange the input files as follows:

```text
slides/
  patient_001/
    slide_A.tiff
    slide_B.tiff
  patient_002/
    slide_C.svs

weights/
  fold_1.pt
  fold_2.pt
  fold_3.pt
  fold_4.pt
  fold_5.pt

annotations/
  patient_001/
    slide_A.xml
    slide_B.xml
  patient_002/
    slide_C.geojson
```

The `annotations/` directory is required only for region-of-interest (ROI) processing.

Name each patient directory with its patient ID. All slides in that directory contribute to one patient-level prediction.

Supported slide extensions are:

- `.tiff`
- `.tif`
- `.mrxs`
- `.isyntax`
- `.svs`
- `.ndpi`

File extensions are case-insensitive. FastSlide must be able to decode the specific slide format. Keep any scanner-generated companion files beside their slides.

For ROI processing, provide an ASAP XML or GeoJSON annotation for each slide, under the same patient ID and with the matching slide stem.

### Model checkpoints

The repository includes the trained model checkpoints for five cross-validation folds, managed through Git LFS.

Each fold may use either of the following checkpoint layouts:

```text
weights/fold_N.pt
```

or:

```text
weights/fold_N/best_model.pt
```

The checkpoint must contain the raw state dictionary expected by `mil_model.py`.

The original out-of-fold (OOF) reference CSV is not distributed with this repository and must be obtained separately from the project owner.

## 2. Run the entire pipeline

### Hugging Face authentication

If downloading H-Optimus-1 requires authentication, accept the model access terms with your Hugging Face account and provide your own `HF_TOKEN` in the shell environment.

Enter the token without displaying it or writing it into shell history:

```bash
read -rsp 'Hugging Face token: ' HF_TOKEN
echo
export HF_TOKEN
```

### Run a smoke test

Run the complete pipeline on a single slide:

```bash
bash run_inference.sh \
  --slides /path/to/slides \
  --weights /path/to/weights \
  --output /path/to/results \
  --whole-slide \
  --max-slides 1
```

### Run the complete dataset

```bash
bash run_inference.sh \
  --slides /path/to/slides \
  --weights /path/to/weights \
  --output /path/to/results \
  --whole-slide \
  --device cuda
```

For ROI processing, replace `--whole-slide` with:

```bash
--annotations /path/to/annotations
```

The runner requires a usable ROI for every slide in ROI mode. Use the same annotations and ROI policy as the reference run when reproducing OOF predictions.

Additional execution options:

| Argument | Description |
| --- | --- |
| `--whole-slide` | Process whole-slide tissue without requiring ROI annotations. |
| `--annotations` | Specify the ROI annotation directory. |
| `--max-slides 1` | Limit processing to one slide for a smoke test. |
| `--device auto` | Automatically use CUDA when available. |
| `--device cuda` | Require a visible CUDA GPU. |
| `--device cpu` | Run on the CPU. |
| `--batch-size 8` | Reduce feature extraction batch size. |
| `--num-workers 0` | Disable multiprocessing data workers. |

Quote paths containing spaces.

Each invocation creates a separate `robin-run.*` directory under the specified output directory, containing:

```text
patches/
features/
predictions.csv
```

The prediction file is generated after successful completion.

Treat `--max-slides` results as a smoke test because this option may select only some slides belonging to a patient.

A failed stage stops execution before the following stage. Rerunning the launcher creates a fresh run directory.

### Install the environment separately

The launcher automatically builds the default environment in the project’s `env/` directory if it is missing.

Internet access is required for pip, GitHub, and the initial encoder download.

On clusters that restrict compute-node internet access, install the environment from a permitted node and make the encoder available in a shared Hugging Face cache before submitting the job.

Keep the same `HF_HOME` on the download and compute nodes.

```bash
bash install.sh
source env/bin/activate
```

Set `PYTHON_MODULE` to your cluster's Python 3.11 module if required.

Set `ENV_PREFIX` to an absolute path for a custom environment and export the same value during installation and execution.

For a CPU-only environment:

```bash
TORCH_FLAVOR=cpu bash install.sh
```

The installer records dependency versions and the dependency patch in:

```text
build_records/<job-or-local>.<suffix>/
```

Existing environments are kept intact. If installation stops midway, inspect the logs and rerun with a fresh `ENV_PREFIX`.

### Core dependencies

| Dependency | Version |
| --- | --- |
| Python | 3.11 |
| PyTorch | 2.10.0 |
| torchvision | 0.25.0 |
| timm | 1.0.25 |
| h5py | 3.15.1 |
| FastSlide | 0.6.0 |
| wsi-patching | 0.5.2 (patched) |

Allow sufficient storage for the model cache, environment, and patch data at all three scales.

For comparison with features generated using FastSlide 0.5.2, verify patch pixels and coordinates on representative slides before relying on equivalent predictions.

## 3. Run on a SLURM cluster

Ensure that the Python environment and model cache are accessible from the compute node.

Submit the following command from the project directory:

```bash
sbatch --gres=gpu:1 run_inference.slurm \
  --slides /path/to/slides \
  --weights /path/to/weights \
  --output /path/to/results \
  --whole-slide \
  --device cuda
```

Adapt the account, partition, GPU request, memory, and execution time to your cluster configuration.

The same job can install the environment before execution if the compute node has internet access.

To build the environment separately:

```bash
sbatch build_env.slurm
```

Set `ROBIN_PROJECT` to the absolute project directory if submitting from another location.

Execution logs are available in:

```text
robin_<jobid>.out
robin_<jobid>.err
```

For CPU execution, omit the GPU request and use `--device cpu`.

## 4. Run individual stages

The pipeline stages can also be executed independently, allowing existing patches or embeddings to be reused.

Activate the environment from the project directory:

```bash
source env/bin/activate
```

### Stage 1 — Multiscale patch extraction

```bash
python extract_multiscale_patches.py \
  --slide-root /path/to/slides \
  --output-root /path/to/patches
```

Patches are stored as:

```text
mpp_<scale>/<patient>/<slide>_tiles.h5
```

Each file contains patch images and coordinates.

For ROI processing, add:

```bash
--annotation-root /path/to/annotations \
--require-annotation
```

### Stage 2 — H-Optimus-1 feature extraction

```bash
python extract_features.py \
  --patches-root /path/to/patches \
  --features-root /path/to/features
```

The fixed H-Optimus-1 encoder generates unnormalized float32 embeddings containing 1,536 elements per patch.

The pipeline uses three spatial resolutions:

| Scale | Resolution |
| --- | --- |
| Fine | 0.50 MPP |
| Intermediate | 1.00 MPP |
| Coarse | 2.00 MPP |

Embeddings are stored as:

```text
mpp_<scale>/<patient>/<slide>_tiles.pt
```

All three scales must be present.

Keep `FEATURE_EXTRACTION_SUMMARY.json` with the extracted feature tensors.

If extraction stops, rerun with `--overwrite` for the same slide set or use a clean feature directory.

Prediction rejects incomplete feature extraction reports.

The feature root must support advisory file locks. Reading a legacy feature directory for the first time requires permission to create its lock file.

### Stage 3 — Patient-level MIL inference

```bash
python predict.py \
  --features-root /path/to/features \
  --weights-dir /path/to/weights \
  --output /path/to/predictions.csv
```

For original training features that predate the extraction report, verify row alignment across scales and use:

```bash
--allow-legacy-features
```

This option does not bypass reports explicitly marked as incomplete.

## 5. Reproduce out-of-fold predictions

To reproduce the original OOF predictions, add:

```bash
--oof-reference /path/to/all_cv_predictions_correct.csv
```

This argument is supported by both the full pipeline launcher and the individual prediction script.

Patient directory names must match the identifiers in the reference CSV.

Only the held-out model associated with each patient is used for OOF reproduction.

Provide every checkpoint represented by the patients being processed. For the complete reference cohort, all five checkpoints are required.

The prediction script reports:

- Class prediction agreement.
- Maximum absolute probability difference across processed patients.

The original reference CSV must be obtained separately and should not be committed to the repository if it contains confidential patient information.

## 6. Repository structure

```text
MultiScale_MIL_Inferences/
├── README.md
├── LICENSE
├── .gitignore
├── .gitattributes
├── install.sh
├── build_env.slurm
├── run_inference.sh
├── run_inference.slurm
├── extract_multiscale_patches.py
├── extract_features.py
├── feature_run.py
├── mil_model.py
├── predict.py
└── weights/
    ├── fold_1.pt
    ├── fold_2.pt
    ├── fold_3.pt
    ├── fold_4.pt
    └── fold_5.pt
```

Model checkpoints are managed using Git LFS. Patient slides, extracted features, reference prediction files, generated outputs, and local environments are excluded from version control.

## 7. Troubleshooting

| Error | What to check |
| --- | --- |
| Python 3.11 unavailable | Install Python 3.11 with venv support or set `PYTHON_MODULE`. |
| No slides found | Check the patient directory structure and supported slide extensions. |
| Missing ROI | Check patient directory names, slide stems, and annotation formats. |
| Hugging Face 401/403 | Confirm model access and the shell's `HF_TOKEN`. |
| CUDA unavailable | Check GPU drivers, SLURM GPU allocation, and the installed PyTorch build. |
| Out of memory | Reduce the extraction batch size. For large MIL bags, consider CPU inference with sufficient RAM. |
| Disk quota exceeded | Use scratch or project storage for outputs and the model cache. |
| Incomplete feature extraction | Complete extraction using `--overwrite` or use a clean feature directory. |
| Missing model checkpoints | Run `git lfs pull` and verify that the checkpoint files are available. |

## 8. Data privacy and reproducibility

Patient-level data, pathology slides, annotations containing confidential information, and authentication credentials should not be committed to this repository.

For reproducible inference, maintain consistent patch extraction settings, spatial resolutions, ROI policies, encoder versions, feature alignment, and model checkpoints.

Review the applicable permissions and licensing terms before redistributing trained checkpoints or using external pretrained models.
