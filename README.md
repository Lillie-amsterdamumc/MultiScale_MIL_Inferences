# Robin

Robin takes whole-slide pathology images (WSIs) through three stages:
aligned multiscale patches, H-Optimus-1 embeddings, and patient-level
classification. It can run from a Linux terminal or as one SLURM job.

## 1. Prepare your inputs

Use Linux with Bash, Python 3.11 with `venv`, and Git. On Windows, use
WSL2 with a Linux distribution and keep the project and large outputs on its
Linux filesystem where possible. Native Windows and macOS are not validated.
SLURM is optional. A CUDA GPU is strongly recommended for feature extraction.
CPU execution is available and can take substantially longer.

Extract the ZIP, open a terminal in the `Robin` folder, and arrange the inputs:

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
annotations/             # required only for ROI runs
  patient_001/
    slide_A.xml
    slide_B.xml
  patient_002/
    slide_C.geojson
```

Name each patient directory with its patient ID. All slides in that directory
contribute to one prediction. Discovery accepts `.tiff`, `.tif`, `.mrxs`,
`.isyntax`, `.svs` and `.ndpi`, case-insensitively. FastSlide must be able to
decode your specific files. Keep any scanner-generated companion files beside
their slides. For ROI runs provide an ASAP XML or GeoJSON annotation for each
slide, under the same patient ID and with the matching slide stem.

Use the original Robin trained weights. The ZIP contains the model
architecture and an OOF reference CSV. Obtain checkpoints from the project
owner. Each fold may use either `fold_N.pt` or `fold_N/best_model.pt`.
The checkpoint must be the raw state dict expected by `mil_model.py`.

## 2. Run the entire pipeline

If the H-Optimus-1 download requires authentication, accept the model access
terms with your Hugging Face account and provide your own `HF_TOKEN` in the
shell environment before running. For example, enter it without echoing it
or writing it into shell history:

```bash
read -rsp 'Hugging Face token: ' HF_TOKEN
echo
export HF_TOKEN
```

Run a one-slide smoke test:

```bash
bash run_robin.sh --slides /path/to/slides --weights /path/to/weights \
  --output /path/to/results --whole-slide --max-slides 1
```

For ROI processing, replace `--whole-slide` with
`--annotations /path/to/annotations`. The runner then requires a usable ROI
for every slide. Use the same annotations and ROI policy as your reference
run for OOF reproduction. Remove `--max-slides 1` for the full input set.
Quote paths containing spaces. Use `--device cpu` for CPU execution or
`--device cuda` to require a visible CUDA GPU. The default `auto` uses CUDA
when available. Use `--batch-size 8` or `--num-workers 0` for a smaller test.

Each invocation creates a separate `robin-run.*` directory under `--output`.
It contains `patches/`, `features/`, and, on success, `predictions.csv`.
Treat `--max-slides` results as a smoke test because it can select only some
slides for a patient. A failed stage stops the job before the following
stage, and a rerun through this launcher starts a fresh run directory.

### Install the environment separately when needed

The launcher builds the default environment in `Robin/env` if it is missing.
Internet is needed for pip, GitHub and the first encoder download. On
clusters that restrict compute-node internet, install from a permitted node
and make the encoder available in a shared Hugging Face cache before you
submit. Keep the same `HF_HOME` on the download and compute nodes.

```bash
bash install.sh
source env/bin/activate
```

Set `PYTHON_MODULE` to your cluster's Python 3.11 module if required. Set
`ENV_PREFIX` to an absolute path for a custom environment and export the same
value for installation and execution. For a CPU-only build use
`TORCH_FLAVOR=cpu bash install.sh`. The installer records versions and the
dependency patch in `build_records/<job-or-local>.<suffix>/`. It keeps
existing environments intact. If a build stops midway, inspect the logs and
rerun with a fresh `ENV_PREFIX`.

The installer pins Torch 2.10.0, torchvision 0.25.0, timm 1.0.25, h5py
3.15.1, and FastSlide 0.6.0 with patched wsi-patching v0.5.2. Allow space for
the model cache and the three copies of patch data as well as the environment.
For comparison with features created by FastSlide 0.5.2, verify patch pixels
and coordinates on a few slides before relying on equivalent predictions.

## 3. Run on a SLURM cluster

With the environment and model cache accessible from the compute node,
submit this command from the Robin folder. Adapt account, partition, GPU
request, memory and time to your cluster.

```bash
sbatch --gres=gpu:1 run_robin.slurm \
  --slides /path/to/slides --weights /path/to/weights \
  --output /path/to/results --whole-slide --device cuda
```

The same run job can install the environment first if the compute node has
internet. For a separate install job use `sbatch build_robin_env_portable.slurm`.
Set `ROBIN_PROJECT` to the absolute Robin folder if submitting from elsewhere.
See `robin_<jobid>.out` and `robin_<jobid>.err` for the run logs. For a CPU
job omit the GPU request and use `--device cpu`.

## 4. Run individual stages or reuse existing data

Activate the environment first. From the Robin folder:

```bash
source env/bin/activate

python extract_multiscale_patches.py --slide-root /path/to/slides \
  --output-root /path/to/patches
python extract_features.py --patches-root /path/to/patches \
  --features-root /path/to/features
python predict.py --features-root /path/to/features --weights-dir /path/to/weights \
  --output /path/to/predictions.csv
```

- Patches are stored as `mpp_<scale>/<patient>/<slide>_tiles.h5` with
  images and coordinates. For the individual patch script, add
  `--annotation-root DIR --require-annotation` to enforce ROI processing.
- The fixed H-Optimus-1 encoder saves unnormalized float32 embeddings as
  `mpp_<scale>/<patient>/<slide>_tiles.pt`, one 1536-element vector per patch.
  All three scales, 0.50, 1.00 and 2.00 MPP, must be present. Keep the
  `FEATURE_EXTRACTION_SUMMARY.json` report with the tensors.
- If feature extraction stops, rerun with `--overwrite` for the same
  slide set or use a clean feature directory. Prediction blocks an
  incomplete extraction report. The feature root must support advisory
  file locks. A first read of a legacy directory needs permission to
  create its lock file.
- For original training features that predate the extraction report,
  verify row alignment across scales and pass `--allow-legacy-features`
  to the individual prediction script. This flag still rejects a report
  marked incomplete.

### Reproduce OOF predictions

Add `--oof-reference all_cv_predictions_correct.csv` to either the full
launcher or the individual prediction command. The patient folder names
must match the CSV. Only the held-out model for each patient is used. Supply
every checkpoint represented by the patients being processed. For the full
reference cohort, supply all five. Prediction reports class agreement and
the maximum absolute probability difference over the processed patients.

### Common errors

| Error | What to check |
| --- | --- |
| Python 3.11 unavailable | Install Python 3.11 with venv support or set `PYTHON_MODULE`. |
| No slides found | Check the `slides/<patient>/<slide>` directory layout and file extension. |
| Missing ROI | Check patient directory, slide stem and annotation format. |
| Hugging Face 401/403 | Confirm model access and the shell's `HF_TOKEN`. |
| CUDA unavailable | Check driver, job GPU allocation and whether the environment is CPU-only. |
| Out of memory | Reduce `--batch-size` for extraction. If prediction fails on a large bag, run the individual prediction stage on CPU with enough RAM. |
| Disk quota exceeded | Use scratch or project storage for run output and model cache. |
