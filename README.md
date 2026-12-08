# SIGMA-VAE
 
**Sketched Isotropic Gaussian Multi-View Autoencoder for Normative Modeling**
Zabihi et al., MICCAI 2026.
 
[![Paper](https://img.shields.io/badge/MICCAI%202026-Paper-blue)](https://papers.miccai.org/miccai-2026/0960-Paper3072.html)
[![PDF](https://img.shields.io/badge/PDF-open%20access-green)](https://papers.miccai.org/miccai-2026/paper/3072_paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--38239--9__51-lightgrey)](https://doi.org/10.1007/978-3-032-38239-9_51)
 
SIGMA-VAE is a multi-view normative model for structural brain MRI. It combines
(i) **Sketched Isotropic Gaussian Regularization (SIGReg)** for a hole-free,
Euclidean-valid latent geometry, (ii) **L0 sparsity gating** for automatic discovery
of a minimal, interpretable set of latent dimensions, and (iii) an **uncertainty-aware
W-score** that down-weights deviations by posterior variance. Individual atypicality is
quantified as the L2 norm of the active W-score vector.
 
## Repository structure
 
```
sigma_vae/            # core package (the method in the paper)
  models.py           # ConditionalMMVAE: per-view encoders/decoders, PoE fusion, L0 gate
  losses.py           # SIGReg + L0 + reconstruction + variance terms
  trainer.py          # two-phase training, latent extraction, W-scores, CSV export
  data.py             # multi-view CSV loading, subject alignment, scaling
  diagnostics.py      # check_disentanglement: latent vs age/sex independence
  evaluation.py       # Evaluator: per-view reconstruction, calibration, W-score figures
  train.py            # end-to-end script: edit CONFIG, run
data/example/         # synthetic CSVs + generator showing the expected input schema
pretrained_models/    # final weights, configs and fitted processor.pkl for the four ablations
interpretation/       # Fig. 3 perturbation / brain-rendering scripts (see note below)
```
 
## Installation
 
```bash
git clone https://github.com/mariam186/SIGMA-VAE.git
cd SIGMA-VAE
pip install -r requirements.txt
```
 
## Input data format
 
Three CSV files, one per view: **subcortical volumes**, **cortical thickness**,
**cortical surface area**. One row per subject. The three views are matched on
`subject_id` (inner join), so a subject must appear in all three files.
 
A runnable, synthetic example with the exact schema is in `data/example/`
(regenerate with `python data/example/make_example_data.py`).
 
**Metadata columns**
 
| Column         | Required | Used for |
|----------------|----------|----------|
| `subject_id`   | yes      | aligning the three views (inner join) |
| `age`          | yes      | covariate (auto-normalized as `age/100`) |
| `sex`          | yes      | covariate (`M/F`, `male/female`, `1/0` all accepted) |
| `diagnosis`    | test/eval only | group labels for evaluation (e.g. `healthy`/`patient`) |
| `dataset_name` | test/eval only | site/cohort labels for evaluation |
| `site`, `specific_diagnosis` | optional | dropped if present |
 
**Feature columns:** every remaining numeric column is treated as an ROI feature for
that view. The model trained in the paper uses 33 subcortical volumes, 68 cortical
thickness parcels, and 68 surface-area parcels (FreeSurfer v7.3,
Desikan–Killiany + aseg).
 
**Per-view cleaning.** `DataProcessor` (in `data.py`) drops the metadata columns above
plus a per-view list of non-ROI columns. By default, for the **subcortical** view it
drops global/ventricular measures that are not normative ROIs:
`non-WM-hypointensities, 3rd-Ventricle, 4th-Ventricle, 5th-Ventricle, eTIV,
EstimatedTotalIntraCranialVol`. To change what is excluded for a view, edit
`self.modality_drops` in `data.py`. Constant (all-zero) columns are dropped
automatically; features are scaled with a `RobustScaler` fit on the training set.
 
## Training
 
Edit the `CONFIG` block at the top of `sigma_vae/train.py`, set the data paths, then:
 
```bash
python sigma_vae/train.py
```
 
The four paper variants are selected with a single switch, `MODEL_VARIANT`:
 
| `MODEL_VARIANT` | Regularization | Sparsity | = |
|-----------------|----------------|----------|---|
| `kl`     | KL      | –  | Vanilla multi-view VAE |
| `kl_l0`  | KL      | L0 | KL + sparsity |
| `sigreg` | SIGReg  | –  | SIGReg, no sparsity |
| `full`   | SIGReg  | L0 | **SIGMA-VAE** |
 
Training is two-phase (structure discovery with active L0 + temperature annealing,
then fine-tuning with frozen gates). For the paper configuration set the raw latent
size `LATENT_DIM = 32`; L0 then selects the active dimensions (K\*=5 for the full model).
The decorrelation weight `DEC_WEIGHT` is `0`, so the optimized objective matches Eq. 2
in the paper.
 
## Pretrained models
 
`pretrained_models/` contains the final weights and config for all four ablations
(`sigma_vae_full`, `sigreg`, `kl_l0`, `kl_baseline`), plus each run's
`performance_summary.csv` and `processor.pkl`. Load a checkpoint with the matching class:
 
```python
import torch
from sigma_vae.models import ConditionalMMVAE
ckpt = torch.load("pretrained_models/sigma_vae_full/final_model.pth",
                  map_location="cpu", weights_only=False)
```
 
### Fitted data processor (`processor.pkl`)
 
`processor.pkl` stores the fitted `DataProcessor` state from training: the per-view
`RobustScaler` and the feature names/order. New data **must** be scaled with this
processor (not re-fit on the new data), otherwise latent codes and W-scores are not
comparable to the normative reference.
 
```python
from sigma_vae.data import DataProcessor
 
processor = DataProcessor(output_dir=".", scaler_type="robust")
processor.load("pretrained_models/sigma_vae_full/processor.pkl")
 
test = processor.load_test_data({
    "subcortical": "my_subcortical.csv",
    "cortical":    "my_cortical.csv",
    "surface":     "my_surface.csv",
})
```
 
Your CSVs must contain the same ROI columns as the training data (see `data/example/`
for the schema). The pickle was created with scikit-learn X.Y; other versions may warn
or fail to unpickle it.
 
> Weights are ~15 MB each. For GitHub, track `*.pth` with **Git LFS**, or attach them
> to a GitHub Release / Zenodo (a DOI is convenient to cite in the paper).
 
## Interpretation — Fig. 3 (perturbation analysis)
 
Fig. 3 is produced in two stages: **generate** perturbation maps from a trained model,
then **render** them on the brain. Run from inside this folder.
 
### 1. Generate — `perturbation_analysis.py`
Loads a checkpoint, perturbs each active latent dimension by ±SD, decodes through every
view's decoder, and writes one CSV per modality
(`perturbation_subcortical_*.csv`, `perturbation_cortical_*.csv`, `perturbation_surface_*.csv`).
 
- Edit the `Config` block: `CHECKPOINT_PATH` (default
  `../pretrained_models/sigma_vae_full/final_model.pth`) and `OUTPUT_DIR`.
- The model is rebuilt from the checkpoint's `model_state` via `sigma_vae.loader`
  (no pickled-object dependency), and `ACTIVE_DIMS` is taken automatically from the
  checkpoint's stored `active_indices` — so you don't hand-set which dimensions survived L0.
- The three example CSVs are only read to recover column/ROI names; point them at your own
  view files if your ROI set differs.
 
```bash
python perturbation_analysis.py
```
 
### 2. Render
- **`render_subcortical.py`** — maps the subcortical (aseg) perturbation CSV onto MNI
  slices. This is the panel **shown** in the paper.
- **`render_cortical_surface.py`** — maps the cortical thickness / surface-area
  perturbation CSVs onto fsaverage surfaces. These are the cortical/surface effects
  **described but not shown** in the paper.
 
Set each script's `CSV_PATH`/`OUTPUT_PATH` to the CSVs produced in step 1.
 
## Requirements
`pip install nilearn nibabel mne` (in addition to the repo's `requirements.txt`).
The renderers need FreeSurfer/`fsaverage` templates: the subcortical script expects
`~/mne_data/.../fsaverage/mri/aseg.mgz` (fetch with `import mne; mne.datasets.fetch_fsaverage()`),
and the cortical script uses nilearn's `fetch_surf_fsaverage()`. These templates are not
redistributed here.
 
> The subcortical panel is the published one; the cortical/surface renderers are provided
> so the full Fig. 3 analysis is reproducible.
 
 
## Citation
 
If you use this code or the pretrained models, please cite:
 
> Zabihi M., Dai S., Schmidt A., Preller K., Watrous A., Bornemann K., Cole J.,
> Marquand A., Yang Y., Wolfers T. **SIGMA-VAE: Sketched Isotropic Gaussian Multi-View
> Autoencoder for Normative Modeling.** In: *Medical Image Computing and Computer
> Assisted Intervention – MICCAI 2026*, LNCS 16894, pp. 535–545. Springer, 2026.
> [https://doi.org/10.1007/978-3-032-38239-9_51](https://doi.org/10.1007/978-3-032-38239-9_51)
 
```bibtex
@InProceedings{ZabMar_SIGMAVAE_MICCAI2026,
  author    = {Zabihi, Mariam and Dai, Sicheng and Schmidt, Andre and Preller, Katrin and Watrous, Andrew and Bornemann, Klaus and Cole, James and Marquand, Andre and Yang, Yanwu and Wolfers, Thomas},
  title     = {{SIGMA-VAE}: Sketched Isotropic Gaussian Multi-View Autoencoder for Normative Modeling},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026},
  series    = {Lecture Notes in Computer Science},
  volume    = {16894},
  pages     = {535--545},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-38239-9_51}
}
```
 
## Notes on data sharing
 
The example CSVs are synthetic. The released artifacts contain no subject-level data
(`pretrained_models/` holds only weights, configs, aggregate metrics, and fitted
scalers, i.e. per-ROI medians and IQRs of the training cohort).
 
