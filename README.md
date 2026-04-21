# HCM-CGE-GAN

Non-contrast Cine MRI to virtual LGE generation and fibrosis analysis for hypertrophic cardiomyopathy (HCM).

## Overview

**HCM-CGE-GAN** is a deep generative learning project for **non-contrast cardiac MRI analysis in hypertrophic cardiomyopathy (HCM)**. The project aims to reduce repeated gadolinium exposure by directly generating **virtual late gadolinium enhancement (LGE)** images from **non-contrast Cine MRI sequences**.

Built on a multi-plane spatiotemporal generative framework inspired by prior work, this project further introduces two HCM-oriented extensions:

- **Unsupervised fibrosis pseudo-label generation** using a **Gaussian Mixture Model (GMM)**, enabling high-quality myocardial fibrosis masks without manual slice-by-slice annotation.
- **Clinical correlation and regression validation**, linking pixel-level generation performance to clinically meaningful scar burden measurements.

According to the project description, the generated images achieved **high clinical consistency** with true LGE-derived fibrosis burden, with a highly significant association (**P < 0.001**). fileciteturn0file0L1-L20

## Key Features

- Generate virtual LGE from non-contrast Cine MRI
- Designed for **HCM patchy fibrosis** patterns
- Unsupervised fibrosis extraction using **GMM**
- Contrast-style clustering using **K-Means**
- Spatiotemporal generator with **dual-branch U-Net + HOTT-ConvLSTM + conditional discriminator**
- Pixel-level evaluation with **PSNR, SSIM, Dice, scar burden quantification**
- Clinical validation with **Pearson correlation, R², P value, and regression plots** fileciteturn0file0L21-L55

## Analysis Pipeline

The project follows a six-phase medical imaging AI workflow:

### Phase 1. Data registration and extraction
Scripts:
- `1_extract_data.py`
- `2_extract_data.py`

Main tasks:
- Traverse raw DICOM data from HCM cases
- Align Cine and LGE slices using spatial and temporal constraints
- Resample images to **0.89 × 0.89 mm**
- Apply **192 × 192** center cropping

### Phase 2. Unsupervised pseudo-label generation and contrast clustering
Script:
- `2_generate_labels.py`

Main tasks:
- Extract blood pool and myocardial ring regions using geometric priors
- Cluster LGE contrast styles into 5 classes using **K-Means**
- Segment high-intensity fibrosis regions in myocardium using **GMM**
- Generate binary `pseudo_mask` labels without manual annotation

### Phase 3–4. Model training
Script:
- `train_cge.py`

Main tasks:
- Train the CGE generator for Cine-to-LGE translation
- Use a **dual-branch spatiotemporal U-Net** architecture
- Integrate **HOTT-ConvLSTM** and a projection conditional discriminator
- Increase perceptual loss weighting to better learn patchy fibrosis textures in HCM

### Phase 5. Inference and pixel-level evaluation
Script:
- `evaluate_hcm.py`

Main tasks:
- Load trained checkpoint weights
- Generate virtual LGE from Cine input
- Evaluate image fidelity using **PSNR** and **SSIM**
- Extract fibrosis with **FWHM**
- Compute **Dice** and scar size percentage

### Phase 6. Clinical correlation analysis
Script:
- `analyze_metrics.py`

Main tasks:
- Aggregate real vs predicted scar burden
- Perform **Pearson correlation**, **linear regression**, **R²**, and significance testing
- Export publication-ready regression plots fileciteturn0file0L21-L55

## Repository Structure

```text
.
├── 1_extract_data.py
├── 2_extract_data.py
├── 2_generate_labels.py
├── train_cge.py
├── evaluate_hcm.py
├── analyze_metrics.py
├── training_data_raw/          # optional intermediate aligned data
├── training_data_labeled/      # core training dataset
├── checkpoints_hcm/            # trained model checkpoints
└── evaluation_results/         # final quantitative and clinical evaluation outputs
```

### Data files

#### `training_data_raw/`
Intermediate files containing aligned and cropped Cine and real LGE arrays.

#### `training_data_labeled/`
Core labeled training set. Each `.npz` file may contain:
- `cine`: input non-contrast dynamic Cine sequence
- `lge`: real LGE ground truth
- `class_id`: contrast style label (0–4)
- `pseudo_mask`: fibrosis binary mask extracted by GMM

#### `checkpoints_hcm/`
Model checkpoints saved during training, including the final generator weights.

#### `evaluation_results/`
Key outputs demonstrating model value:
- `hcm_cge_evaluation_metrics.csv`
- `correlation_regression_plot.png`
- `[PatientID]_comparison.png` fileciteturn0file0L56-L87

## Requirements

Suggested environment:

- Python 3.9+
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-image
- Scikit-learn
- Seaborn
- PyDICOM
- SimpleITK

The original project description states compatibility with both **multi-core CPU servers** and **mainstream GPU platforms**. fileciteturn0file0L97-L100

Install dependencies manually or via your own environment file:

```bash
pip install torch torchvision numpy pandas scikit-image scikit-learn seaborn pydicom SimpleITK
```

## Quick Start

> Note: command-line arguments may need to be adapted to your local implementation.

### 1. Prepare and align data

```bash
python 1_extract_data.py
python 2_extract_data.py
```

### 2. Generate pseudo-labels

```bash
python 2_generate_labels.py
```

### 3. Train the model

```bash
python train_cge.py
```

### 4. Run inference and evaluation

```bash
python evaluate_hcm.py
```

### 5. Perform clinical correlation analysis

```bash
python analyze_metrics.py
```

## Main Results

Based on the project summary:

- Predicted fibrosis burden showed a **strong positive correlation** with the reference standard.
- Pearson correlation reached **r = 0.7435**.
- The coefficient of determination was **R² = 0.4540**.
- The association was highly significant with **P = 1.33e-62**.
- Mean absolute error for scar burden estimation was reported as **12.41%**, with a tendency toward mild overestimation. fileciteturn0file0L88-L96

These findings support the potential utility of this framework as a **low-cost, non-invasive follow-up or screening tool** for myocardial fibrosis assessment in HCM. fileciteturn0file0L88-L96

## Clinical Interpretation

This project is designed to support the following clinical scenario:

- Avoid repeated gadolinium exposure in patients requiring longitudinal cardiac MRI follow-up
- Provide fibrosis burden estimation from routine non-contrast Cine MRI
- Facilitate quantitative comparison between generated and true LGE-derived scar burden

The generated virtual enhancement patterns are intended to serve as a **research tool** and should not be used for direct clinical decision-making without independent validation.

## Reproducibility Notes

To improve reproducibility, consider adding the following files when open-sourcing this repository:

- `requirements.txt` or `environment.yml`
- Example configuration file
- Data preprocessing notes
- Dataset access statement
- Model checkpoint release notes
- Random seed settings

## Data Availability and Privacy

This repository may involve **clinical cardiac MRI data**. Please make sure that:

- all shared images are fully de-identified,
- no protected health information (PHI) is included,
- data sharing complies with institutional review and local regulations.

If the raw dataset cannot be released, it is recommended to provide:

- code only,
- a synthetic example,
- or a small de-identified demo dataset.

## Suggested Citation

If you use this repository in academic work, please cite:

```bibtex
@misc{hcm_cge_gan,
  title={HCM-CGE-GAN: Non-contrast Cine MRI to Virtual LGE Generation and Fibrosis Analysis for Hypertrophic Cardiomyopathy},
  author={Your Name or Team},
  year={2026},
  howpublished={GitHub repository}
}
```

## License

Choose an open-source license before release. For most academic code repositories, one of the following is appropriate:

- **MIT License**: simple and permissive
- **Apache-2.0**: permissive with explicit patent language
- **GPL-3.0**: stronger copyleft requirement

If you only want others to read and reproduce but not freely repackage the code, define the license carefully before publication.

## Acknowledgments

This repository is based on a non-contrast LGE generation idea and further extends it for HCM-specific fibrosis modeling, unsupervised pseudo-labeling, and clinical regression validation. fileciteturn0file0L1-L20
