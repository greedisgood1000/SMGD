# SMGD: Structured Multi-modal Graph Disentanglement for Psychiatric Diagnosis

Official implementation of SMGD for multi-modal neuroimaging diagnosis.

## Data Preparation

The `data/` directory contains the processed neuroimaging datasets used in this study:

* **ABIDE (Autism Brain Imaging Data Exchange)**: Includes `ABIDE_I_FC_GM_246.pth` (functional connectivity features) and `ABIDE_I.xlsx` (phenotypic information).
* **SRPBS (Strategic Research Program for Brain Sciences)**: Includes `SRPBS_SC.pth` (structural connectivity features) and `SRPBS.xlsx` (phenotypic information).

## Usage

### Training

```bash
python main.py --data_path ./data/ABIDE_I_FC_GM_246.pth --result_dir ./results