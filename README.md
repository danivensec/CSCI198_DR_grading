# CSCI 198 Senior Project: Diabetic Retinopathy Grading

Grading diabetic retinopathy (DR) severity from retinal fundus images using the BiomedCLIP vision-language model, LoRA fine-tuning and LLaVA-Med-guided preprocessing.

## Dataset

[APTOS 2019 Blindness Detection (Kaggle)](https://www.kaggle.com/c/aptos2019-blindness-detection)

The images are not included in this repository. Download them from Kaggle after accepting the competition rules.

Grades: 0 = No DR, 1 = Mild, 2 = Moderate, 3 = Severe, 4 = Proliferative DR.

### Data split

All training, validation, and test data come from **my own single stratified split** of the labeled `train.csv`, made with **random seed 42**. It is not an official Kaggle split.

| Split | Share | Images |
|---|---|---|
| Training | 70% | 2,562 |
| Validation | 15% | 550 |
| Test (held out) | 15% | 550 |

The split is created by `make_splits` in `src/data_utils.py`, which saves `train_split.csv`, `val_split.csv` and `test_split.csv`.

## Experimental conditions

| Condition | Approach |
|---|---|
| A | Zero-shot classification with BiomedCLIP |
| B | Frozen BiomedCLIP embeddings with logistic regression |
| C | BiomedCLIP with LoRA, using a cross-entropy (CE) or CORAL ordinal head |
| D | Condition C training on images preprocessed with a method chosen by LLaVA-Med |

C and D were run both unweighted and with class weighting. The primary metric is Quadratic Weighted Kappa (QWK).

## Repository structure

- `src/`: shared code (data splits, models, LoRA, CORAL, training, metrics)
- `baselines/`: data split, Conditions A and B, initial Condition C training, and the A/B test
- `llava_preprocessing/`: LLaVA-Med preprocessing (`LLaVA_Med.ipynb`, and `LLaVA_for_test_images.ipynb` for the test set)
- `unweighted/`: unweighted Conditions C and D
- `weighted/`: class-weighted Conditions C and D
- `utils/`: Git and Google Drive helper notebooks

## How to run

The notebooks were written for Google Colab with Google Drive.

1. Install the packages: `pip install -r requirements-colab.txt`
2. Download the dataset and edit the path cells to match your Drive.
3. Create the split using `baselines/CSCI198_DR_Grading_Colab.ipynb`.
4. Run Conditions A and B.
5. For Condition D, run the notebooks in `llava_preprocessing/` (they set up a separate Python 3.10 environment).
6. Train Conditions C and D, then run the test notebooks.

## Note on CORAL

The first CORAL implementation was incorrect. For corrected CORAL results, use the notebooks ending in `CORAL_ONLY`.

Model checkpoints and preprocessed images are not included.
