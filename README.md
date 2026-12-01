# Titanic

Survival prediction for Kaggle’s Titanic competition using classical classifiers and a PyTorch multilayer perceptron (MLP). [Kaggle competition](https://www.kaggle.com/competitions/titanic)

**Best recorded local CV accuracy: 82.04%** with the PyTorch MLP and grouped cabin-deck features (`exp6`).

## Results

Both models use the same five stratified folds. Preprocessing is fitted on each fold’s training rows. The table records mean accuracy and its standard deviation across folds from the saved runs. Accuracy can vary with the installed library versions and runtime settings.

<details>
<summary>Accuracy by feature experiment</summary>

| Experiment | Features added to the baseline | Logistic regression | PyTorch MLP |
|---|---|---:|---:|
| `baseline` | — | 78.90% ± 1.95 pp | 81.37% ± 1.83 pp |
| `exp1` | Fare per family member and ticket frequency | 78.90% ± 2.20 pp | 80.36% ± 1.10 pp |
| `exp2` | Number of relatives aboard | 78.90% ± 1.95 pp | 81.71% ± 1.45 pp |
| `exp3` | Traveling alone | 79.46% ± 1.80 pp | 81.93% ± 1.52 pp |
| `exp4` | Number of relatives aboard and traveling alone | 79.46% ± 1.80 pp | 81.71% ± 2.24 pp |
| `exp5` | Age bands | **80.81% ± 2.21 pp** | 80.70% ± 1.36 pp |
| `exp6` | Grouped cabin decks | 79.24% ± 1.64 pp | **82.04% ± 1.24 pp** |
| `all` | All engineered features | 80.25% ± 1.77 pp | 80.13% ± 1.26 pp |

</details>

The baseline uses passenger class, sex, siblings and spouses aboard, parents and children aboard, fare, and age.

## Run locally

From the repository root, create the Python 3.11 environment with Conda.

```bash
conda env create -f environment.yml
conda activate titanic
```

Download `train.csv` and `test.csv` and place them in `data/`. [Kaggle data](https://www.kaggle.com/competitions/titanic/data)

```bash
python main.py
```

The script evaluates the configured model across all selected feature experiments, refits it on all labeled passengers using the highest-scoring feature set, and predicts survival for the Kaggle test set.

<details>
<summary>Configuration options</summary>

Edit [config.py](config.py) to select a model or change the experiment settings.

| Setting | Options |
|---|---|
| `MODE` | `DL` (default) for the MLP or `ML` for classical models |
| `MODEL_NAME` | `logreg` (default in ML mode), `knn`, `tree`, `forest`, `cat`, `light`, or `xg` |
| `USE_ENSEMBLE` | Set to `True` in ML mode to combine the models in `ENSEMBLE_MODELS` |
| `ENSEMBLE_TYPE` | `hard`, `soft`, `stack_logreg`, or `stack_ridge` |
| `EXPERIMENTS` | Feature sets to evaluate, from `baseline` through `exp1`–`exp6` and `all` |
| `CV_SPLITS`, `RANDOM_STATE` | Fold count and seed. Defaults are `5` and `888`. |
| `N_EPOCHS`, `LR` | MLP training epochs and learning rate. Defaults are `45` and `0.003`. |

</details>

## Outputs

- `results/cv_results_ml.csv` or `results/cv_results_dl.csv` records the model, feature experiment, mean accuracy, standard deviation, and each fold’s accuracy.
- `submission/submission_ml.csv` or `submission/submission_dl.csv` contains the `PassengerId` and `Survived` columns for Kaggle.

## Notebooks

- [Exploratory data analysis](notebooks/eda/titanic.ipynb)
- [Classical ML experiments](notebooks/experiments/titanic_ml.ipynb)
- [PyTorch experiments](notebooks/experiments/titanic_dl.ipynb)

The notebooks import modules from the project root. For JupyterLab, launch it from that directory with the root on `PYTHONPATH`.

```powershell
$env:PYTHONPATH = (Get-Location).Path
jupyter lab
```
