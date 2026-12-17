# Predicting menstrual onset from daily diaries

**EPFL · CS-433 Machine Learning · Project 2 · Fall 2026**  
Chloé Achtari, Lou Colombiès and Erine Genilloud

Given a participant's diary entry for today, can we predict whether their next menstrual period will start **within the next seven days**? We compare a calendar rule based on the expected onset date with logistic regression, gradient boosting, a random forest and a multilayer perceptron (MLP). The models combine cycle timing and participant characteristics with reported symptoms and cervical mucus observations.

Use [train.py](train.py) to reproduce the main model comparison. The [notebooks](notebooks/) walk through data exploration, cleaning, model development and additional experiments. The training pipeline is runnable directly from the raw files without executing any notebooks.

## Data access

The study contains sensitive health information from 116 participants. The raw and cleaned datasets are restricted. To enquire about access, contact the project authors through the [repository maintainer](https://github.com/egenilloud) for an introduction to the [collaborating lab](https://www.digitalepidemiologylab.org/). Access is subject to the lab's approval.

Once authorised, place the three files below in `data/raw/` at the repository root. Preserve the original file names, column names and participant fold assignments.

| File | Contents |
| --- | --- |
| `menstrual_cycles_data.csv` | Daily bleeding, symptoms and other diary observations |
| `metadata.csv` | Participant characteristics and self-reported cycle length |
| `calendar.csv` | Calendar table supplied with the study |

Keep raw files, cleaned tables, participant-level predictions and notebook outputs containing individual records private. Clear sensitive cell outputs before sharing notebooks.

## Environment setup

Use Git and a 64-bit Python installation. Python 3.11 is recommended for the dependency versions in [requirements.txt](requirements.txt). A CPU is sufficient.

```bash
git clone https://github.com/egenilloud/CS433_project2.git
cd CS433_project2
```

Create and activate a virtual environment using the commands for your system.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Run the following commands from the repository root with the environment active.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python train.py --cfg job
```

The last command prints the training configuration without loading study data. Check that the horizon is 7, the test fold is 0 and `evaluation.run_test` is false.

## Reproduce the main comparison

With the three CSVs in place, run cross-validation.

```bash
python train.py
```

The script cleans the raw tables, saves them in `data/processed/` and builds one example per eligible diary day. The default comparison uses complete diaries and excludes days before the first identified onset. A positive label means an onset occurs in the next seven days.

1. Participants in folds 1, 2 and 3 form the development set. Each fold serves once as validation, with the other two used for training. All observations from a participant stay in the same fold.
2. The script ranks the four learned models by mean validation average precision (AP). It also scores the calendar baseline. For each learned model, it chooses the threshold that maximises F1 on pooled out-of-fold predictions.
3. It refits the models on the full development set. The MLP uses the median of the best epochs across folds.

To reproduce the final evaluation after fixing the configuration, run the command below. This repeats training and evaluates the models and calendar rule on held-out fold 0.

```bash
python train.py evaluation.run_test=true
```

### Reference results

For the seven-day comparison, the random forest had the highest mean validation AP among the learned models. The calendar rule scored slightly higher on test AP. Model selection used validation AP throughout.

| Method | Validation AP, mean ± SD | Test AP | Test ROC AUC | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Calendar | 0.7306 ± 0.0625 | 0.8337 | 0.9517 | 0.7273 |
| Random forest | 0.7973 ± 0.0409 | 0.8252 | 0.9561 | 0.7660 |

### Where to find the outputs

Hydra prints the run directory as `Output directory` at startup. Look there for the files from that run.

| Output | What to check |
| --- | --- |
| `settings.yaml` | Resolved configuration, including command-line overrides |
| `fold_scores.csv` | AP and positive class prevalence for each model and validation fold |
| `cv_results.csv` | Mean AP, standard deviation, thresholds and selected model |
| `comparison.csv`, `metrics.json` | Summary with test metrics when enabled |
| `*_model.joblib`, `nn.pt`, `nn_preprocess.joblib` | Fitted pipelines, MLP weights and preprocessing |
| `coefficients.csv` | Logistic regression coefficients |
| `roc-pr.png` | Random forest ROC and precision–recall curves when test evaluation is enabled |

The calendar threshold is a number of days. The learned models use score thresholds.

## Run the notebooks

Install the notebook tools in the same environment. Notebook 06 uses SHAP for feature interpretation.

```bash
python -m pip install jupyterlab ipykernel "shap==0.46.0"
python -m ipykernel install --user --name menstrual-onset --display-name "Python (MenstrualOnset)"
python scripts/prepare_data.py
python -m jupyterlab
```

The preparation script creates the cleaned tables needed by the modelling notebooks. You can skip this step if the default training run already generated them. In JupyterLab, open `notebooks/`, select **Python (MenstrualOnset)** and run each notebook from top to bottom. In VS Code, open the repository folder and select the same kernel in the notebook editor.

| Notebook | Purpose |
| --- | --- |
| [01_data_overview](notebooks/01_data_overview.ipynb) | Inspect the raw tables, diary coverage and missing days |
| [02_cleaning](notebooks/02_cleaning.ipynb) | Examine missing entries, bleeding episodes and the onset definition |
| [03_calendar](notebooks/03_calendar.ipynb) | Compare observed and reported cycle lengths and explore the calendar baseline |
| [04_logistic_regression](notebooks/04_logistic_regression.ipynb) | Fit and interpret the linear baseline |
| [05_gradient_boosting](notebooks/05_gradient_boosting.ipynb) | Evaluate histogram-based gradient boosting and feature importance |
| [06_random_forest](notebooks/06_random_forest.ipynb) | Explore forest settings, class weights, thresholds and feature contributions |
| [07_horizon_experiments](notebooks/07_horizon_experiments.ipynb) | Compare prediction horizons and the treatment of truncated cycles |
| [08_neuralnetwork](notebooks/08_neuralnetwork.ipynb) | Train the MLP and compare training settings |

Notebook 07 runs [scripts/run_experiments.py](scripts/run_experiments.py) if `outputs/metrics/results_folds.csv` is missing. Set `RERUN = True` in the notebook to refresh cached results, or run the experiment grid directly after preparing the data.

```bash
python scripts/run_experiments.py
```

The script writes per-fold scores and their summary to `outputs/metrics/results_folds.csv` and `outputs/metrics/results_summary.csv`. Individual notebooks explore different settings. Use the same-run `comparison.csv` from `train.py` for the main report table.

## Code organisation

| Path | Role |
| --- | --- |
| [src/data/](src/data/) | CSV loading, diary cleaning, onset identification, feature engineering and participant splits |
| [src/configs/](src/configs/) | Hydra configuration files |
| [src/model/](src/model/) | Logistic regression, gradient boosting, random forest and MLP implementations |
| [src/trainer/tabular.py](src/trainer/tabular.py) | Tabular model utilities, including coefficient extraction |
| [src/evaluation/](src/evaluation/) and [src/visualisation/](src/visualisation/) | Evaluation metrics, threshold analysis and plots |
| [scripts/](scripts/) | Standalone data preparation and experiment grid |
| [results/](results/) | Saved outputs from individual model notebooks |
| `outputs/` | Locally generated training and experiment runs |

## Credits and licence

This project builds on [Petr Grinberg's PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template). The analysis uses [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/), [Hydra](https://hydra.cc/), [Matplotlib](https://matplotlib.org/) and [SHAP](https://shap.readthedocs.io/).

The [MIT licence](LICENSE) covers the code. Access to the study data is governed separately by the collaborating lab.
