# NovaGen — Health Status Classification

A supervised machine-learning classification project that uses participant health indicators to classify health status. The project is framed around supporting population-health research, participant selection, and risk-stratified analysis.

> **Project type:** Binary classification  
> **Notebook:** `NovaGen.ipynb`  
> **Target column:** `Target`  
> **Notebook dataset size:** 9,549 records (the assignment brief describes approximately 9,800 participants)

## Problem statement

NovaGen Research Labs is described in the assignment as a biomedical research institute studying how health conditions and lifestyle factors relate to health outcomes. The goal is to build a model that classifies participants into the two target classes represented by `Target`.

The model is intended as a research-support tool. It should not be treated as a clinical diagnosis, medical advice, or a substitute for review by qualified healthcare professionals.

## Dataset

The assignment brief describes the following health and lifestyle indicators:

| Feature | Description |
|---|---|
| `Age` | Age in years |
| `BMI` | Body Mass Index |
| `Blood_Pressure` | Systolic blood pressure |
| `Cholesterol` | Cholesterol level |
| `Glucose_Level` | Blood glucose level |
| `Heart_Rate` | Resting heart rate |
| `Sleep_Hours` | Average daily sleep duration |
| `Exercise_Hours` | Average daily exercise duration |
| `Water_Intake` | Daily water intake |
| `Stress_Level` | Stress score |
| `Smoking` | Smoking indicator/category |
| `Alcohol` | Alcohol consumption indicator/category |
| `Diet` | Encoded diet category |
| `MentalHealth` | Mental-health score/indicator |
| `PhysicalActivity` | Encoded physical-activity level |
| `MedicalHistory` | Medical-history indicator |
| `Allergies` | Allergy indicator |
| `Diet_Type__Vegan` | One-hot encoded vegan diet indicator |
| `Diet_Type__Vegetarian` | One-hot encoded vegetarian diet indicator |
| `Blood_Group_AB` | One-hot encoded AB blood-group indicator |
| `Blood_Group_B` | One-hot encoded B blood-group indicator |
| `Blood_Group_O` | One-hot encoded O blood-group indicator |
| `Target` | Binary target label |

The notebook's loaded DataFrame contains **9,549 rows and 23 columns** (22 predictors plus `Target`) and reports no missing values. The assignment description says the source dataset contains around 9,800 individuals; this README reports the row count actually observed in the notebook.

**Target-label note:** The brief describes the classes as “healthy” and “unhealthy”, but the notebook does not document which numeric value (`0` or `1`) maps to each label. Confirm this mapping from the dataset documentation before interpreting predictions.

**Dataset setup:** The notebook currently reads `novagen_dataset.csv` from a local Windows path. Place the CSV in the project folder and update the path in the notebook before running it. Do not publish personal or sensitive health data; upload the dataset only if its source and licence explicitly permit redistribution.

## Workflow implemented

1. Load the dataset using Pandas.
2. Inspect sample records, dataset structure, data types, descriptive statistics, columns, and missing-value counts.
3. Separate predictors (`X`) from the target (`y`).
4. Split the data into training and test sets using an 80/20 split and `random_state=42`.
5. Scale features with `StandardScaler` for Logistic Regression and KNN.
6. Train and evaluate multiple classification algorithms:
   - Logistic Regression with L2 regularization.
   - K-Nearest Neighbors with 5 neighbors and Euclidean distance.
   - Random Forest with 200 estimators.
   - Gradient Boosting with 150 estimators, learning rate 0.1, and maximum depth 3.
   - A Voting Classifier combining Logistic Regression, KNN, and Random Forest.
7. Evaluate using accuracy, F1-score, recall, and classification reports.

## Model results recorded in the notebook

The following are the recorded results on the notebook's 20% test split (1,910 records):

| Model | Accuracy | F1-score | Recall |
|---|---:|---:|---:|
| Logistic Regression | 82.25% | 83.31% | 83.76% |
| K-Nearest Neighbors | 87.17% | 87.76% | 86.93% |
| Random Forest | **94.40%** | **94.70%** | **94.55%** |
| Gradient Boosting | 92.46% | 92.86% | 92.77% |

Random Forest has the strongest recorded metrics among the individual models in this notebook run.

### Important evaluation caveat

The Voting Classifier evaluation cell currently prints metrics using `y_pred_gb` (Gradient Boosting predictions) instead of `y_pred_vc` (Voting Classifier predictions). Therefore, the displayed Voting Classifier scores duplicate the Gradient Boosting scores and should **not** be interpreted as Voting Classifier performance. Re-run the evaluation using `y_pred_vc` before reporting its results.

## Tech stack

- Python
- Jupyter Notebook
- Pandas and NumPy
- Scikit-learn
- StandardScaler
- Logistic Regression, KNN, Random Forest, Gradient Boosting, Voting Classifier

## Run locally

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the packages.
4. Add `novagen_dataset.csv` to the project folder if you are permitted to use it.
5. Update the CSV path in `NovaGen.ipynb`.
6. Launch Jupyter Notebook.

```bash
git clone https://github.com/<your-username>/novagen-health-status-classification.git
cd novagen-health-status-classification

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install numpy pandas scikit-learn jupyter
jupyter notebook
```

## Limitations and recommended improvements

- Use a stratified train/test split and cross-validation to obtain more reliable estimates.
- Build preprocessing and model training into Scikit-learn pipelines to ensure transformations are fitted only on training data.
- Ensure the same preprocessing/scaling approach is used consistently when comparing models.
- Fix the Voting Classifier evaluation to use `y_pred_vc`.
- Confirm the meaning and class mapping of `Target` from the dataset source.
- Review feature definitions, units, plausible ranges, and data quality before interpreting the results.
- Evaluate calibration, class-specific errors, and fairness across relevant population groups.
- Use external validation and clinical/research expert review before considering any real-world research application.
- The reported metrics are from one split of the supplied dataset and do not establish clinical validity or generalization to other populations.

## Repository structure

```text
novagen-health-status-classification/
├── README.md
├── NovaGen.ipynb
└── novagen_dataset.csv   # only if redistribution is permitted
```

## Author

**Sparsh Anand**  
B.Tech — Computer Science and Engineering  
[LinkedIn](<your-linkedin-url>) · [GitHub](https://github.com/<your-username>)
