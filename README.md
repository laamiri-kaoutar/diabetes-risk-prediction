# Diabetes Risk Prediction Project

## Project Context
You are a junior AI developer in a biomedical lab aiming to build an intelligent system to predict whether a patient is at high risk of developing diabetes. The prediction is based on clinical features such as:

- Glucose (blood sugar level)
- Blood Pressure
- Skin Thickness
- Insulin
- BMI (Body Mass Index)
- Diabetes Pedigree Function (genetic predisposition)
- Age

The project goal is to develop, train, and deploy an AI model that can:

1. Classify patients into high-risk or low-risk categories.
2. Cluster the raw data to identify similar patient profiles.

---

## Project Workflow

### User Story 1: Data Loading & Exploratory Data Analysis (EDA)
- Import the dataset with pandas.
- Understand dataset structure (types, shape, preview).
- Identify missing values and duplicates.
- Analyze distributions of numeric variables.
- Explore relationships between variables with correlation matrices and visualizations.

### User Story 2: Data Preprocessing
- Handle missing values if present.
- Detect outliers using statistical techniques (boxplots, z-score, IQR).
- Clean or remove rows with outlier values in relevant columns.
- Analyze variable relationships.
- Select variables with highest variability.
- Visualize variable relationships using tools like pairplot.
- Normalize or standardize numeric variables as appropriate.

### User Story 3: Clustering with K-Means
- Determine the optimal number of clusters using the elbow and silhouette methods.
- Visualize inertia and silhouette curves to support cluster selection.
- Train a K-Means model with the chosen number of clusters.
- Add a `Cluster` column to the dataset for assigned cluster groups.
- Visualize cluster distributions and interpret results.

### User Story 4: Cluster Analysis
- Compute average values for each feature within clusters.
- Count observations per cluster.
- Identify high-risk clusters based on critical thresholds:
  - Glucose > 126
  - BMI > 30
  - Diabetes Pedigree Function > 0.5
- Add a `risk_category` column:
  - 1 → High risk
  - 0 → Low risk

### User Story 5: Supervised Classification & Model Evaluation
- Define target variable `y` from `Cluster`.
- Define features `X` from selected variables.
- Split data into training and testing sets with `train_test_split`.
- Handle class imbalance using oversampling or undersampling (`RandomOverSampler`, `RandomUnderSampler`, etc.).
- Test the following algorithms:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - SVM
  - Gradient Boosting
  - XGBoost
- Evaluate models using:
  - Confusion matrix
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Assess model robustness with cross-validation.
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Compare model performance and select the best model.
- Save the final trained model as `model.pkl`.

### User Story 6: Documentation & Reproducibility
- Comment code and use Markdown for explanations in notebooks.
- Provide a `README.md` with:
  - Project description
  - File structure
  - Instructions to run
- Plan tasks in Jira using Epics and tickets.
