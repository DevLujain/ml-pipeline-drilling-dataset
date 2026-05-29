# Machine Learning Pipeline — Oil & Gas Drilling Dataset

A group machine learning project building a complete classification pipeline on a real-world oil and gas drilling dataset. The project covers systematic data preprocessing, handling class imbalance, training and fine-tuning seven different classifiers, and comparing model performance through a structured evaluation framework.

**Group 23** — University of Malaya Machine Learning Coursework  
[Video Presentation](https://youtu.be/iaAvUBqV5Ek?si=7RgpGynVLBTCcZ-R)

---

## Dataset

| Property | Value |
|---|---|
| Domain | Oil & gas drilling (geological survey) |
| Attributes | 54 features (region, depth, coordinates, elevation, permit data, etc.) |
| Task | Multi-class classification (discrete target variable) |
| Challenge | High proportion of missing values; significant class imbalance |

---

## Pipeline Structure

### 1. Data Exploration
- Dataset dimensions, column types, and value distributions
- Missing value audit per column
- Class distribution analysis

### 2. Data Cleaning
- **Drop high-missing columns** — any column with >50% missing values removed
- **Z-score outlier detection** — checked for outliers in remaining numerical columns
- **Missing value imputation:**
  - Categorical columns → filled with **mode**
  - Numerical columns → filled with **mean**

### 3. Preprocessing
- **Z-score normalisation** — numerical features scaled to mean=0, std=1
- **Min-Max scaling** — alternative normalisation applied and compared
- **Label encoding** — categorical variables converted to numerical for model compatibility

### 4. Train / Test Split
- Stratified split to preserve class proportions

### 5. Models Trained

| Model | Key Issue Encountered | Fix Applied |
|---|---|---|
| Decision Tree | Overfitting (F1=0.99, AUC=0.99) | Depth constraint, ccp_alpha tuning |
| Random Forest | Overfitting (Precision=1.00, AUC=1.00) | Reduced n_estimators, max_depth, ccp_alpha |
| Naive Bayes | Underfitting | Fine-tuned priors |
| Gradient Boosting | — | Hyperparameter tuning |
| Ridge Classifier | — | Cross-validation |
| K-Nearest Neighbours | — | K tuning |
| AdaBoost | — | n_estimators, learning rate |

### 6. Class Imbalance Handling
- Class 0 identified as minority class in training set
- **Oversampling (SMOTE-style)** applied to balance the training distribution before re-training Decision Tree and Random Forest

### 7. Model Evaluation & Comparison
Each model evaluated on:
- Precision, Recall, F1-Score (per class)
- AUC-ROC
- Confusion matrix

Final comparison table across all 7 models presented with recommendations.

---

## Key Findings

- Initial models heavily overfit due to the high-dimensional feature space relative to sample size
- Class imbalance was the primary driver of misleading accuracy metrics — precision on minority class was near-zero before resampling
- Gradient Boosting offered the best generalisation after tuning, while Naive Bayes struggled with feature independence assumptions in this dataset

---

## How to Run

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
jupyter notebook Machine_Learning_Assignment.ipynb
```

> **Note:** The dataset (`MLAssignmentDataset.csv`) was loaded from Google Drive during coursework. To run locally, update the file path in the data loading cell.

---

## Tools & Libraries

Python · Pandas · NumPy · Scikit-learn · StandardScaler · MinMaxScaler · LabelEncoder · RandomForestClassifier · GradientBoostingClassifier · KNeighborsClassifier · AdaBoostClassifier · Matplotlib

---

## Authors

Group 23 — University of Malaya Machine Learning Coursework  
Members: Ragavendran · Shum Joan · Mahi Atef · **Lujain Alhumaidah** · Adith · Thrisha
