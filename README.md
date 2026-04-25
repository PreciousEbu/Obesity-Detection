# 🥗 Obesity Level Classification (Multi-Class Machine Learning)

![Project Banner](assets/obesity-banner.png)

> **End-to-end multi-class classification project** predicting obesity levels using demographic and lifestyle indicators.  
> Built with **Scikit-learn pipelines**, feature engineering (BMI), cross-validation model selection, and explainability using **SHAP**.

---

## 📌 Project Overview

Obesity is a growing global public health challenge and a major risk factor for chronic diseases such as diabetes, cardiovascular conditions, and hypertension. Its prevalence continues to rise due to modern dietary patterns, reduced physical activity, and increasingly sedentary lifestyles.

Unlike single-variable measures such as weight or BMI alone, obesity is a multifactorial condition influenced by a combination of behavioral, environmental, and demographic factors. These include eating habits, alcohol consumption, physical activity levels, water intake, transportation mode, and family history.

While BMI is commonly used in clinical settings, it does not fully capture the complexity of obesity risk. As a result, there is growing interest in using data-driven approaches to model obesity as a multi-dimensional classification problem.

---

## 🎯 Problem Statement

Traditional obesity classification often relies on weight alone, but obesity is influenced by multiple behavioral and physiological factors. This project frames obesity prediction as a **multi-class classification problem**, where the goal is to correctly assign individuals to categories such as:

- Insufficient Weight  
- Normal Weight  
- Overweight (Level I & II)  
- Obesity Type I, II, III  

---
## Objectives
The objective of this project is to develop a machine learning model that can classify an individual’s obesity level based on demographic, dietary, and lifestyle-related features..

The key goals are:

* Build an accurate multi-class classification model for obesity prediction
* Capture complex interactions between lifestyle and behavioral factors
* Handle mixed data types (categorical and numerical features) effectively
* Ensure balanced performance across all obesity classes, not just overall accuracy
* Identify the most influential features driving obesity risk

---

## 🗂️ Dataset Features

| Feature | Description |
|--------|-------------|
| Gender | Male/Female |
| Age | Age in years |
| Height | Height (meters) |
| Weight | Weight (kg) |
| family_history | Family history of obesity |
| FAVC | High-calorie food consumption |
| FCVC | Vegetable intake frequency |
| NCP | Number of main meals |
| CAEC | Food consumption between meals |
| SMOKE | Smoking habit |
| CH2O | Daily water intake |
| SCC | Calorie monitoring |
| FAF | Physical activity frequency |
| TUE | Technology usage time |
| CALC | Alcohol consumption |
| MTRANS | Transportation mode |
| **Obesity** | Target class label |

---

## ⚙️ Methodology
This project follows an end-to-end supervised learning pipeline:

### Data Processing
* Handling missing values (if any)
* Encoding categorical variables
* Feature scaling for numerical stability
* 
---

### Feature Engineering (BMI)
BMI creation to capture weight-height relationship
The formula used was:

\[
BMI = \frac{Weight}{Height^2}
\]

This feature improves predictive performance and provides a clinically meaningful representation of obesity risk.

---

###  Preprocessing Pipeline
A leakage-safe preprocessing pipeline was built using `ColumnTransformer`:

- **Numerical Features:** StandardScaler  
- **Categorical Features:** OneHotEncoder (`handle_unknown="ignore"`)

This ensures transformations are consistently applied during training and inference.

---

### Modeling
The models built were:
* Logistic Regression (baseline)
* SVM (non-linear boundary)
* Random Forest (ensemble learning)
* XGBoost (gradient boosting)

---

### Model Training Strategy
Because the dataset is relatively small (**2,111 rows**), model performance was evaluated using:

- **Stratified 5-Fold Cross Validation**

This prevents misleading results from a single train-test split.

---

## 📊 Model Performance (Cross-Validation Results)

### Evaluation Strategy
- Stratified train-test split
- Cross-validation for robustness
- Metrics: Accuracy, F1 Macro, F1 Weighted
- 
### 🔥 Model Comparison Table

| Model | Accuracy | F1 Macro | F1 Weighted |
|------|----------|----------|-------------|
| **Random Forest** | **0.9852** | **0.9847** | **0.9852** |
| XGBoost | 0.9781 | 0.9778 | 0.9781 |
| SVM (RBF Kernel) | 0.9479 | 0.9458 | 0.9477 |
| Logistic Regression | 0.9100 | 0.9070 | 0.9091 |

📌 **Best Performing Model:** **Random Forest**  
- Highest Accuracy, F1 Macro, and F1 Weighted score  
- Strong performance across all obesity categories

---

## 🏆 Selected Final Model
### ✅ Random Forest Classifier

Random Forest was selected due to its:
- superior multi-class performance
- robustness to feature interactions
- strong generalization on tabular datasets

---

## 📈 Visual Results (Project Thumbnails)

> These images are generated from the notebook output and saved in the `assets/` folder.

### 🔹 Class Distribution
![Class Distribution](assets/class-distribution.png)

### 🔹 Confusion Matrix
![Confusion Matrix](assets/confusion-matrix.png)

### 🔹 Feature Importance (Random Forest)
![Feature Importance](assets/feature-importance.png)

### 🔹 SHAP Summary Plot
![SHAP Summary](assets/shap-summary.png)

---

## 🔍 Model Explainability (SHAP)

To improve trust and interpretability, SHAP was used to explain:
- the most influential features globally
- how BMI, lifestyle factors, and habits influence obesity predictions

SHAP is particularly useful in health-related applications where explainability is essential.
---

## 🧪 Evaluation Metrics Explained

Since this is a multi-class classification problem, accuracy alone is not sufficient.

### Metrics Used:
- **Accuracy** → overall correctness  
- **F1 Macro** → treats all classes equally (best for balanced evaluation)  
- **F1 Weighted** → accounts for class frequency imbalance  

📌 **Primary metric used for model selection:** **F1 Macro**

---

## 🛠️ Tech Stack

- Python  
- Pandas / NumPy  
- Scikit-learn  
- XGBoost  
- SHAP  
- Matplotlib / Seaborn  
- Joblib  
- FastAPI (deployment-ready setup)

---

## 📂 Project Structure

```bash
obesity-classification/
│
├── notebooks/
│   └── obesity_modeling.ipynb
│
├── assets/
│   ├── obesity-banner.png
│   ├── class-distribution.png
│   ├── confusion-matrix.png
│   ├── feature-importance.png
│   └── shap-summary.png
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── app.py
├── obesity_model.pkl
├── requirements.txt
└── README.md
````

---

## 🚀 How to Run the Project

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/obesity-classification.git
cd obesity-classification
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run Notebook

```bash
jupyter notebook
```

Open:

```
notebooks/obesity_modeling.ipynb
```

---

## 💾 Model Export

The final pipeline is saved for deployment:

```python
import joblib
joblib.dump(final_pipeline, "obesity_model.pkl")
```

---

## 🌐 Deployment (FastAPI)

### Run API

```bash
uvicorn app:app --reload
```

### Test Endpoint

Navigate to:

```
http://127.0.0.1:8000/docs
```

---

## 🧪 A/B Testing Strategy (Production Validation)

To validate the model in a real-world healthcare or wellness application:

### Experiment Design

* Split users into **Control** (baseline rules/manual classification)
* **Treatment** (ML model predictions)

### Key Metrics

* Correct classification rate
* Misclassification rate between adjacent obesity levels
* Intervention success rate (if integrated into a wellness program)

---

## 🔮 Future Improvements

* Hyperparameter tuning using **Optuna**
* Model calibration for better probability estimates
* Drift detection and monitoring
* Deploy on cloud (Render/AWS)
* Build Streamlit dashboard for interactive predictions

---

## ⭐ Key Takeaways

This project demonstrates the complete lifecycle of a machine learning solution:

* data preprocessing with pipelines
* feature engineering (BMI)
* cross-validated model selection
* multi-class evaluation
* explainability using SHAP
* deployment-ready model export

---

## 📬 Contact

For collaboration, questions, or opportunities:

**Precious Ebu**
📧 Email: mailto: preciousaebu@gmail.com
🔗 LinkedIn: https://linkedin.com/in/precious-ebu
🌐 Portfolio: 

---

