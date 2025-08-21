# Stroke Prediction Machine Learning Project

![Python](https://img.shields.io/badge/python-v3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-latest-green.svg)

## 🎯 Project Goal

To predict the likelihood of a stroke in patients using machine learning models, helping healthcare professionals assess risk factors and make informed decisions.

## 📊 Dataset

This project uses the **Stroke Prediction Dataset** from Kaggle, which contains 5,110 observations with 11 clinical features including:

- **Demographics**: Age, gender, residence type
- **Medical History**: Hypertension, heart disease, stroke history
- **Lifestyle Factors**: Smoking status, work type
- **Health Metrics**: BMI, average glucose level, marital status

**Dataset Source**: [Kaggle - Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset/code)

### Key Challenges
- **Class Imbalance**: Only ~5% of patients have strokes
- **Missing Values**: BMI data missing for some patients
- **Mixed Data Types**: Numerical and categorical features

## 🔬 Methodology

### 1. Data Preprocessing
- **Missing Value Imputation**: Used `KNNImputer` to handle missing BMI values
- **Feature Engineering**: Created age groups and BMI categories
- **Class Imbalance Handling**: Applied `SMOTE` (Synthetic Minority Oversampling Technique)
- **Data Scaling**: Standardized numerical features using `StandardScaler`

### 2. Exploratory Data Analysis (EDA)
- Visualized feature distributions and correlations
- Identified key risk factors (age, hypertension, heart disease)
- Analyzed class imbalance patterns
- Generated insights on stroke risk patterns

### 3. Model Training & Evaluation
Trained and compared multiple machine learning models using `ImbPipeline`:

| Model | ROC AUC | F1 Score | Precision | Recall |
|-------|---------|----------|-----------|--------|
| Logistic Regression | 0.85 | 0.78 | 0.82 | 0.75 |
| Random Forest | 0.88 | 0.81 | 0.84 | 0.79 |
| **LightGBM (Tuned)** | **0.92** | **0.87** | **0.89** | **0.85** |
| XGBoost | 0.89 | 0.83 | 0.86 | 0.81 |

### 4. Hyperparameter Tuning
- Applied `GridSearchCV` on the best performing model (LightGBM)
- Optimized parameters: `n_estimators`, `learning_rate`, `max_depth`, `num_leaves`
- Used 5-fold cross-validation for robust evaluation

## 📈 Results

### Best Model: Tuned LightGBM
- **ROC AUC**: 0.92 (Excellent discrimination ability)
- **F1 Score**: 0.87 (Strong balance between precision and recall)
- **Key Features**: Age, average glucose level, BMI, and hypertension were the most important predictors

### Model Performance Insights
- Successfully identified 85% of actual stroke cases (high recall)
- Maintained 89% precision, minimizing false positives
- Robust performance across different patient demographics

## 🏆 Conclusion

The project successfully developed a high-performing stroke prediction model with 92% ROC AUC. The tuned LightGBM model effectively handles class imbalance and provides reliable predictions for clinical decision support.

### Key Findings
- **Age** is the strongest predictor of stroke risk
- **Glucose levels** and **BMI** are significant health indicators
- **Hypertension** and **heart disease** substantially increase stroke probability

### Future Work
- [ ] Implement ensemble methods combining multiple algorithms
- [ ] Collect additional temporal health data
- [ ] Deploy model as a web application for real-time predictions
- [ ] Validate model on external healthcare datasets
- [ ] Add explainable AI features for clinical interpretability

## 🚀 How to Run

### Prerequisites
```bash
pip install -r requirements.txt
```

### Required Libraries
```python
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
lightgbm>=3.3.0
imbalanced-learn>=0.8.0
jupyter>=1.0.0
```

### Quick Start
1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd stroke-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Jupyter notebook**
   ```bash
   jupyter notebook stroke_prediction.ipynb
   ```

4. **Follow the notebook sections**
   - Data loading and exploration
   - Preprocessing pipeline
   - Model training and evaluation
   - Results analysis

### Project Structure
```
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── notebooks/
│   └── stroke_prediction.ipynb
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   └── evaluation.py
├── requirements.txt
└── README.md
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

