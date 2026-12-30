### @author - Saket Mishra

# Heart Disease Prediction — Healthcare Data Science Project

## 🧠 Project Summary

This repository contains an end‑to‑end predictive analytics project using the **UCI Heart Disease Dataset**. The goal is to build an interpretable machine learning model to predict whether a patient has heart disease based on clinical indicators.

**Dataset:** Open UCI Heart Disease dataset — patient clinical attributes and diagnosis label.

## 🧩 Key Business Questions

1. **What factors most strongly influence heart disease diagnosis?**  
   Identify features (age, cholesterol, blood pressure) that correlate with disease outcomes.

2. **Can we predict heart disease accurately using machine learning?**  
   Assess classification performance with metrics like accuracy, ROC‑AUC.

3. **Should additional screening protocols be prioritized for specific high‑risk groups?**  
   Segment high‑risk patients for targeted preventive care.

4. **How could predictive risk scores assist clinical decision support?**  
   Use model outputs to guide early risk stratification.

## 🗃️ Repository Breakdown

- `source/`: Python scripts that load, prepare, model, evaluate and plot the data
- `environment.yaml`: Conda environment

The dataset isn't included. The scripts expect it at `data/heart.csv`, with the diagnosis in a column called `target`.

## 🧰 Tech Stack

- Python (pandas, scikit‑learn, matplotlib, seaborn)
- Machine learning: Random Forest, tested on a held‑out 20% of patients
- Visualization: a correlation heatmap

## 🚀 Quick Start

```bash
git clone https://github.com/Mishra95Saket/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
conda env create -f environment.yaml
conda activate healthcare_ds
python source/preprocess.py
python source/model_train.py
python source/evaluate.py
python source/visualize.py
```
