This project analyzes the Sleep Health and Lifestyle dataset from Kaggle and develops multiple machine learning models to classify an individual's sleep disorder status as None, Insomnia, or Sleep Apnea

Dataset:
Source:
https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
The dataset contains 374 entries with demographic, lifestyle, biometric, and sleep-related features.

Project Structure:

Data Preprocessing:
Splits blood pressure into systolic/diastolic values
Consolidates categorical labels ( merging "Salesperson"/"Sales Representative" and normal BMI categories)
One-hot encodes categorical variables
Produces a clean DataFrame via getData()

Feature Selection:
Uses a Random Forest classifier to compute feature importance scores
Selects the top 10 predictive features
Plots ranked feature importance values

Machine Learning Models:
Each model is implemented with and without feature selection:
Logistic Regression
Neural Network
Random Forest
Gradient Boosting

Model Visualization:
To create visualization, run modelCompare.py

Requirements:
Scikit-learn
NumPy
Pandas
Matplotlib
KaggleHub