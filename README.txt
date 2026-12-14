Student Performance Prediction System
=====================================

Steps to run (Python 3.9 or newer):

1. Install the libraries:
   pip install -r requirements.txt

2. Put student_performance.csv in this folder, then train the models
   (takes about 1 minute):
   python train_models.py student_performance.csv

3. Start the web application:
   streamlit run app.py

Files:
 train_models.py  - preprocessing, Linear Regression, Logistic Regression, KNN,
                    Decision Tree, K-Means, evaluation and graphs
 app.py           - Streamlit web app (Predict, Dashboard, About pages)
 models/          - saved trained models
 plots/           - graphs used in the dashboard, report and presentation
 results.json     - all accuracy, MAE, RMSE, R2 and cluster numbers
