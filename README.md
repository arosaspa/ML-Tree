
Mushroom Classification - Complete Teaching Project
=================================================

This project uses the UCI Mushroom dataset (8124 instances, all categorical features).
The ZIP contains code, notebook, Streamlit app, and a small helper script that downloads the 
raw dataset from the UCI repository so you do NOT need Kaggle or login.

Project structure:
- download_data.py   : downloads raw UCI mushroom data and writes data/mushrooms.csv
- train.py           : full pipeline (preprocessing, train/val/test, DecisionTree, tuning by F1, plots)
- predict.py         : load saved pipeline and predict a sample
- app.py             : Streamlit app for interactive predictions and visualizations
- notebooks/         : Jupyter notebook (step-by-step teaching notebook)
- data/               : will contain mushrooms.csv after running download_data.py
- models/             : saved pipeline after running train.py
- outputs/            : plots produced by train.py (max_depth vs F1, heatmap, tree, confusion matrix)
- requirements.txt    : dependencies

How to use:
1) Create env and install deps:
   conda create -n mushroom python=3.10 -y
   conda activate mushroom
   pip install -r requirements.txt

2) Download dataset (script included):
   python download_data.py
   This will write data/mushrooms.csv

3) Train:
   python train.py

4) Run Streamlit demo:
   streamlit run app.py

Notes:
- The project uses One-Hot Encoding for nominal categorical variables (no ordinal assumptions).
- GridSearchCV optimizes F1 score (good for imbalanced-cost settings).
- The dataset is sourced from UCI ML Repository: https://archive.ics.uci.edu/ml/datasets/Mushroom
