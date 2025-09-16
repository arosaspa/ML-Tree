
import os, joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
import joblib

#plt.style.use('seaborn')
OUTPUTS_DIR = 'outputs'
MODELS_DIR = 'models'
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def load_data(path='data/mushrooms.csv'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run python download_data.py to fetch the dataset.")
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # target is 'class' with values 'e' (edible) and 'p' (poisonous)
    df = df.copy()
    df['class'] = df['class'].map({'e':0,'p':1})  # 1 = poisonous (positive)
    X = df.drop(columns=['class'])
    y = df['class']

    # All features categorical - we'll one-hot encode all of them
    cat_features = list(X.columns)
    preprocessor = ColumnTransformer([('cat', OneHotEncoder(sparse=False, drop='first'), cat_features)])

    X_prep = preprocessor.fit_transform(X)
    feature_names = list(preprocessor.named_transformers_['cat'].get_feature_names_out(cat_features))
    return X_prep, y, preprocessor, feature_names

def plot_max_depth_effect(X_train, y_train, X_val, y_val, depths):
    train_f1, val_f1 = [], []
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        train_f1.append(f1_score(y_train, clf.predict(X_train)))
        val_f1.append(f1_score(y_val, clf.predict(X_val)))
    plt.figure(figsize=(8,6))
    labels = [str(d) for d in depths]
    plt.plot(labels, train_f1, marker='o', label='Train F1')
    plt.plot(labels, val_f1, marker='s', label='Val F1')
    plt.xlabel('max_depth')
    plt.ylabel('F1 score')
    plt.title('max_depth vs F1 (train vs val)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR,'max_depth_vs_f1.png'))
    plt.close()

def train_and_tune(X_train, y_train):
    param_grid = {
        'criterion':['gini','entropy'],
        'max_depth':[3,5,7,9,11,None],
        'min_samples_split':[2,5,10],
        'min_samples_leaf':[1,2,4]
    }
    dt = DecisionTreeClassifier(random_state=42)
    grid = GridSearchCV(dt, param_grid, cv=5, scoring='f1', return_train_score=True, n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid

def main():
    print('Loading data...')
    df = load_data()
    print('Preprocessing...')
    X, y, preprocessor, feature_names = preprocess(df)
    print('Data shape (after OHE):', X.shape)

    # splits
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42)
    print('Train/Val/Test shapes:', X_train.shape, X_val.shape, X_test.shape)

    depths = [1,2,3,4,5,7,9,11,None]
    plot_max_depth_effect(X_train, y_train, X_val, y_val, depths)

    print('Running GridSearchCV optimizing F1...')
    grid = train_and_tune(X_train, y_train)
    print('Best params:', grid.best_params_)
    print('Best CV (F1):', grid.best_score_)

    # save cv results
    cv_df = pd.DataFrame(grid.cv_results_)
    cv_df.to_csv(os.path.join(MODELS_DIR,'cv_results.csv'), index=False)

    # pivot heatmap: min_samples_leaf x max_depth
    try:
        pivot = cv_df.pivot_table(values='mean_test_score', index='param_min_samples_leaf', columns='param_max_depth')
        plt.figure(figsize=(8,6))
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis')
        plt.title('GridSearch mean_test_score (min_samples_leaf x max_depth)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUTS_DIR,'grid_heatmap.png'))
        plt.close()
    except Exception as e:
        print('Could not create pivot heatmap:', e)

    # evaluate best model on test set
    best = grid.best_estimator_
    y_test_pred = best.predict(X_test)
    f1 = f1_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    print(f'\nTest F1: {f1:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}')
    print('\nClassification report:\n', classification_report(y_test, y_test_pred))

    # confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix (Test)')
    plt.savefig(os.path.join(OUTPUTS_DIR,'confusion_matrix.png'))
    plt.close()

    # plot final tree (plotting high-dimensional OHE tree can be large; we limit depth for visualization)
    plt.figure(figsize=(20,10))
    plot_tree(best, feature_names=feature_names, class_names=['edible','poisonous'], filled=True, rounded=True, proportion=True, fontsize=8, max_depth=3)
    plt.title('Decision Tree (top levels)')
    plt.savefig(os.path.join(OUTPUTS_DIR,'decision_tree.png'))
    plt.close()

    # save pipeline components
    joblib.dump({'model':best, 'preprocessor':preprocessor, 'feature_names':feature_names}, os.path.join(MODELS_DIR,'dt_mushroom_f1.joblib'))
    print('Saved model to', os.path.join(MODELS_DIR,'dt_mushroom_f1.joblib'))

if __name__=='__main__':
    main()
