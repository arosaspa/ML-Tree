
import joblib, os, pandas as pd

MODEL_PATH = 'models/dt_mushroom_f1.joblib'

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError('Model not found. Run train.py first.')
    data = joblib.load(MODEL_PATH)
    return data['model'], data['preprocessor'], data['feature_names']

def predict(sample_dict):
    model, preprocessor, feature_names = load_model()
    df = pd.DataFrame([sample_dict])
    X_prep = preprocessor.transform(df)
    pred = model.predict(X_prep)[0]
    prob = model.predict_proba(X_prep)[0,1] if hasattr(model, 'predict_proba') else None
    return {'prediction': int(pred), 'probability': float(prob) if prob is not None else None}

if __name__=='__main__':
    sample = {col:'x' for col in ['cap-shape','cap-surface','cap-color','bruises','odor','gill-attachment','gill-spacing','gill-size','gill-color','stalk-shape','stalk-root','stalk-surface-above-ring','stalk-surface-below-ring','stalk-color-above-ring','stalk-color-below-ring','veil-type','veil-color','ring-number','ring-type','spore-print-color','population','habitat']}
    # Replace sample entries with real category values if you want a real-case
    print('Example sample (placeholder):', sample)
    # To predict, modify sample values to valid categories from dataset and run predict(sample)
