
import streamlit as st, os, joblib, pandas as pd

st.set_page_config(page_title='Mushroom Decision Tree (F1)', layout='centered')
st.title('Mushroom Classification - Decision Tree (F1-focused)')

MODEL_PATH = 'models/dt_mushroom_f1.joblib'
OUTPUTS_DIR = 'outputs'

def load_model():
    if os.path.exists(MODEL_PATH):
        data = joblib.load(MODEL_PATH)
        return data['model'], data['preprocessor'], data['feature_names']
    return None, None, None

model, preprocessor, feature_names = load_model()

st.sidebar.header('Quick actions')
if st.sidebar.button('Download dataset (UCI)'):
    import subprocess, sys
    subprocess.check_call([sys.executable, 'download_data.py'])
    st.success('Downloaded to data/mushrooms.csv - now run train.py')

st.sidebar.markdown('---')
st.sidebar.header('Enter sample (use valid category codes from dataset)')
# For brevity, show only a few key features for manual input
cap_shape = st.sidebar.selectbox('cap-shape', ['b','c','x','f','k','s'])
cap_surface = st.sidebar.selectbox('cap-surface', ['f','g','y','s'])
cap_color = st.sidebar.selectbox('cap-color', ['n','b','c','g','r','p','u','e','w','y'])
bruises = st.sidebar.selectbox('bruises', ['t','f'])
odor = st.sidebar.selectbox('odor', ['a','l','c','y','f','m','n','p','s'])

sample = {
    'cap-shape': cap_shape, 'cap-surface': cap_surface, 'cap-color': cap_color,
    'bruises': bruises, 'odor': odor,
    # remaining features left as default 'x' (placeholder)
    'gill-attachment':'a','gill-spacing':'c','gill-size':'b','gill-color':'k',
    'stalk-shape':'e','stalk-root':'b','stalk-surface-above-ring':'s','stalk-surface-below-ring':'s',
    'stalk-color-above-ring':'w','stalk-color-below-ring':'w','veil-type':'p','veil-color':'w',
    'ring-number':'o','ring-type':'p','spore-print-color':'k','population':'s','habitat':'u'
}

st.subheader('Sample used for prediction (partial)')
st.json(sample)

if st.button('Predict'):
    if model is None:
        st.error('Model not found. Run python train.py first.')
    else:
        df = pd.DataFrame([sample])
        X_prep = preprocessor.transform(df)
        pred = model.predict(X_prep)[0]
        prob = model.predict_proba(X_prep)[0,1] if hasattr(model,'predict_proba') else None
        st.write('Prediction:', '**Poisonous**' if pred==1 else '**Edible**')
        if prob is not None:
            st.write('Probability (poisonous):', f'{prob:.3f}')

st.markdown('---')
st.header('Saved outputs (from train.py)')
if os.path.exists(os.path.join(OUTPUTS_DIR,'max_depth_vs_f1.png')):
    st.image(os.path.join(OUTPUTS_DIR,'max_depth_vs_f1.png'), caption='max_depth vs F1 (Train & Val)')
if os.path.exists(os.path.join(OUTPUTS_DIR,'grid_heatmap.png')):
    st.image(os.path.join(OUTPUTS_DIR,'grid_heatmap.png'), caption='GridSearch heatmap')
if os.path.exists(os.path.join(OUTPUTS_DIR,'decision_tree.png')):
    st.image(os.path.join(OUTPUTS_DIR,'decision_tree.png'), caption='Final Decision Tree (top levels)')
