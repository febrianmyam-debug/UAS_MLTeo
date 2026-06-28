import joblib
import jieba
import numpy as np
from src.config import *

# LOAD FILE
tfidf = joblib.load(TFIDF_FILE)
selector = joblib.load(SELECTOR_FILE)
encoder = joblib.load(LABEL_ENCODER_FILE)

models = {
    "Standard SVM": joblib.load(SVM_MODEL_FILE),
    "FA-SVM": joblib.load(FA_MODEL_FILE),
    "IFA-SVM": joblib.load(IFA_MODEL_FILE)
}

# PREPROCESS
def preprocess(text):
    tokens = jieba.lcut(text)
    return " ".join(tokens)

# PREDICT
def predict_news(text, model_name):
    text = preprocess(text)
    X = tfidf.transform([text])
    X = X[:, selector]
    
    model = models[model_name]
    pred = model.predict(X)[0]
    label = encoder.inverse_transform([pred])[0]
    
    if hasattr(model, "predict_proba"):
        score = np.max(model.predict_proba(X))
    else:
        score = 1.0
        
    return label, score