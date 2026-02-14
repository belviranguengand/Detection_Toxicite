from fastapi import FastAPI
import joblib
import uvicorn

# 1. On crée l'application
app = FastAPI()

# 2. On charge le "cerveau" (le vectorizer et le modèle)
vectorizer, model = joblib.load('models/model_v1.pkl')

@app.get("/")
def home():
    return {"message": "API de Détection de Toxicité Active !"}

@app.get("/predict")
def predict(text: str):
    # Transformation du texte comme pendant l'entraînement
    text_vectorized = vectorizer.transform([text])
    
    # Prédiction
    prediction = model.predict(text_vectorized)[0]
    probability = model.predict_proba(text_vectorized).max()
    
    label = "TOXIQUE" if prediction == 1 else "SAIN"
    
    return {
        "phrase": text,
        "verdict": label,
        "confiance": f"{probability:.2%}"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)