import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

def train():
    print("1. Chargement des données réelles...")
    # Assure-toi que le chemin est correct selon ton dossier de travail
    df = pd.read_csv('data/toxicity_data.csv')

    # Le dataset utilise 3 classes (0,1,2). 
    # On simplifie : 0 et 1 => Toxique (1), 2 => Sain (0)
    df['label'] = df['class'].map({0: 1, 1: 1, 2: 0})

    print("2. Nettoyage et Division (80% entraînement / 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['tweet'], df['label'], test_size=0.2, random_state=42
    )

    print("3. Vectorisation optimisée (Unigrammes + Bigrammes)...")
    # MISE À JOUR : ngram_range=(1, 2) pour capter le contexte des mots
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("4. Entraînement avec rééquilibrage des classes...")
    # MISE À JOUR : class_weight='balanced' pour corriger la paranoïa du modèle
    model = RandomForestClassifier(
        n_estimators=100, 
        n_jobs=-1, 
        class_weight='balanced', 
        random_state=42
    )
    model.fit(X_train_tfidf, y_train)

    # --- ÉVALUATION ---
    y_pred = model.predict(X_test_tfidf)
    print("\n" + "="*30)
    print("NOUVELLE MATRICE DE CONFUSION :")
    print(confusion_matrix(y_test, y_pred))
    print("="*30)
    print("\nRAPPORT DETAILLÉ :")
    print(classification_report(y_test, y_pred))

    # --- SAUVEGARDE ---
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # On écrase l'ancien modèle avec la version améliorée
    joblib.dump((vectorizer, model), 'models/model_v1.pkl')
    print("\nSuccès ! Modèle amélioré sauvegardé dans 'models/model_v1.pkl'")

if __name__ == "__main__":
    train()