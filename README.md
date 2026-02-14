#  API de Détection de Toxicité (NLP)

Ce projet est une solution de **Machine Learning** capable de détecter automatiquement si un texte est toxique ou sain. Il utilise un modèle de classification entraîné sur des données de réseaux sociaux et expose une interface de test via **FastAPI**.

##  Fonctionnalités
* **Analyse en temps réel** : Envoi d'une phrase via une API et réception immédiate d'un verdict.
* **Score de confiance** : L'IA indique son degré de certitude (en %).
* **Modèle optimisé** : Utilisation de la Régression Logistique avec N-grammes (1, 2) pour mieux comprendre le contexte (ex: "Not bad").
* **Interface interactive** : Documentation Swagger intégrée pour tester sans coder.

##  Technologies utilisées
* **Python 3.10+**
* **FastAPI** (Framework Web haute performance)
* **Scikit-Learn** (Machine Learning & Vectorisation TF-IDF)
* **Joblib** (Sauvegarde du modèle)
* **Uvicorn** (Serveur ASGI)

## 📦 Installation et Utilisation

### 1. Cloner le projet
```bash
git clone [https://github.com/belviranguengand/Detection_Toxicite.git](https://github.com/belviranguengand/Detection_Toxicite.git)
cd Detection_Toxicite