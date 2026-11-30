# Prédiction des maladies cardiaques (Heart Disease Prediction)

Projet de machine learning qui prédit si un patient a une maladie cardiaque (`HeartDisease = 1`) ou non (`0`) à partir de 11 variables cliniques. Le notebook couvre toute la chaîne : exploration des données, prétraitement, comparaison de plusieurs modèles, optimisation des hyperparamètres, évaluation détaillée et sauvegarde du modèle final.

---

## Sommaire

1. [Jeu de données](#jeu-de-données)
2. [Structure du projet](#structure-du-projet)
3. [Installation](#installation)
4. [Utilisation](#utilisation)
5. [Pipeline de traitement](#pipeline-de-traitement)
6. [Modèles testés](#modèles-testés)
7. [Modèle final](#modèle-final)
8. [Métriques d'évaluation](#métriques-dévaluation)
9. [Résultats](#résultats)
10. [Utiliser le modèle sauvegardé](#utiliser-le-modèle-sauvegardé)
11. [Limites et pistes d'amélioration](#limites-et-pistes-damélioration)

---

## Jeu de données

- **Fichier** : `heart.csv` (Heart Failure Prediction Dataset, Kaggle)
- **Taille** : 918 patients, 11 variables explicatives + 1 variable cible
- **Cible** : `HeartDisease` (1 = malade, 0 = sain). Les classes sont à peu près équilibrées : 55,3 % de malades et 44,7 % de sains.

| Variable | Type | Description |
|---|---|---|
| `Age` | numérique | Âge du patient (années) |
| `Sex` | catégorielle | Sexe (`M` / `F`) |
| `ChestPainType` | catégorielle | Type de douleur thoracique (`ASY`, `NAP`, `ATA`, `TA`) |
| `RestingBP` | numérique | Tension artérielle au repos (mm Hg) |
| `Cholesterol` | numérique | Cholestérol sérique (mg/dl) |
| `FastingBS` | binaire | Glycémie à jeun > 120 mg/dl (1 = oui) |
| `RestingECG` | catégorielle | ECG au repos (`Normal`, `ST`, `LVH`) |
| `MaxHR` | numérique | Fréquence cardiaque maximale atteinte |
| `ExerciseAngina` | catégorielle | Angine induite par l'effort (`Y` / `N`) |
| `Oldpeak` | numérique | Dépression du segment ST |
| `ST_Slope` | catégorielle | Pente du segment ST à l'effort (`Up`, `Flat`, `Down`) |

### Problèmes de qualité détectés

- Le jeu de données ne contient aucune valeur manquante (NaN) explicite.
- **172 lignes ont `Cholesterol = 0`** et **1 ligne a `RestingBP = 0`**. Ces valeurs sont physiologiquement impossibles : ce sont des valeurs manquantes codées par 0.
  - Ces zéros sont remplacés par `NaN`, puis imputés par la médiane dans le pipeline.
  - Une variable indicatrice `Cholesterol_missing` est ajoutée, car le fait que la mesure manque peut lui-même apporter de l'information.

---

## Structure du projet

```
.
├── heart_disease_prediction.ipynb   # Notebook principal
├── heart.csv                        # Jeu de données (à ajouter)
├── heart_model.joblib               # Modèle final sauvegardé (généré par le notebook)
└── README.md
```

---

## Installation

**Python 3.9 ou plus récent** est recommandé.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost joblib
```

> `xgboost` est optionnel. S'il n'est pas installé, le notebook ignore le modèle XGBoost et continue avec les autres.

### Sur Google Colab

1. Ouvrir Colab, puis **Fichier > Importer le notebook** et choisir `heart_disease_prediction.ipynb`.
2. Téléverser `heart.csv` dans l'onglet **Fichiers** (icône dossier à gauche).
3. Lancer **Exécution > Tout exécuter**.

Toutes les bibliothèques nécessaires sont déjà installées sur Colab.

---

## Utilisation

En local :

```bash
jupyter notebook heart_disease_prediction.ipynb
```

Placer `heart.csv` dans le même dossier que le notebook, puis exécuter les cellules dans l'ordre. Le chemin du fichier se règle dans la variable `DATA_PATH`.

---

## Pipeline de traitement

1. **Chargement et exploration** : dimensions, répartition des classes, détection des zéros impossibles, statistiques descriptives.
2. **Nettoyage** : remplacement des zéros par `NaN`, puis création de `Cholesterol_missing`.
3. **Découpage train/test** : 80 % / 20 % (734 / 184 patients), **stratifié** sur la cible, avec `random_state = 42`.
4. **Visualisation** : courbes de densité (KDE) des variables numériques selon la classe.
5. **Prétraitement** (`ColumnTransformer` dans un `Pipeline`, ce qui évite les fuites de données) :
   - variables numériques : imputation par la médiane, puis `StandardScaler`
   - variables catégorielles : `OneHotEncoder` (`drop="if_binary"`, `handle_unknown="ignore"`)
   - variables binaires (`FastingBS`, `Cholesterol_missing`) : laissées telles quelles
6. **Comparaison des modèles** en validation croisée répétée (`RepeatedStratifiedKFold` : 5 folds × 3 répétitions).
7. **Optimisation** de la Random Forest avec `RandomizedSearchCV` (25 combinaisons, CV à 5 folds, critère ROC-AUC).
8. **Évaluation sur le jeu de test** : métriques, matrices de confusion, courbes ROC, précision-rappel et calibration, intervalle de confiance bootstrap.
9. **Interprétation** : importance des variables par permutation.
10. **Sauvegarde** du modèle avec `joblib`.

---

## Modèles testés

| Modèle | Paramètres principaux |
|---|---|
| Logistic Regression | `max_iter=2000` |
| Random Forest | `n_estimators=300` |
| XGBoost | `n_estimators=300`, `learning_rate=0.05`, `max_depth=3` |
| Voting Classifier (soft) | moyenne des probabilités des trois modèles précédents |

Les quatre modèles utilisent exactement le même pipeline de prétraitement.

---

## Modèle final

Le modèle retenu est une **Random Forest optimisée** (`RandomForestClassifier`).

Hyperparamètres explorés :

| Paramètre | Valeurs testées | Meilleure valeur |
|---|---|---|
| `n_estimators` | 200, 300, 500 | **200** |
| `max_depth` | 3, 4, 5, 6, 8, None | **None** |
| `min_samples_leaf` | 1, 2, 4, 8 | **4** |
| `max_features` | sqrt, log2, 0.5 | **sqrt** |

Meilleur ROC-AUC en validation croisée : **0.932**

---

## Métriques d'évaluation

### En validation croisée (comparaison des modèles)

Accuracy, balanced accuracy, ROC-AUC, PR-AUC, rappel, spécificité, précision, F1, F1 macro, MCC. Chaque score est donné sous la forme moyenne ± écart-type.

### Sur le jeu de test (modèle final et tous les modèles)

| Métrique | Ce qu'elle mesure |
|---|---|
| **Accuracy** | Proportion de prédictions correctes |
| **Balanced accuracy** | Moyenne du rappel et de la spécificité, moins sensible au déséquilibre des classes |
| **Précision** | Parmi les patients prédits malades, la part qui l'est vraiment |
| **Rappel / Sensibilité** | Parmi les vrais malades, la part détectée (**métrique clé en médecine**) |
| **Spécificité** | Parmi les patients sains, la part correctement identifiée |
| **VPN** | Parmi les patients prédits sains, la part qui l'est vraiment |
| **F1-score** | Moyenne harmonique de la précision et du rappel (classe malade, macro, pondéré) |
| **MCC** | Corrélation de Matthews : de -1 à 1, robuste à la répartition des classes |
| **Kappa de Cohen** | Accord entre prédictions et réalité, corrigé du hasard |
| **ROC-AUC** | Capacité à séparer les deux classes, tous seuils confondus |
| **PR-AUC (AP)** | Aire sous la courbe précision-rappel |
| **Log loss / Brier score** | Qualité des probabilités prédites (plus c'est bas, mieux c'est) |

### Visualisations

- Matrice de confusion en effectifs et normalisée (en %)
- Matrices de confusion de chaque modèle côte à côte
- Courbe ROC et courbe de calibration
- Courbe précision-rappel et évolution de la précision, du rappel et du F1 selon le seuil
- Importance des variables par permutation (baisse du ROC-AUC)

---

## Résultats

### Validation croisée (jeu d'entraînement, 5 folds × 3)

| Modèle | Accuracy | ROC-AUC | Rappel | Précision | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.858 ± 0.029 | 0.926 ± 0.028 | 0.886 ± 0.022 | 0.863 ± 0.040 | 0.874 ± 0.023 |
| Random Forest | 0.860 ± 0.029 | 0.927 ± 0.026 | 0.904 ± 0.029 | 0.855 ± 0.043 | 0.878 ± 0.023 |
| XGBoost | 0.861 ± 0.024 | 0.926 ± 0.023 | 0.886 ± 0.026 | 0.868 ± 0.035 | 0.876 ± 0.020 |
| **Voting (soft)** | **0.871 ± 0.025** | **0.932 ± 0.025** | 0.901 ± 0.024 | **0.873 ± 0.038** | **0.886 ± 0.020** |

### Modèle final sur le jeu de test (184 patients, seuil 0.5)

| Métrique | Valeur |
|---|---|
| Accuracy | **0.875** |
| ROC-AUC | **0.933** (IC 95 % bootstrap : [0.891 ; 0.967]) |
| Précision (malade) | 0.86 |
| Rappel (malade) | 0.92 |
| F1-score (malade) | 0.89 |
| Précision / Rappel / F1 (sain) | 0.89 / 0.82 / 0.85 |

**Matrice de confusion :**

|  | Prédit sain | Prédit malade |
|---|---|---|
| **Réellement sain** | 67 (VN) | 15 (FP) |
| **Réellement malade** | 8 (FN) | 94 (VP) |

**Interprétation** : le modèle détecte 92 % des malades. Il en manque 8 (faux négatifs), ce qui est l'erreur la plus grave dans un contexte médical. Il classe aussi 15 patients sains comme malades (faux positifs), une erreur moins grave qui entraînerait des examens complémentaires.

> Les métriques supplémentaires (spécificité, MCC, PR-AUC, kappa, Brier, etc.) et le tableau comparatif sur le test s'affichent quand on exécute le notebook.

---

## Utiliser le modèle sauvegardé

```python
import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("heart_model.joblib")
model, features = bundle["model"], bundle["features"]

patient = pd.DataFrame([{
    "Age": 58, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
    "Cholesterol": 0, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 120,
    "ExerciseAngina": "Y", "Oldpeak": 1.5, "ST_Slope": "Flat",
}])

# Appliquer le même nettoyage que dans le notebook
patient["Cholesterol_missing"] = (patient["Cholesterol"] == 0).astype(int)
patient[["Cholesterol", "RestingBP"]] = patient[["Cholesterol", "RestingBP"]].replace(0, np.nan)

proba = model.predict_proba(patient[features])[:, 1][0]
print(f"Probabilité de maladie cardiaque : {proba:.1%}")
```

> L'étape de nettoyage (zéros remplacés par `NaN` et `Cholesterol_missing`) n'est pas incluse dans le pipeline sauvegardé : il faut la refaire avant chaque prédiction.

---

## Limites et pistes d'amélioration

- **Choix du modèle** : le Voting (soft) obtient les meilleurs scores en validation croisée, mais c'est la Random Forest qui a été optimisée et retenue. On pourrait aussi optimiser le Voting ou XGBoost.
- **Seuil de décision** : le seuil 0.5 n'est pas forcément le bon en médecine. Le baisser augmenterait le rappel (moins de malades manqués). Le seuil devrait être choisi en validation croisée, pas sur le test.
- **Taille du jeu de données** : 918 patients, c'est peu. Le jeu de test (184 patients) donne des métriques assez variables, comme le montre l'intervalle de confiance du ROC-AUC.
- **Valeurs manquantes** : environ 19 % des valeurs de cholestérol manquent. Une imputation plus fine (KNN, imputation itérative) pourrait être testée.
- **Pipeline** : intégrer le nettoyage des zéros directement dans le pipeline (avec un `FunctionTransformer`) simplifierait l'utilisation en production.
- **Usage** : ce modèle est un projet pédagogique. Il ne remplace pas un diagnostic médical.

---

## Technologies

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · joblib
