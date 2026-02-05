# ⚡ Quick Reference - ML Pipeline Spotify

## 📋 Checklist d'Exécution

- [ ] **01_Planification_et_Objectifs.ipynb** (READ FIRST)
  - [ ] Comprendre les seuils: Tempo > 100 BPM, Danceability > 0.65
  - [ ] Valider les hypothèses à tester
  
- [ ] **02_Preparation_des_Donnees.ipynb**
  - [ ] Charger data.csv et data_cleaned.csv
  - [ ] Vérifier: valeurs manquantes, doublons, types
  - [ ] Générer: `df_prepared.csv`
  
- [ ] **03_Analyse_Exploratoire.ipynb**
  - [ ] Créer variable cible (recommandable vs non)
  - [ ] Analyser corrélations
  - [ ] Générer: `df_with_target.csv`
  
- [ ] **04_Feature_Engineering.ipynb**
  - [ ] Créer 7 features dérivées
  - [ ] Sélectionner features pertinentes
  - [ ] Générer: `df_engineered.csv`
  
- [ ] **05_Preparation_Modele.ipynb**
  - [ ] Split stratifié 70-15-15
  - [ ] Normaliser avec StandardScaler
  - [ ] Générer: datasets scaled + `scaler.pkl`
  
- [ ] **06_Developpement_Modele.ipynb**
  - [ ] Entraîner 5 modèles
  - [ ] Comparer sur validation set
  - [ ] Générer: `best_model_*.pkl`
  
- [ ] **07_Evaluation_Modele.ipynb**
  - [ ] Validation croisée 5-fold
  - [ ] Analyser ROC, Precision-Recall, Confusion Matrix
  - [ ] Vérifier feature importance
  
- [ ] **08_Optimisation_Hyperparametres.ipynb**
  - [ ] Grid Search Random Forest
  - [ ] Grid Search Gradient Boosting
  - [ ] Générer: `final_optimized_model_*.pkl`

---

## 🎯 Objectifs du Projet

**Problème**: Recommander chansons Spotify avec tempo ↑ et danceability ↑

**Approche**: Classification binaire + Feature engineering

**Cibles**:
- Tempo > 100 BPM (≈"energique")
- Danceability > 0.65 (≈"très dansable")

**Métriques de Succès**:
- Accuracy ≥ 75%
- F1-Score ≥ 0.70
- ROC-AUC ≥ 0.80

---

## 📊 Données & Features

### Dataset
- Source: data.csv (ou data_cleaned.csv)
- Taille attendue: ~1000-3000 lignes
- Colonnes essentielles: tempo, danceability, energy, loudness, acousticness...

### Classes Cibles
- **Recommandable (1)**: ~15-25% du dataset
- **Non-Recommandable (0)**: ~75-85% du dataset

### Features Principales
| Feature | Type | Importance |
|---------|------|-----------|
| danceability | Float [0-1] | TRÈS HAUTE (cible) |
| tempo | Float [BPM] | TRÈS HAUTE (cible) |
| energy | Float [0-1] | HAUTE |
| loudness | Float [dB] | HAUTE |
| acousticness | Float [0-1] | MOYENNE |
| speechiness | Float [0-1] | MOYENNE |
| valence | Float [0-1] | BASSE |
| mode | Int {0,1} | BASSE |

### Features Engineered Créées
- `tempo_normalized`: Tempo en [0-1]
- `tempo_dance_score`: (tempo_norm + dance) / 2
- `synth_index`: 1 - acousticness
- `dance_potential`: dance × synth × (1-speech)
- `log_tempo`: log(tempo)
- `energy_loudness_interaction`: energy × loudness
- `energy_danceability_ratio`: energy / dance

---

## 🤖 Modèles & Performance

### Modèles Testés
1. **Logistic Regression** - Baseline, interprétable
2. **K-Neighbors** - Sensible au scaling
3. **Random Forest** - Ensemble robuste ⭐ (souvent meilleur)
4. **Gradient Boosting** - Très performant ⭐⭐ (après tuning)
5. **SVM (RBF)** - Non-linéaire, puissant

### Performance Attendue (Test Set)
| Métrique | Range | Cible |
|----------|-------|-------|
| Accuracy | 75-85% | ≥75% |
| Precision | 75-85% | Peu FP |
| Recall | 70-80% | Peu FN |
| F1-Score | 0.70-0.80 | ≥0.70 |
| ROC-AUC | 0.80-0.90 | ≥0.80 |

---

## 📁 Fichiers de Sortie

### Par Notebook
```
02_Preparation → df_prepared.csv
03_Analyse → df_with_target.csv
04_Feature → df_engineered.csv + [feature_scores]
05_Modele_Prep → X_train/val/test_scaled.csv, y_train/val/test.csv, scaler.pkl
06_Modele_Dev → best_model_*.pkl, model_comparison_results.csv
08_Optimization → final_optimized_model_*.pkl
```

### Dans `/Data/`:
- `.csv`: Données intermédiaires (réutilisables)
- `.pkl`: Modèles sérialisés (pour prédiction future)

---

## ⚙️ Hyperparamètres Clés

### Random Forest (optimisés)
```python
RandomForestClassifier(
    n_estimators=100,        # Nombre d'arbres
    max_depth=10,            # Profondeur max
    min_samples_split=5,     # Min samples pour split
    min_samples_leaf=2,      # Min samples par feuille
    max_features='sqrt',     # Features par split
    random_state=42
)
```

### Gradient Boosting (optimisés)
```python
GradientBoostingClassifier(
    n_estimators=100,        # Boosting stages
    learning_rate=0.1,       # Shrinkage
    max_depth=5,             # Profondeur arbres
    min_samples_split=5,
    subsample=0.8,           # % samples par stage
    random_state=42
)
```

---

## 🔍 Validation Croisée

**Stratégie**: 5-Fold Stratified (maintient ratio de classe)

**Split Initial**:
```
Train (70%)  → Used for K-Fold CV
Val (15%)    → Hyperparameter tuning
Test (15%)   → Final evaluation (jamais touché avant)
```

**Critère d'Acceptation**:
- CV Score Std Dev < 5% (stable)
- Test Score ≈ CV Score (pas de surapprentissage)
- Feature importances cohérentes

---

## 🚨 Points Critiques

⚠️ **NE PAS** (data leakage):
- Normaliser sur tout le dataset → ✓ Seulement sur train
- Tester sur des données seen pendant tuning → ✓ Test set isolé
- Utiliser popularity dans les features → ✓ Exclure explicitement

✅ **FAIRE** (bonnes pratiques):
- Utiliser `random_state=42` partout
- Stratifier tous les splits
- Évaluer avec validation croisée
- Documenter toutes les décisions
- Sauvegarder les modèles

---

## 💻 Commands Utiles

```python
# Charger modèle entraîné
import pickle
with open('final_optimized_model_RandomForest.pkl', 'rb') as f:
    model = pickle.load(f)

# Prédire sur nouvelles données
y_pred = model.predict(X_new_scaled)
y_proba = model.predict_proba(X_new_scaled)[:, 1]

# Charger scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
X_scaled = scaler.transform(X_new)
```

---

## 📚 Ressources Consultées

**Concepts ML**:
- Classification binaire & métriques
- Train/Val/Test split stratifié
- Validation croisée K-Fold
- Feature engineering & selection
- Hyperparameter tuning (Grid Search)
- Overfitting vs Underfitting

**Librairies**:
- pandas: Manipulation de données
- scikit-learn: Modèles & metrics
- matplotlib/seaborn: Visualisations
- numpy: Opérations numériques

---

## 🎓 Résultat Final

**Livrable**: Modèle ML entraîné et validé capable de:
✓ Prédire si une chanson est "recommandable" (tempo↑ + danceability↑)
✓ Générer des probabilités de recommandation
✓ Expliquer les prédictions (feature importance)
✓ Être facilement déployé en production

**Próxime Étape**: Créer une API pour utiliser le modèle en temps réel

---

**Version**: 1.0 | **Date**: Février 2026 | **Étudiant**: Data Science | **Projet**: UTT Spotify
