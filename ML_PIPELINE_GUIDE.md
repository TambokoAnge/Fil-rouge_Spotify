# Guide du Pipeline ML - Moteur de Recommandation Spotify

## Vue d'ensemble

Ce projet développe un **moteur de recommandation de chansons Spotify** basé sur le Machine Learning, conçu pour identifier et recommander des morceaux présentant un tempo élevé et une dansabilité accrue, indépendamment de leur popularité commerciale.

---

## Architecture du Pipeline ML

Le développement du modèle suit une architecture en **8 notebooks** couvrant toutes les phases essentielles d'un projet de ML académique et professionnel.

```
┌─────────────────────────────────────────────────────────────┐
│               PIPELINE ML - RECOMMANDATION SPOTIFY            │
├─────────────────────────────────────────────────────────────┤
│ Notebook 01: Planification & Objectifs                      │
│ ├─ Définition du problème                                   │
│ ├─ Analyse des features pertinentes                         │
│ └─ Hypothèses et métriques de succès                        │
├─────────────────────────────────────────────────────────────┤
│ Notebook 02: Préparation des Données                        │
│ ├─ Chargement et inspection                                 │
│ ├─ Détection de qualité (valeurs manquantes, doublons)      │
│ └─ Nettoyage préliminaire                                   │
├─────────────────────────────────────────────────────────────┤
│ Notebook 03: Analyse Exploratoire                           │
│ ├─ Distributions univariées                                 │
│ ├─ Création de la variable cible                            │
│ ├─ Analyse de corrélation                                   │
│ └─ Comparaison par classe                                   │
├─────────────────────────────────────────────────────────────┤
│ Notebook 04: Feature Engineering                            │
│ ├─ Création de features dérivées                            │
│ ├─ Analyse d'importance des features                        │
│ └─ Sélection finale des features                            │
├─────────────────────────────────────────────────────────────┤
│ Notebook 05: Préparation du Modèle                          │
│ ├─ Train/Validation/Test split stratifié                    │
│ ├─ Normalisation (StandardScaler)                           │
│ └─ Configuration de la validation croisée                   │
├─────────────────────────────────────────────────────────────┤
│ Notebook 06: Développement du Modèle                        │
│ ├─ Entraînement de 5 modèles                                │
│ ├─ Évaluation préliminaire                                  │
│ └─ Sélection du meilleur modèle                             │
├─────────────────────────────────────────────────────────────┤
│ Notebook 07: Évaluation du Modèle                           │
│ ├─ Validation croisée 5-Fold                                │
│ ├─ Courbes ROC et Precision-Recall                          │
│ ├─ Analyse des erreurs                                      │
│ └─ Feature importance                                       │
├─────────────────────────────────────────────────────────────┤
│ Notebook 08: Optimisation des Hyperparamètres               │
│ ├─ Grid Search pour Random Forest                           │
│ ├─ Grid Search pour Gradient Boosting                       │
│ ├─ Comparaison des modèles tuned                            │
│ └─ Sauvegarde du modèle final optimisé                      │
└─────────────────────────────────────────────────────────────┘
```

---

## Détails des Notebooks

### Notebook 01: Planification et Objectifs ✓

**Objectif**: Définir clairement le problème ML et établir les objectifs du projet.

**Contenu Principal**:
- **Problème**: Classification/Recommandation binaire (recommandable vs non-recommandable)
- **Variables Cibles**: 
  - Tempo > 100 BPM
  - Danceability > 0.65
- **Hypothèses Clés**:
  - H1: Tempo corrélé avec energy et loudness
  - H2: Danceability corrélée négativement avec acousticness et speechiness
  - H3: Indépendance vs popularity
- **Métriques de Succès**: Accuracy ≥ 75%, F1-Score, ROC-AUC
- **Modèles Envisagés**: Logistic Regression, Random Forest, Gradient Boosting, SVM

**À Faire**: 
- Lire intégralement ce notebook pour comprendre le contexte
- Valider les seuils definis (100 BPM et 0.65 danceability)
- Adapter si nécessaire selon vos objectifs

---

### Notebook 02: Préparation des Données ✓

**Objectif**: Nettoyer et préparer les données brutes pour l'analyse.

**Étapes**:
1. Chargement de data.csv et data_cleaned.csv
2. Analyse de la qualité (valeurs manquantes, doublons, types de données)
3. Vérification des variables critiques (tempo, danceability)
4. Détection des outliers (IQR method)
5. Sauvegarde d'un dataset préparé

**Sortie**: `df_prepared.csv` (données nettoyées)

**À Faire**: 
- Exécuter ce notebook en premier
- Vérifier que tempo et danceability sont bien présents
- Analyser les rapports de valeurs manquantes

---

### Notebook 03: Analyse Exploratoire ✓

**Objectif**: Comprendre les patterns et relationships dans les données.

**Étapes**:
1. Analyse univariée (distributions, statistiques)
2. Création de la variable cible (recommandable vs non-recommandable)
3. Matrice de corrélation
4. Scatter plots des relationships clés
5. Comparaison par classe cible
6. Boxplots stratifiés

**Sortie**: `df_with_target.csv` (données + classe cible)

**Insights Recherchés**:
- Distribution de la classe (ratio recommandable/non-recommandable)
- Corrélations fortes avec tempo et danceability
- Séparation entre les deux classes

---

### Notebook 04: Feature Engineering ✓

**Objectif**: Créer et sélectionner les features les plus pertinentes.

**Features Créées**:
- `tempo_normalized`: Tempo normalisé (0-1)
- `tempo_dance_score`: Score composite (tempo + danceability)/2
- `energy_loudness_interaction`: Interaction energy × loudness
- `synth_index`: Indice de synthétique (1 - acousticness)
- `dance_potential`: Score de dansabilité potentielle
- `log_tempo`: Logarithme du tempo
- `energy_danceability_ratio`: Ratio energy/danceability

**Sélection des Features**:
- Utilise SelectKBest avec f_classif
- Sélectionne features avec p-value < 0.05
- Réduit dimensionalité pour le modèle

**Sortie**: `df_engineered.csv` (données finales avec features sélectionnées)

---

### Notebook 05: Préparation du Modèle ✓

**Objectif**: Préparer les données pour l'entraînement du modèle.

**Étapes**:
1. **Train/Validation/Test Split Stratifié**:
   - 70% Train (1400 samples env.)
   - 15% Validation (300 samples env.)
   - 15% Test (300 samples env.)
2. **Normalisation**: StandardScaler (entraîné sur train set)
3. **Configuration K-Fold**: 5-fold Stratified Cross-Validation

**Sorties**: 
- `X_train_scaled.csv`, `X_val_scaled.csv`, `X_test_scaled.csv`
- `y_train.csv`, `y_val.csv`, `y_test.csv`
- `scaler.pkl` (pour normalisation future)

**Important**: 
- La séparation est stratifiée pour maintenir la distribution de classe
- Le scaler n'est entraîné que sur le train set (évite la data leakage)

---

### Notebook 06: Développement du Modèle ✓

**Objectif**: Entraîner et comparer plusieurs modèles candidats.

**Modèles Testés**:
1. **Logistic Regression**: Baseline simple, interprétable
2. **K-Neighbors**: Non-paramétrique, sensible à l'échelle
3. **Random Forest**: Ensemble, feature importance
4. **Gradient Boosting**: Généralement haute performance
5. **SVM (RBF)**: Non-linéaire, puissant mais lent

**Processus**:
1. Entraînement sur train set
2. Évaluation sur validation set
3. Comparaison: Accuracy, Precision, Recall, F1-Score, ROC-AUC
4. Sélection du meilleur (basé sur F1-Score)
5. Évaluation finale sur test set

**Sorties**:
- `best_model_[ModelName].pkl`: Modèle sélectionné
- `model_comparison_results.csv`: Résultats comparatifs

---

### Notebook 07: Évaluation du Modèle ✓

**Objectif**: Évaluation approfondie et validation du meilleur modèle.

**Analyses**:
1. **Validation Croisée 5-Fold**: 
   - Scores par fold pour évaluer la stabilité
   - Écart-type pour vérifier la généralisation
2. **Classification Report**: Precision, Recall, F1-score par classe
3. **Confusion Matrix**: TN, FP, FN, TP
4. **Courbes de Performance**:
   - ROC Curve + AUC
   - Precision-Recall Curve
5. **Analyse des Erreurs**: Faux positifs vs faux négatifs
6. **Feature Importance**: Quelles features sont les plus importantes?

**Acceptation du Modèle**:
- Accuracy ≥ 75% ✓
- Écart-type CV < 5% ✓
- Pas de surapprentissage (généralization gap < 5%) ✓
- Features tempo/danceability-related dominantes ✓

---

### Notebook 08: Optimisation des Hyperparamètres ✓

**Objectif**: Fine-tuner les hyperparamètres pour améliorer les performances.

**Approche**:
1. **Grid Search Random Forest**:
   - Paramètres: n_estimators, max_depth, min_samples_split, etc.
   - CV: 5-fold avec scoring F1
2. **Grid Search Gradient Boosting**:
   - Paramètres: learning_rate, max_depth, subsample, etc.
3. **Comparaison des Modèles Tuned**:
   - Évaluation sur test set
   - Visualisation des améliorations
4. **Sauvegarde du Modèle Final**:
   - `final_optimized_model_[ModelName].pkl`

**Résultat Final**: Modèle optimisé prêt pour le déploiement

---

## Flux de Travail Recommandé

### Première Exécution (Exploration)
```
01_Planification → 02_Préparation → 03_Analyse → 04_Feature_Eng → 05_Préparation_Modèle
```
**Durée estimée**: 30-45 minutes
**Résultat**: Compréhension complète du dataset et des relationships

### Deuxième Exécution (Modélisation)
```
06_Développement → 07_Évaluation → 08_Optimisation
```
**Durée estimée**: 45-60 minutes (selon la puissance de calcul)
**Résultat**: Modèle optimisé et évalué

### Itérations Futures
- Modifier les seuils de classification (tempo/danceability)
- Tester d'autres algorithmes
- Ajouter des features engineered
- Réentraîner avec de nouvelles données

---

## Fichiers Générés

| Notebook | Fichiers Générés |
|----------|-----------------|
| 02 | `df_prepared.csv` |
| 03 | `df_with_target.csv` |
| 04 | `df_engineered.csv`, `model_importance.csv` |
| 05 | `X_train/val/test_scaled.csv`, `y_train/val/test.csv`, `scaler.pkl` |
| 06 | `best_model_*.pkl`, `model_comparison_results.csv` |
| 07 | Visualisations (ROC, Confusion Matrix, etc.) |
| 08 | `final_optimized_model_*.pkl` |

---

## Interprétation des Résultats Clés

### Variables Cibles Optimales
- **Tempo**: 100 BPM (seuil conservative pour "énergétique")
- **Danceability**: 0.65 (seuil conservative pour "très dansable")

### Features Attendues Importantes
1. **Danceability** (cible directe)
2. **Energy** (corrélé à danceability)
3. **Acousticness** (inverse de synthétique)
4. **Loudness** (indicateur d'énergie)
5. **Speechiness** (inverse de dansabilité)

### Métriques Attendues
- **Accuracy**: 75-85%
- **F1-Score**: 0.70-0.80
- **ROC-AUC**: 0.80-0.90
- **Precision**: 75-85% (peu de faux positifs)
- **Recall**: 70-80% (capture la plupart des recommandables)

---

## Prochaines Étapes (Non Couvertes)

### 9. Déploiement (Application)
- Créer une API REST (FastAPI/Flask)
- Packager le modèle
- Déployer sur serveur cloud

### 10. Monitoring
- Tracker les performances en production
- Détécter la dérive du modèle
- Déclencher réentraînement si nécessaire

### 11. Améliorations Futures
- Incorporer des données utilisateur (collaborative filtering)
- Ajouter d'autres features musicales
- Implémenter A/B testing
- Créer une interface utilisateur

---

## Conseils Académiques

1. **Documentez Toujours**: Chaque décision doit être justifiée
2. **Reproductibilité**: Utilisez `random_state=42` partout
3. **Data Leakage**: Ne normalisez que sur le train set
4. **Stratification**: Maintenez la distribution de classe
5. **Cross-Validation**: Préférez K-fold à train/test simple
6. **Feature Importance**: Validez que les features pertinentes sont dominantes
7. **Erreur Analysis**: Comprendre les faux positifs/négatifs

---

## Questions Fréquentes

**Q: Pourquoi commencer par la planification?**
A: Pour clarifier le problème avant de coder. Cela évite les erreurs coûteuses.

**Q: Faut-il exécuter tous les notebooks?**
A: Oui, dans l'ordre. Chaque notebook dépend des sorties du précédent.

**Q: Comment améliorer les performances?**
A: (1) Plus de features engineered, (2) Tuning plus agressif, (3) Ensembling, (4) Plus de données.

**Q: Le modèle généralise-t-il bien?**
A: Vérifiez que test accuracy ≈ CV accuracy. Écart > 5% indique surapprentissage.

**Q: Quels seuils choisir pour tempo/danceability?**
A: 100 BPM et 0.65 sont des bonnes valeurs. Testez d'autres si nécessaire.

---

## Auteur & Licence

Créé pour le projet Spotify Recommendation Engine - UTT 2025

Ton d'académique étudiant en Data Science | Approche ML professionnelle
