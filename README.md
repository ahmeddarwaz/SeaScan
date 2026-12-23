# SeaScan — Classification de navires dans des images satellitaires par CNN léger

Projet de Deep Learning (classification binaire) visant à détecter la présence d'un navire dans des images satellitaires RGB de `80 × 80` pixels à l'aide d'un réseau de neurones convolutif (CNN) léger, exécutable sur **CPU** sans GPU dédié.

## Jeu de données (ShipsNet)

- **Source** : [`jonathan-roberts1/Ships-In-Satellite-Imagery`](https://huggingface.co/datasets/jonathan-roberts1/Ships-In-Satellite-Imagery) (copie Hugging Face du dataset *Ships in Satellite Imagery* de Robert Hammell).
- **Sous-ensemble utilisé** : **1 600 images** (`400` navires, `1 200` sans navire), conservant la répartition originale **25 % / 75 %**.
- **Harmonisation des étiquettes** : dans la copie Hugging Face, `0 = navire` et `1 = non-navire`. Le pipeline inverse explicitement ces étiquettes afin que la classe positive soit toujours **`1 = navire`** et **`0 = non-navire`**.
- **Partition stratifiée** : `70 %` apprentissage / `15 %` validation / `15 %` test (graine aléatoire fixe `42`).

## Architecture du CNN léger

```text
Entrée RGB (3 × 80 × 80)
  → Conv2d(3 → 16, 3×3) + ReLU + MaxPool2d(2×2)   [16 × 40 × 40]
  → Conv2d(16 → 32, 3×3) + ReLU + MaxPool2d(2×2)  [32 × 20 × 20]
  → Conv2d(32 → 32, 3×3) + ReLU + MaxPool2d(2×2)  [32 × 10 × 10]
  → Flatten (3 200) → Linear(3 200 → 32) + ReLU
  → Linear(32 → 1)  [logit → Sigmoid → probabilité ∈ [0, 1]]
```

## Paramètres d'entraînement recommandés

- **Batch size** : `32`
- **Époques maximales** : `12` (arrêt anticipé avec `patience = 3` sur la perte de validation)
- **Optimiseur** : `Adam` (`lr = 0.001`)
- **Fonction de perte** : `BCEWithLogitsLoss` pondérée (`pos_weight = n_neg / n_pos ≈ 3.0`)
- **Seuil de décision** : `0.5`

## Structure du projet

```text
SeaScan/
├── models/                        # Poids sauvegardés du modèle (.pt)
├── notebooks/
│   └── SeaScan_Classifier.ipynb   # Notebook complet prêt à exécuter
├── results/                       # Courbes, matrices de confusion et exemples d'erreurs
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Téléchargement, harmonisation, split stratifié, DataLoaders
│   ├── model.py                   # Architecture CNN léger, entraînement et arrêt anticipé
│   └── evaluate.py                # Métriques, baseline triviale, matrice de confusion, erreurs
├── Projet_DL.pdf                  # Sujet et protocole expérimental
├── requirements.txt
└── README.md
```

## Installation et exécution

```bash
# 1. Créer et activer un environnement virtuel
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer le notebook Jupyter
jupyter notebook notebooks/SeaScan_Classifier.ipynb
```

## Protocole d'évaluation

Les performances sont mesurées sur le **jeu de test** (non utilisé pendant le choix des hyperparamètres) avec :
- **Accuracy**, **Précision (navire)**, **Rappel (navire)**, **F1-score (navire)** et **Matrice de confusion**.
- **Comparaison obligatoire** avec un classifieur trivial (« toujours sans navire » : 75 % d'accuracy, 0 % de rappel).
- **Analyse critique** d'au moins 4 erreurs du modèle (faux positifs / faux négatifs).
- **Limite méthodologique** : le découpage stratifié par image peut placer des patchs issus d'une même scène satellitaire dans les ensembles d'entraînement et de test.
