# BrainScanAI : détection de tumeurs cérébrales par apprentissage semi-supervisé

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-CLAHE-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-4_notebooks-F37626?logo=jupyter&logoColor=white)

Classification d'IRM cérébrales (**normal** ou **cancer**) quand presque aucune image
n'est annotée : 100 images étiquetées par des experts, 1 406 sans étiquette. Le projet
teste une question concrète : **des étiquettes générées automatiquement améliorent-elles
le modèle ?**

> Projet 10 de la formation **AI Engineer** d'OpenClassrooms : « Labellisez et appliquez
> des approches semi-supervisées en traitement d'images ».
> Le scénario (start-up e-santé CurelyticsIA) est pédagogique. Ce travail n'est pas un
> outil de diagnostic.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Démarche](#démarche)
- [Passage à l'échelle](#passage-à-léchelle)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Faire annoter des IRM par des radiologues coûte cher. CurelyticsIA dispose donc de
beaucoup d'images, mais de très peu d'étiquettes. La mission consiste à :

1. **Explorer** les images et en extraire des caractéristiques visuelles.
2. **Regrouper** les images qui se ressemblent, sans utiliser les étiquettes.
3. **Comparer** un modèle entraîné sur les seules étiquettes d'experts à un modèle
   semi-supervisé, qui exploite aussi les images non annotées.
4. **Évaluer** si l'approche peut s'étendre à 4 millions d'images avec 5 000 €.

L'erreur la plus grave est de classer « normal » un cas de cancer. Le **rappel** sur la
classe cancer, c'est-à-dire la part des cancers détectés, est donc prioritaire. Le **F1**
résume l'équilibre entre rappel et précision.

## Résultats

Chaque approche est évaluée sur 5 tirages différents des données, avec 30 images de test
à chaque fois (moyenne ± écart-type) :

| Mesure          | Supervisé         | Semi-supervisé    |
| --------------- | ----------------- | ----------------- |
| Exactitude      | 0,913 ± 0,018     | 0,907 ± 0,028     |
| Précision       | 0,913 ± 0,054     | 0,922 ± 0,050     |
| Rappel (cancer) | **0,920** ± 0,073 | **0,893** ± 0,076 |
| F1              | 0,913 ± 0,021     | 0,905 ± 0,031     |

**Les deux approches se valent** : l'écart n'est pas significatif (test t apparié sur
l'exactitude, p = 0,75). Sur ce jeu de données, les étiquettes automatiques n'améliorent
pas le modèle.

L'objectif fixé était un rappel d'au moins 0,90 et un F1 d'au moins 0,85 :

| Approche       | Rappel ≥ 0,90         | F1 ≥ 0,85   |
| -------------- | --------------------- | ----------- |
| Supervisé      | atteint               | atteint     |
| Semi-supervisé | manqué de peu (0,893) | atteint     |

![Exactitude et F1 des deux approches sur 5 tirages](results/seeds_stability.png)

Sur un seul tirage, le semi-supervisé semblait meilleur (F1 de 0,933 contre 0,903). C'est
la répétition sur 5 tirages qui a montré que cet avantage tenait au hasard.

## Démarche

```mermaid
flowchart TB
    L[100 images étiquetées] --> Q[Contrôle qualité<br/>retrait de 96 doublons]
    N[1 406 images non étiquetées] --> Q
    Q --> F[Extraction de caractéristiques<br/>ResNet50]
    F --> K[Regroupement K-Means<br/>2 groupes]
    K --> P[983 étiquettes automatiques<br/>les plus fiables]
    P --> PE[Pré-entraînement<br/>ResNet18]
    PE --> FT[Ajustement sur<br/>55 images d'experts]
    Q --> S[Modèle supervisé<br/>55 images d'experts]
    FT --> C[Comparaison<br/>sur 5 tirages]
    S --> C
```

### 1. Contrôle des images

Les 1 506 images sont lisibles et au même format (512 × 512). **96 doublons exacts** ont
été retirés, dont 32 copies d'images étiquetées dans le lot non étiqueté : elles auraient
pu fausser l'évaluation. Il reste 99 images étiquetées et 1 311 non étiquetées.

### 2. Extraction des caractéristiques

Le contraste local est renforcé (CLAHE), puis un ResNet50 déjà entraîné sur ImageNet
résume chaque image en 2 048 valeurs.

### 3. Regroupement et étiquettes automatiques

| Algorithme | Résultat                                  | ARI   |
| ---------- | ----------------------------------------- | ----- |
| K-Means    | 2 groupes, proches des classes réelles    | 0,453 |
| DBSCAN     | aucun regroupement exploitable            | 0,000 |

L'ARI mesure l'accord avec les vraies étiquettes : 1 est parfait, 0 équivaut au hasard.

Chaque groupe K-Means reçoit l'étiquette à laquelle il correspond le mieux. Sur les images
d'experts, ces étiquettes sont justes dans **84 % des cas**. Seules les 75 % les plus
fiables de chaque groupe sont gardées, soit 983 images.

![Regroupement des images avec K-Means et DBSCAN](results/clustering_comparison.png)

### 4. Entraînement

Les deux approches utilisent un ResNet18 et les mêmes images d'experts (55 pour
l'entraînement, 14 pour la validation, 30 pour le test) :

- **Supervisé** : entraînement direct sur les 55 images.
- **Semi-supervisé** : pré-entraînement court sur les 983 étiquettes automatiques, avec les
  premières couches figées, puis ajustement sur les 55 images.

L'entraînement s'arrête dès que le modèle ne progresse plus sur la validation.

## Passage à l'échelle

Annoter à la main 4 millions d'images est hors de portée avec 5 000 €. La proposition
consiste à automatiser la masse et à réserver le budget aux experts :

| Poste                                         | Volume     | Coût estimé  |
| --------------------------------------------- | ---------- | ------------ |
| Calcul et étiquetage automatique              | 4 millions | environ 50 € |
| Annotation experte de référence               | 2 000      | 4 000 €      |
| Cas ambigus soumis à un expert                | 500        | 1 000 €      |

Ces montants sont des estimations, avec une annotation à 2 € par image. Le projet est jugé
faisable sous trois conditions : vérifier la qualité des étiquettes automatiques, utiliser
un modèle adapté à l'imagerie médicale et garder un expert dans la boucle.

## Structure du projet

```text
├── 01_analyse_exploratoire_complet.ipynb        # Qualité des images et doublons
├── 02_preprocessing_feature_extraction.ipynb    # Extraction avec ResNet50
├── 03_clustering_pseudo_labels.ipynb            # K-Means, DBSCAN, étiquettes automatiques
├── 04_apprentissage_semi_supervise.ipynb        # Entraînements et comparaison
├── data/                                        # Images étiquetées et non étiquetées
├── features/                                    # Caractéristiques extraites
├── models/                                      # Modèles entraînés
├── reports/                                     # Analyse de la luminosité
├── results/                                     # Mesures et graphiques
├── support/                                     # Présentation au format Marp
└── requirements.txt
```

## Installation

Prérequis : Python 3.11. Le dépôt contient les images et les modèles, prévoir environ
400 Mo.

```bash
git clone https://github.com/Christophe-Ringot/OC_P10_Detection_Tumeurs_Cerebrales.git
cd OC_P10_Detection_Tumeurs_Cerebrales

python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Les versions figées ont été relevées sous Windows. Sous Linux ou macOS, retirer la ligne
`pywinpty` de `requirements.txt` en cas d'erreur.

## Utilisation

Les résultats sont déjà enregistrés dans les notebooks, lisibles directement sur GitHub.

Pour tout relancer, exécuter les notebooks dans l'ordre, de 01 à 04 :

```bash
jupyter lab
```

Le notebook 04 entraîne de nombreux modèles : compter plusieurs dizaines de minutes sans
carte graphique.

La [présentation du projet](support/support_presentation.md) résume la démarche et les
recommandations.

## Limites

- **Très petit jeu de test** : avec 30 images, dont 15 cancers, une seule erreur change le
  rappel de près de 7 points.
- **Intérêt du semi-supervisé non démontré** : le modèle supervisé fait aussi bien avec les
  mêmes 55 images d'experts. Le gain espéré à grande échelle reste une hypothèse.
- **Étiquettes automatiques imparfaites** : environ 16 % d'erreurs sur les images d'experts,
  mesurées avant le filtrage des plus fiables.
- **Doublons approchés** : seules les copies exactes sont retirées. Des images presque
  identiques restent présentes, y compris entre les deux lots.
- **Caractéristiques générales** : ResNet50 a appris sur des photos courantes, pas sur des
  IRM.
- **Aucune validation clinique** : les images viennent d'un jeu public à usage académique.

## Pistes d'amélioration

- Agrandir le jeu de test annoté par des experts.
- Retirer aussi les images presque identiques avant l'évaluation.
- Utiliser un modèle pré-entraîné sur des images médicales.
- Faire annoter en priorité les images les plus ambiguës.
- Ajuster le seuil de décision pour manquer moins de cancers.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
