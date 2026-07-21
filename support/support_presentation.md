---
marp: true
title: BrainScanAI
theme: utopios
paginate: true
author: Christophe Ringot
header: "![h:60px]()"
footer: "Christophe Ringot"
---

<!-- _class: lead -->
<!-- _paginate: false -->

# BrainScanAI

---

## Labellisation semi-supervisée d'IRM cérébrales

<br>

Détection **normal / cancer** par extraction de features, clustering et pseudo-labellisation et recommandations pour un passage à l'échelle (4 M d'images, 5 000 €).

---

## 1. Contexte, objectifs & contraintes

<br>

### Le besoin métier

<br>

- Peu de labels experts (annotation radiologue coûteuse), beaucoup d'images non annotées.
- Budget de labellisation IA **très serré : 300 €** pour ce dataset.
- Objectif : **valoriser la masse non annotée** sans payer l'annotation complète.

---

## Objectifs de la mission

<br>

- Extraire des features avec un modèle **pré-entraîné** (ResNet).
- Clustering exploratoire des regroupements naturels.
- Approche semi-supervisée exploitant les labels partiels.
- Recommander un passage à l'échelle **(4 M images / 5 000 €)**.

---

## 2. Definition of Done & métrique critique

<br>

### Quelle erreur coûte le plus cher ?

<br>

- **Faux négatif** : Un cancer classé « normal » => diagnostic manqué, conséquence potentiellement vitale. **Erreur critique.**
- **Faux positif** : Un cas normal classé « cancer » => examen inutile, rattrapable.

---

## 2. Definition of Done & métrique critique

<br>

On **priorise le recall** (sensibilité) sur la classe cancer, le **F1** sert de métrique de synthèse. L'accuracy seule est insuffisante. Le modèle reste un **outil d'aide au tri**.

<br>

**« Done » si… :**

- Pipeline reproductible de bout en bout.
- ≥ 2 algos de clustering comparés (ARI).
- Supervisé vs semi-supervisé sur mêmes splits, en F1 & recall, **multi-seeds**.

---

## 2. Definition of Done & métrique critique

<br>

**« Done » si… :**

- **Seuil chiffré :** recall ≥ 0,90 et F1 ≥ 0,85 (moyenne 5 seeds).
- Recommandation de mise à l'échelle documentée.

<br>

**POC** : 30 images de test/split => seuil = critère d'acceptation, pas une spec clinique.

---

## 3. Données & contrôle qualité

<br>

**Nettoyage & réduction des biais** :

- Détection des images corrompues, résolutions, modes colorimétriques et formats.
- Analyse luminosité/contraste + correction locale **CLAHE**.
- **Doublons & data leakage** : liste d'exclusion `images_to_exclude.csv` pour éviter la fuite train/test.

---

### Pourquoi c'est important

<br>

- Homogénéité des sources => clustering non parasité par des artefacts techniques.
- Éviter qu'un doublon présent en train et test gonfle artificiellement les scores.
- Contraste homogène => features ResNet plus comparables.

---

## 4. Pipeline en 4 étapes

- **01 · Qualité** => **02 · Features** => **03 · Clustering** => **04 · Semi-supervisé**
  - **01 · Qualité** : Nettoyage, CLAHE, doublons & data leakage.
  - **02 · Features** : ResNet50 (ImageNet), normalisation, embeddings 2048-d.
  - **03 · Clustering** : PCA + t-SNE, K-Means vs DBSCAN, pseudo-labels filtrés.
  - **04 · Semi-supervisé** : Pré-entraînement + fine-tuning, éval multi-seeds.

---

## 5. Extraction de features (ResNet50)

- **Choix & preprocessing** :
  - **ResNet50 pré-entraîné ImageNet**, couche de classification retirée => vecteur 2048-d.
  - Conversion RGB, **CLAHE** pour le contraste local, resize 224×224.
  - **Normalisation ImageNet** (mean/std standard) => cohérence avec le pré-entraînement.
  - Embeddings sauvegardés (`features/*.npy`) : exploitables directement en aval.

---

## 6. Clustering exploratoire : plusieurs algorithmes

- **Démarche** :
  - Standardisation puis **PCA (95 % variance)** + **t-SNE** pour la visualisation 2D.
  - **K-Means** : choix de k par coude (inertie) + silhouette → k=2.
  - **DBSCAN** : eps via graphe des k-distances, min_samples.
  - Évaluation objective par **ARI** sur les données labellisées.

---

<br>

<img src="images/kmeans_k_selection.png" alt="Choix du nombre de clusters K-Means" width="1200">

---

## 7. Pseudo-labellisation par seuil de confiance

- **Principe**
  - Alignement des clusters (0/1) sur les vraies classes via les données labellisées.
  - **Score de confiance** = proximité au centroïde ; on ne garde que les plus fiables.
  - **983 pseudo-labels confiants** conservés (sur 1 406) — **coût d'annotation nul**.
  - Limiter la propagation d'erreurs vers l'apprentissage semi-supervisé.

---

<img src="images/pseudo_label_confidence.png" alt="Choix du nombre de clusters K-Means" width="1200">

---

## 8. Apprentissage semi-supervisé en 2 phases

- **Phase 1 : Pré-entraînement prudent** :
  - Sur les 983 pseudo-labels (signal bruité ~87 %).
  - **Learning rate réduit** + **gel partiel du backbone** → préserver les features ImageNet.

- **Phase 2 : Fine-tuning** :
  - Sur les labels experts (55 train / 14 val).
  - LR plus faible, **early stopping** (patience 7), sauvegarde du meilleur modèle.

---

<br>
<br>

<img src="images/learning_curves_comparison.png" alt="Choix du nombre de clusters K-Means" width="1200">

---

## 9. Supervisé vs semi-supervisé

**Résultats — multi-seeds (5 graines)**

| Métrique (moy. ± σ) |     Supervisé | Semi-supervisé |
| ------------------- | ------------: | -------------: |
| Accuracy            | 0,913 ± 0,016 |  0,907 ± 0,025 |
| F1-score            | 0,913 ± 0,019 |  0,905 ± 0,028 |
| Recall (cancer)     | 0,920 ± 0,065 |  0,893 ± 0,068 |
| Précision           | 0,913 ± 0,049 |  0,922 ± 0,045 |

- Test t apparié sur le F1 : **p ≈ 0,72** → **aucune différence significative**. Le semi-supervisé n'est ni meilleur ni pire ici.

- **DoD :** recall ≥ 0,90 atteint - F1 ≥ 0,85 atteint

---

<img src="images/seeds_stability.png" alt="Choix du nombre de clusters K-Means" width="1200">

---

## 10. Que faut-il en conclure ?

- **La vraie valeur est économique** :
  - Le semi-supervisé atteint un modèle **équivalent** à la baseline **sans payer l'annotation** des 1 400 images : les pseudo-labels sont gratuits. Sur un jeu réel bien plus grand, c'est ce qui rend le projet finançable.

- **Pourquoi pas de gain de performance ici ?**
  - Jeu de test minuscule (30 images/split) → forte variance.
  - Features ImageNet non spécialisées imagerie médicale.
  - La baseline supervisée est déjà forte grâce au transfer learning.

---

## 11. 4 M d'images pour 5 000 € : faisable ?

<br>

**Passage à l'échelle** :

<br>

- La partie automatique est quasi gratuite

| Étape                                      | Coût estimé |
| ------------------------------------------ | ----------: |
| Features ResNet50 sur 4 M (GPU T4, ~3-4 h) |     ~5-15 € |
| Stockage feature store (~32 Go)            |   qq €/mois |
| Clustering + pseudo-labels (CPU)           | négligeable |

---

## 11. 4 M d'images pour 5 000 € : faisable ?

<br>

- **Allouer les 5 000 € sur l'humain** :

| Poste                                   |   Vol. |         Coût |
| --------------------------------------- | -----: | -----------: |
| Automatique (4 M)                       |    4 M |        ~50 € |
| Seed expert (fine-tuning + validation)  | ~2 000 |     ~4 000 € |
| Arbitrage cas ambigus (active learning) |   ~500 |     ~1 000 € |
| **Total**                               |        | **~5 000 €** |

- **Verdict : faisable** : on ne labellise pas 4 M images, on finance un noyau expert + l'active learning. (base ~2 €/image)

---

## 12. Sous quelles conditions ?

<br>

1. **Calibrer le seuil** — Re-mesurer la qualité des pseudo-labels (~87 % sur le POC) sur le seed expert avant de faire confiance à l'échelle.
2. **Domain shift** — Features ImageNet ≠ IRM. Prévoir un encodeur adapté (fine-tuning / auto-supervisé médical) pour un meilleur clustering.
3. **Human-in-the-loop** — Router les cas basse confiance vers un expert (active learning) plutôt que pseudo-labelliser aveuglément.

---

## 12. Sous quelles conditions ?

<br>

4. **Coût réel** — Plan basé sur ~2 €/image. À 10 €/image : réduire le seed, s'appuyer davantage sur les pseudo-labels.
5. **Monitoring** — Surveiller la dérive des pseudo-labels et la distribution des scores de confiance dans le temps.
6. **Priorité métrique** — Piloter sur le **recall cancer** ; un faux négatif reste l'erreur la plus coûteuse à l'échelle.

---

## 13. Conclusion

- **Ce qui est livré** :

- Pipeline reproductible en 4 notebooks : features → clustering → pseudo-labels → semi-supervisé.
- Plusieurs algorithmes testés (K-Means, DBSCAN) et comparés (ARI).
- Évaluation honnête **multi-seeds** en F1 & recall.
- **Definition of Done atteinte** (recall ≥ 0,90 ; F1 ≥ 0,85).

---

## 13. Conclusion

<br>

**Message clé**

La pseudo-labellisation ne rend pas le modèle plus précis sur ce POC, mais elle **supprime le coût d'annotation de la masse des données**. C'est ce qui rend le passage à **4 M d'images pour 5 000 €** réaliste — à condition de calibrer le seuil, d'adapter l'encodeur au médical et de garder un expert dans la boucle.

<br>

- **Prochaine étape** : encodeur spécialisé imagerie + boucle d'active learning.
