# Task 4 : Food-101, compresser un réseau de classification

Tous les chiffres viennent de `results/task4/task4_comparison.csv` et `results/task4/task4_summary.csv` (générés par `task4_food101.experiment` puis `task4_food101.report`). Aucun calcul n'a été relancé pour écrire ce document.

## 1. Objectif, entrées, sorties

- **Problème** : classification supervisée multiclasse d'images de plats (101 classes). On part d'un réseau déjà entraîné et très performant (la référence, **Swin**) et on cherche un réseau **plus petit, plus rapide et avec le moins de perte de précision possible**. On compresse par distillation, élagage (*pruning*) et quantification.
- **Entrée** : une image couleur redimensionnée à 256 px puis recadrée au centre en 224 × 224 × 3, soit 150 528 valeurs, normalisées avec la moyenne et l'écart-type d'ImageNet. Pas d'augmentation de données (les logits du professeur sont mis en cache sur l'image non augmentée).
- **Sortie** : 101 logits ; la prédiction est la classe de logit maximal (top-1). Le top-5 compte une réussite si la bonne classe est parmi les 5 plus probables.
- **Données** : Food-101, 101 000 images, 1 000 par classe.

| Jeu | Images | Sert à |
|---|---|---|
| Entraînement | 68 175 | entraîner les élèves (90 % du train officiel, graine 0) |
| Validation | 7 575 | choisir le modèle retenu (10 % du train officiel) |
| Test | 25 250 | évaluation finale (split officiel, 250 images par classe) |

- **Référence (Swin)** : `skylord/swin-finetuned-food101`, révision figée. 86,85 M de paramètres, 347,6 Mo. Il n'a pas de score de validation comparable : il a été affiné par un tiers sur tout le train officiel, qui contient nos images de validation.
- **Élèves** : MobileNetV3-large, EfficientNet-B0 et ResNet-18, initialisés avec ImageNet et réentraînés sur Food-101 (AdamW, taux d'apprentissage 1e-4, batch 32, 5 époques : valeurs par défaut de `experiment.py`, qui ne sont pas enregistrées dans le CSV).
- **Mesures de coût** : taille du modèle sérialisé en Mo décimaux (état seul, sans optimiseur), taille après gzip, latence **CPU, 1 thread, batch 1**, médiane de 5 passages sur 32 images, après 10 échauffements, prétraitement exclu. Toutes les mesures sont faites sur le même CPU (Intel Xeon à 2,00 GHz) avec la même graine.

## 2. Méthodes de compression comparées

| Méthode | Principe | Où |
|---|---|---|
| Baseline | l'élève est entraîné seul, avec les vraies étiquettes | 3 architectures |
| Distillation (KD) | perte = (1 − α) · entropie croisée + α · T² · KL(élève ‖ professeur), les logits de Swin étant mis en cache. On balaye T ∈ {2, 4} et α ∈ {0,25 ; 0,75} | 3 architectures |
| Élagage | suppression globale des poids de plus faible valeur absolue (30, 50, 70 %), puis réentraînement | ResNet-18 |
| Quantification dynamique int8 | seules les couches `Linear` sont converties | ResNet-18 |
| Quantification statique int8 | calibration sur 1 024 images d'entraînement | ResNet-18 |
| QAT (*quantization-aware training*) int8 | réentraînement avec quantification simulée, choix sur la validation | ResNet-18 |

Limites de périmètre : la quantification statique et le QAT ne sont possibles que pour ResNet-18 (EfficientNet n'a pas de version quantifiable dans torchvision). Dans le CSV, le balayage de distillation se limite à T ∈ {2, 4} et α ∈ {0,25 ; 0,75} ; les valeurs T = 8 et α = 0,5 mentionnées dans le README n'y figurent pas.

## 3. Règle de sélection (tranchée)

Deux règles coexistaient et se contredisaient :

- **README** : « validation top-1 de l'élève à moins de 2 points du top-1 test de Swin ».
- **`report.py`** : « parmi les élèves dont le top-1 de **validation** est à moins de 1 point du meilleur élève, prendre le plus petit en Mo ; le test n'est utilisé que pour rapporter le résultat ».

**On retient la règle de `report.py`**, pour trois raisons :

1. Celle du README compare un score de validation (élève) à un score de test (Swin) : ce sont deux jeux différents, et la validation de Swin n'est de toute façon pas comparable (voir §1).
2. Elle ne sélectionne **aucun modèle**. Le meilleur élève a 80,7 % en validation contre 92,2 % pour Swin au test (−11,5 points), et 84,6 % au test (−7,5 points). Aucun n'approche les 2 points, ni en validation, ni au test.
3. Celle de `report.py` est applicable sans regarder le test : le choix se fait sur la validation seule.

**Application** : meilleur élève en validation = `efficientnet_b0_t4_a0.75` (80,71 %). Seuil = 80,71 − 1 = 79,71 %. Cinq modèles passent : les quatre EfficientNet-B0 distillés (80,71 ; 80,51 ; 80,45 ; 79,72 %) et `mobilenet_v3_large_t4_a0.75` (79,78 %). Les quatre EfficientNet-B0 ont la même taille (16,85 Mo, plus petite que les 17,54 Mo de MobileNetV3) ; le plus haut en validation est retenu :

> **Modèle retenu : `efficientnet_b0_t4_a0.75`** (EfficientNet-B0, distillé avec T = 4 et α = 0,75).

Les ResNet-18 quantifiés sont plus petits (11,4 Mo) mais ont au mieux 76,1 % en validation : ils sont écartés. L'objectif « moins de 2 points de Swin » du README n'est **pas atteint** : on le rapporte comme un résultat, pas comme un critère.

## 4. Résultats

Score de validation = 7 575 images ; score de test = 25 250 images ; « écart » = top-1 test du modèle − top-1 test de Swin, en points de pourcentage (pt).

| Modèle | Méthode | Params (M) | Taille (Mo) | Latence CPU (ms) | Top-1 val. (%) | Top-1 test (%) | Top-5 test (%) | Écart vs Swin (pt) |
|---|---|---|---|---|---|---|---|---|
| `swin` | référence | 86,85 | 347,6 | 463,3 | n/a | 92,2 | 98,9 | 0,0 |
| `efficientnet_b0_baseline` | baseline | 4,14 | 16,9 | 35,0 | 78,7 | 83,0 | 96,3 | −9,1 |
| `efficientnet_b0_t4_a0.75` **(retenu)** | distillé | 4,14 | 16,9 | 36,2 | 80,7 | 84,6 | 96,9 | −7,5 |
| `efficientnet_b0_t2_a0.75` | distillé | 4,14 | 16,9 | 41,9 | 80,4 | 84,5 | 96,8 | −7,7 |
| `efficientnet_b0_t4_a0.25` | distillé | 4,14 | 16,9 | 43,2 | 80,5 | 84,3 | 96,8 | −7,8 |
| `efficientnet_b0_t2_a0.25` | distillé | 4,14 | 16,9 | 45,2 | 79,7 | 83,9 | 96,5 | −8,2 |
| `mobilenet_v3_large_baseline` | baseline | 4,33 | 17,5 | 21,1 | 76,7 | 80,9 | 95,8 | −11,3 |
| `mobilenet_v3_large_t4_a0.75` | distillé | 4,33 | 17,5 | 21,8 | 79,8 | 83,9 | 96,6 | −8,3 |
| `mobilenet_v3_large_t2_a0.75` | distillé | 4,33 | 17,5 | 21,4 | 79,4 | 83,2 | 96,5 | −9,0 |
| `mobilenet_v3_large_t4_a0.25` | distillé | 4,33 | 17,5 | 21,7 | 79,1 | 82,9 | 96,5 | −9,2 |
| `mobilenet_v3_large_t2_a0.25` | distillé | 4,33 | 17,5 | 20,9 | 78,8 | 82,6 | 96,1 | −9,6 |
| `resnet18_baseline` | baseline | 11,23 | 45,0 | 58,6 | 71,2 | 75,2 | 93,3 | −16,9 |
| `resnet18_t4_a0.75` | distillé | 11,23 | 45,0 | 56,9 | 74,7 | 78,6 | 94,6 | −13,5 |
| `resnet18_t2_a0.75` | distillé | 11,23 | 45,0 | 60,2 | 74,0 | 78,2 | 94,2 | −13,9 |
| `resnet18_t4_a0.25` | distillé | 11,23 | 45,0 | 56,9 | 73,0 | 77,4 | 94,0 | −14,8 |
| `resnet18_t2_a0.25` | distillé | 11,23 | 45,0 | 58,4 | 72,8 | 77,0 | 93,6 | −15,2 |
| `resnet18_pruned_0.3` | élagué 30 % | 11,23 | 45,0 | 57,6 | 72,9 | 77,0 | 93,7 | −15,1 |
| `resnet18_pruned_0.5` | élagué 50 % | 11,23 | 45,0 | 52,8 | 73,5 | 78,1 | 94,2 | −14,1 |
| `resnet18_pruned_0.7` | élagué 70 % | 11,23 | 45,0 | 59,4 | 74,4 | 78,6 | 94,4 | −13,6 |
| `resnet18_baseline_dynamic` | int8 dynamique | 11,23 | 44,8 | 65,1 | 71,1 | 75,2 | 93,3 | −17,0 |
| `resnet18_distilled_dynamic` | int8 dynamique | 11,23 | 44,8 | 57,8 | 74,7 | 78,6 | 94,6 | −13,5 |
| `resnet18_baseline_static` | int8 statique | 11,23 | 11,4 | 36,9 | 70,8 | 74,9 | 93,2 | −17,3 |
| `resnet18_distilled_static` | int8 statique | 11,23 | 11,4 | 31,3 | 74,6 | 78,3 | 94,5 | −13,9 |
| `resnet18_baseline_qat` | QAT int8 | 11,23 | 11,4 | 37,7 | 74,4 | 78,7 | 94,6 | −13,4 |
| `resnet18_distilled_qat` | QAT int8 | 11,23 | 11,4 | 32,2 | 76,1 | 80,4 | 95,0 | −11,7 |

### Modèle retenu face à la référence (scores test)

| | Swin | `efficientnet_b0_t4_a0.75` | Facteur |
|---|---|---|---|
| Top-1 test | 92,2 % | 84,6 % | −7,5 pt |
| Top-5 test | 98,9 % | 96,9 % | −2,0 pt |
| Paramètres | 86,85 M | 4,14 M | 21,0 × moins |
| Taille | 347,6 Mo | 16,9 Mo | 20,6 × plus petit |
| Taille après gzip | 322,1 Mo | 15,6 Mo | 20,7 × plus petit |
| Latence CPU, 1 thread | 463,3 ms | 36,2 ms | 12,8 × plus rapide |

## 5. Figures commentées

### 5.1 Précision en fonction de la taille

![Top-1 test en fonction de la taille du modèle (échelle logarithmique)](../../results/task4/task4_accuracy_size.png)

Axes : taille sur disque (Mo, échelle log) en abscisse, top-1 test (%) en ordonnée. Chaque couleur est une méthode, chaque forme une architecture, la courbe pointillée est le front de Pareto, le cercle noir est le modèle retenu.

- **Le front de Pareto est très raide au début, puis plat.** Passer de 347,6 Mo (Swin) à 16,9 Mo (EfficientNet-B0 distillé) ne coûte que 7,5 points, soit une réduction de taille de 20,6 ×. Réduire encore à 11,4 Mo (ResNet-18 QAT distillé) coûte 4,2 points de plus (84,6 % → 80,4 %) pour 1,5 × de gain seulement. Le meilleur compromis est donc autour de 17 Mo.
- **Trois groupes de points.** (1) À 45 Mo, tous les ResNet-18 en flottants, l'élagage et la quantification dynamique : même taille, scores entre 75,2 et 78,6 %. (2) À 17 Mo, EfficientNet-B0 et MobileNetV3, entre 80,9 et 84,6 %. (3) À 11,4 Mo, les ResNet-18 quantifiés en statique et en QAT, entre 74,9 et 80,4 %. À taille égale, **l'architecture compte plus que la méthode de compression** : les ResNet-18 à 45 Mo sont dominés par des réseaux 2,7 × plus petits.
- **Seuls la quantification statique et le QAT réduisent la taille** (45,0 → 11,4 Mo, soit ≈ 4 ×, ce qui correspond à 32 bits → 8 bits). L'élagage et la quantification dynamique laissent la taille quasi inchangée (44,8 à 45,0 Mo).
- Remarque de lecture : sur cette figure, des étiquettes de points très proches (ResNet-18 quantifiés) sont décalées. Les valeurs exactes sont dans le tableau du §4.

### 5.2 Précision en fonction de la latence

![Top-1 test en fonction de la latence CPU](../../results/task4/task4_accuracy_latency.png)

Axes : latence CPU (ms par image, 1 thread, échelle log) en abscisse, top-1 test (%) en ordonnée.

- **MobileNetV3 est le plus rapide** (20,9 à 21,8 ms, soit 21 à 22 × plus rapide que Swin), **EfficientNet-B0 à taille égale est 1,6 à 2,2 × plus lent** (35,0 à 45,2 ms). La taille mémoire ne prédit donc pas la latence. Hypothèse : EfficientNet-B0 fait plus de calcul que MobileNetV3-large (≈ 0,39 contre ≈ 0,22 GFLOPs d'après la documentation torchvision, valeurs non mesurées ici) pour un nombre de paramètres comparable.
- **Le ResNet-18 flottant est lent** (≈ 57 à 60 ms) malgré sa précision modeste : il fait beaucoup plus de calcul (≈ 1,8 GFLOPs d'après torchvision, convolutions denses). La quantification statique et le QAT le ramènent à 31 à 38 ms (≈ 1,5 à 1,9 × plus rapide), mais il reste moins rapide et moins précis que MobileNetV3.
- **L'élagage ne fait pas gagner de temps** (52,8 à 59,4 ms contre 58,6 ms) : les poids mis à zéro sont stockés et calculés en dense.
- **Sur le front latence**, le meilleur point à faible latence est MobileNetV3 distillé (`t4_a0.75`, 21,8 ms, 83,9 % au test), puis EfficientNet-B0 distillé (36,2 ms, 84,6 %). Passer de l'un à l'autre coûte 1,7 × de temps pour 0,8 point.

### 5.3 Précision en fonction de la taille compressée (gzip)

![Top-1 test en fonction de la taille après gzip](../../results/task4/task4_accuracy_gzip_size.png)

- **L'élagage devient utile si on compresse le fichier** : le ResNet-18 de 41,7 Mo (gzip) passe à 25,1 Mo avec 50 % d'élagage et à 17,0 Mo avec 70 %, pour une perte d'au plus 0,5 pt (78,1 % et 78,6 % contre 78,6 % pour le ResNet-18 distillé `resnet18_t4_a0.75`). Cela reste plus gros que les réseaux quantifiés statique/QAT (9,7 Mo).
- Les ResNet-18 quantifiés restent les plus petits après compression (9,7 Mo), mais ils sont à 78,3 % (statique) et 80,4 % (QAT), sous le EfficientNet-B0 distillé (15,6 Mo, 84,6 %).

## 6. Interprétation

**Distillation.** C'est la méthode la plus rentable : elle ne change ni la taille ni le coût d'inférence et améliore le top-1 test des trois architectures par rapport à la baseline (même architecture, mêmes données). Gains avec T = 4, α = 0,75 : EfficientNet-B0 +1,6 pt (83,0 → 84,6 %), MobileNetV3 +3,0 pt (80,9 → 83,9 %), ResNet-18 +3,4 pt (75,2 → 78,6 %). Le professeur apporte une information que les étiquettes dures n'ont pas : la distribution de probabilité sur les 101 classes dit quels plats se ressemblent. Plus l'élève est faible au départ, plus il en profite.

- **α élevé fait mieux** : α = 0,75 bat α = 0,25 dans les 6 comparaisons à architecture et T fixés (de +0,3 à +1,3 pt au test).
- **T = 4 fait légèrement mieux que T = 2** dans les 6 comparaisons à architecture et α fixés (de +0,2 à +0,7 pt). L'écart est de l'ordre du bruit d'échantillonnage (voir §7), c'est une tendance, pas une preuve.

**Architecture.** À recette identique (T = 4, α = 0,75) : EfficientNet-B0 84,6 % > MobileNetV3 83,9 % > ResNet-18 78,6 %. Hypothèse : cela suit la qualité du pré-entraînement ImageNet de chaque architecture (environ 77,7 %, 74,0 % et 69,8 % de top-1 ImageNet pour les poids torchvision par défaut). Le ResNet-18 est aussi le plus gros (11,2 M de paramètres contre 4,1 à 4,3 M) sans en tirer profit : il est surdimensionné pour cette tâche.

**Élagage.** Les scores sont stables entre 30 et 70 % de poids supprimés (77,0 ; 78,1 ; 78,6 %). Le ResNet-18 contient donc beaucoup de poids inutiles. Attention, ces modèles sont réentraînés après élagage avec les étiquettes dures ; une partie du résultat vient de ce réentraînement. Le score qui augmente avec le taux d'élagage (+1,6 pt entre 30 et 70 %) est contre-intuitif et nous ne l'expliquons pas ; une seule graine, donc à ne pas sur-interpréter.

**Quantification.** Le gain de taille et de vitesse est réel (45,0 → 11,4 Mo, 58,6 → 31 à 38 ms) et la perte de précision de la quantification statique est faible : 78,6 → 78,3 % (distillé) et 75,2 → 74,9 % (baseline), −0,4 pt dans les deux cas. Le **QAT dépasse même le modèle flottant** (80,4 % contre 78,6 %), mais c'est parce qu'il inclut des époques d'entraînement supplémentaires, pas parce que la quantification aide : la comparaison n'est pas à budget d'entraînement égal. La quantification dynamique ne sert à rien ici : elle ne convertit que la dernière couche linéaire, d'où 44,8 Mo et aucun gain de latence.

**Combiner les méthodes** est utile : la distillation avant quantification fait gagner 3,4 pt en statique (74,9 → 78,3 %) et 1,7 pt en QAT (78,7 → 80,4 %) par rapport à la baseline quantifiée.

**Validation contre test.** Tous les élèves ont un score test supérieur de 3,7 à 4,5 pt à leur score de validation (par exemple 80,7 → 84,6 % pour le modèle retenu). Explication probable : les images de validation viennent du train officiel de Food-101, dont les étiquettes sont volontairement bruitées, alors que le test est nettoyé à la main. Cet écart est systématique et ne change pas le classement des modèles. Il faut seulement ne pas comparer un score de validation à un score de test.

**Où sont les erreurs ?** Le top-5 du modèle retenu est à 96,9 % pour 84,6 % en top-1 : dans 12,3 % des cas, la bonne classe est dans les 5 premières sans être la première. Les erreurs portent donc surtout sur des plats voisins visuellement. Nous n'avons **pas de matrice de confusion par classe** pour ce modèle (seuls les scores globaux sont enregistrés), donc on ne peut pas dire quelles classes se confondent sans relancer l'inférence.

## 7. Limites

- **Une seule graine** (0) : aucune barre d'erreur sur l'entraînement. Sur le seul échantillonnage du test (25 250 images, p ≈ 0,85), l'erreur-type vaut ≈ 0,2 pt. Sur la validation (7 575 images, p ≈ 0,8), elle vaut ≈ 0,5 pt. Les écarts inférieurs à 0,5 pt entre deux configurations (T, α) ne sont donc pas significatifs ; ceux entre baseline et distillation (+1,6 à +3,4 pt) le sont probablement.
- **La sélection est fragile à l'intérieur de la tolérance** : les 5 modèles éligibles sont à moins de 1 pt en validation, soit environ 2 erreurs-types. Le choix de `t4_a0.75` plutôt que `t4_a0.25` tient à 0,2 pt de validation.
- **Le critère de coût (taille) départage surtout les architectures.** Si on minimisait la latence à la place (`--cost latency_ms`), le plus rapide des cinq éligibles, MobileNetV3 `t4_a0.75` (20,6 ms en validation), serait choisi : −8,3 pt de Swin au test au lieu de −7,5, mais 1,7 × plus rapide que le modèle retenu.
- **Latence mesurée sur un seul CPU** (Xeon 2,00 GHz, 1 thread, batch 1). Les classements peuvent changer sur un autre matériel (GPU, ARM, plusieurs threads) ; la quantification x86 n'apporte rien hors x86.
- **Score de Swin non indépendant** : la fiche du modèle ne précise pas sur quelles données il a été sélectionné. Son score test est peut-être optimiste, donc l'écart de 7,5 pt aussi.
- **Balayage partiel** : seulement quatre couples (T, α) ; pas d'EfficientNet quantifié statiquement ni de MobileNetV3 quantifié ; l'élagage n'est testé que sur ResNet-18 ; l'entraînement est de 5 époques, ce qui laisse probablement de la marge aux élèves.
- **Résultats préliminaires (ancien pipeline, `task4_food101.csv`)** : un ResNet-50 affiné (23,7 M de paramètres) à 81,2 % de top-1 test, et un MobileNetV3-small distillé (1,62 M de paramètres, T = 4, poids de distillation 0,5) à 75,1 %. Ils ne sont pas comparables au pipeline Swin (autre professeur, pas de mesure de latence ni de taille) ; ils sont conservés pour mémoire.

## 8. Conclusion

- **Objectif atteint en partie.** Un EfficientNet-B0 distillé depuis Swin (`efficientnet_b0_t4_a0.75`) réduit le nombre de paramètres de 21 ×, la taille de 20,6 × (16,9 Mo) et la latence CPU de 12,8 × (36,2 ms par image, 1 thread), pour **84,6 % de top-1 et 96,9 % de top-5 sur le test**, contre 92,2 % et 98,9 % pour Swin.
- **Mais la perte est de 7,5 points de top-1**, donc l'objectif du README (« moins de 2 points ») n'est atteint par aucun modèle, ni sur la validation ni sur le test. On a tranché pour la règle de sélection sur validation de `report.py`, qui retient ce modèle.
- **Ce qui marche le mieux :** (1) la **distillation**, qui améliore chaque architecture de +1,6 à +3,4 pt sans coût à l'inférence, avec α = 0,75 et T = 4 ; (2) le choix de l'**architecture** (EfficientNet-B0 et MobileNetV3 devant ResNet-18 à score et à taille) ; (3) la **quantification int8 statique ou QAT** pour diviser la taille par 4 avec −0,4 pt (statique).
- **Ce qui marche le moins :** la quantification **dynamique** (aucun gain sur un réseau convolutif) et l'**élagage non structuré** (aucun gain de taille ni de vitesse sans format creux ; il ne profite qu'à la compression gzip).
- **Le modèle est-il utilisable ?** Pour une application qui propose une liste de plats (top-5 à 96,9 %), oui : 36 ms par image sur un seul cœur. Pour une réponse unique (top-1), environ 1 image sur 6,5 est mal classée au test, avec une incertitude d'échantillonnage de ±0,5 pt (intervalle à 95 %, test seul) ; sur d'autres images de plats, la précision attendue est de cet ordre, probablement un peu moins si les photos sont moins propres que celles du jeu de test.
- **Pour aller plus loin :** plusieurs graines, plus d'époques, une matrice de confusion par classe, et la quantification d'EfficientNet-B0 et de MobileNetV3, qui seraient les candidats naturels pour descendre sous les 10 Mo en gardant plus de 84 %.
