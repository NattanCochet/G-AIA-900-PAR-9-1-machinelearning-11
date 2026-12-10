# Task 5 : Covertype, trouver le meilleur modèle sur des données tabulaires

## 1. Données et découpage

- **Problème** : classification supervisée multiclasse. Prédire l'espèce d'arbre dominante (7 classes) d'une parcelle de 30 m × 30 m d'une forêt du Colorado, à partir de mesures du terrain.
- **Données** : Covertype (UCI), 581 012 parcelles, 54 features, aucune valeur manquante.
  - 10 mesures numériques : altitude, orientation, pente, distances à l'eau, à la route et aux points de départ de feux, ensoleillement à 9 h, midi et 15 h ;
  - 4 colonnes binaires pour la zone naturelle et 40 pour le type de sol (une seule vaut 1 par ligne dans chaque groupe).
- **Découpage** (`learning_dataset.load_splits`) : 70 / 15 / 15 %, stratifié sur la classe, graine fixe (0).

| Jeu | Parcelles | Sert à |
|---|---|---|
| Entraînement | 406 708 | entraîner les modèles |
| Validation | 87 152 | choisir les modèles et les hyperparamètres |
| Test | 87 152 | une seule évaluation finale |

Les proportions des classes sont identiques dans les trois jeux (à 0,001 % près).

## 2. Analyse des données

L'analyse porte **uniquement sur le jeu d'entraînement**, pour que rien de ce qu'on y voit ne biaise le choix des modèles sur la validation ou le test.

```powershell
uv run python -m task5_covertype.analysis
```

### 2.1 Répartition des classes

![Nombre de parcelles par espèce](../../results/task5/task5_class_balance.png)

- **Les classes sont très déséquilibrées** : le pin tordu (48,8 %) et l'épicéa/sapin (36,5 %) font 85 % des parcelles ; le peuplier/saule n'en fait que 0,5 % (1 923 parcelles d'entraînement).
- **Conséquence pour l'évaluation** : un modèle qui répondrait toujours « pin tordu » aurait déjà 48,8 % d'accuracy, et un modèle qui ignore les classes rares peut avoir une très bonne accuracy. On mesurera donc aussi le **F1 macro**, qui donne le même poids à chaque classe.

### 2.2 Distribution des features numériques

![Histogramme de chacune des 10 features numériques](../../results/task5/task5_feature_distributions.png)

| Feature | Min | Médiane | Max | Unité |
|---|---|---|---|---|
| Altitude (`Elevation`) | 1 860 | 2 996 | 3 858 | m |
| Orientation (`Aspect`) | 0 | 127 | 360 | degrés |
| Pente (`Slope`) | 0 | 13 | 66 | degrés |
| Distance horizontale à l'eau | 0 | 218 | 1 397 | m |
| Distance verticale à l'eau | −173 | 30 | 599 | m |
| Distance à la route | 0 | 1 994 | 7 117 | m |
| Ensoleillement 9 h / midi / 15 h | 0 | 218 / 226 / 143 | 254 | indice 0 à 255 |
| Distance aux points de feu | 0 | 1 708 | 7 173 | m |

- **Les échelles sont très différentes** (une pente de quelques dizaines de degrés, des distances de plusieurs milliers de mètres). C'est ce qui justifie la mise à l'échelle (`scale_features`) pour la régression logistique et le réseau de neurones. Les arbres, eux, n'en ont pas besoin : ils comparent chaque feature à un seuil.
- **L'orientation est une variable circulaire** : 0° et 360° désignent la même direction (le nord), mais sont aux deux extrémités de l'échelle. Les parcelles orientées nord à nord-est sont les plus fréquentes. Pour un modèle linéaire ou un réseau de neurones, la remplacer par son sinus et son cosinus serait plus juste.
- **Les distances sont asymétriques** : beaucoup de parcelles proches, une longue traîne de parcelles éloignées.

### 2.3 Features par espèce

![Boîtes à moustaches de chaque feature numérique, par espèce](../../results/task5/task5_features_by_class.png)

- **L'altitude sépare nettement les espèces.** Altitudes médianes : krummholz 3 363 m, épicéa/sapin 3 146 m, pin tordu 2 936 m, tremble 2 796 m, douglas 2 428 m, pin ponderosa 2 403 m, peuplier/saule 2 232 m. C'est **cohérent avec l'intuition** : le krummholz (arbres nains déformés par le vent) pousse à la limite supérieure de la forêt, l'épicéa et le sapin en altitude, le pin ponderosa et le douglas sur les pentes basses et sèches. L'altitude devrait être la feature la plus importante des modèles.
- **Le peuplier/saule pousse au bord de l'eau** : sa distance horizontale à l'eau est la plus faible (médiane d'environ 30 m). C'est aussi **cohérent** : ce sont des espèces de berges.
- **Le pin ponderosa et le douglas** sont sur des pentes plus fortes et plus proches des routes, ce qui correspond aux vallées basses.
- **L'orientation et l'ensoleillement** distinguent peu les espèces prises une à une : leurs boîtes se chevauchent largement.

### 2.4 Corrélations entre features numériques

![Matrice de corrélation de Pearson des 10 features numériques](../../results/task5/task5_correlations.png)

Les corrélations les plus fortes, et si elles sont cohérentes avec l'intuition :

| Paire | Corrélation | Interprétation |
|---|---|---|
| Ensoleillement 9 h / 15 h | −0,78 | ✅ un versant éclairé le matin (soleil à l'est) est à l'ombre l'après-midi (soleil à l'ouest) |
| Orientation / ensoleillement 15 h | +0,65 | ✅ l'orientation croît de l'est (90°) vers l'ouest (270°) : un versant tourné vers l'ouest reçoit le soleil de l'après-midi |
| Distance horizontale / verticale à l'eau | +0,61 | ✅ plus on s'éloigne de l'eau, plus on est en général au-dessus d'elle |
| Ensoleillement midi / 15 h | +0,59 | ✅ deux mesures proches dans la journée |
| Orientation / ensoleillement 9 h | −0,58 | ✅ symétrique de la ligne 2 : un versant tourné vers l'ouest est à l'ombre le matin |
| Pente / ensoleillement midi | −0,53 | ✅ plus la pente est forte, moins le soleil de midi l'éclaire de face |
| Altitude / distance à la route | +0,37 | ✅ les routes passent dans les vallées, plus bas |

- **Toutes ces corrélations ont une explication physique** : l'éclairage dépend de l'orientation et de la pente, et le relief lie les distances entre elles.
- **Aucune paire ne dépasse 0,8 en valeur absolue** : aucune feature n'est redondante au point de devoir être retirée.
- **La corrélation ne mesure que les liens linéaires** : l'altitude n'est presque pas corrélée à l'orientation (0,02), alors que les deux comptent pour l'espèce. Une corrélation faible avec les autres features ne veut pas dire qu'une feature est inutile.

### 2.5 Zones naturelles et types de sol

![Répartition des espèces dans chaque zone naturelle et sur chaque type de sol](../../results/task5/task5_areas_and_soils.png)

- **La zone naturelle est très informative.** La zone 3 (Cache la Poudre, la plus basse : altitude médiane 2 313 m, contre 3 000 à 3 240 m pour les autres) contient 58 % de pin ponderosa, 26 % de douglas et 7 % de peuplier/saule, alors que ces espèces sont quasi absentes des zones 0 et 1. La zone 1 (Neota, la plus haute : 3 240 m) contient 62 % d'épicéa/sapin et 8 % de krummholz. C'est cohérent avec l'altitude : les zones correspondent à des étages de végétation différents.
- **Certains sols désignent presque une seule espèce** : le sol 36 est presque toujours du krummholz, le sol 20 de l'épicéa/sapin, les sols 6 et 27 du pin tordu.
- **Mais 6 types de sol couvrent chacun moins de 0,1 % des parcelles** (sols 6, 7, 14, 24, 35 et 36) : ils aident peu en moyenne, même quand ils sont très typés.

### 2.6 Valeurs aberrantes et valeurs suspectes

| Feature | Parcelles hors de 1,5 × l'écart interquartile |
|---|---|
| Distance verticale à l'eau | 5,4 % |
| Distance aux points de feu | 5,4 % |
| Ensoleillement 9 h | 3,0 % |
| Altitude, pente, distance horizontale à l'eau, ensoleillement midi | 2,3 à 2,7 % |
| Ensoleillement 15 h, distance à la route | 0,1 à 1,4 % |
| Orientation | 0 % |

- **Ces valeurs extrêmes sont plausibles** : ce sont des parcelles très hautes, très pentues ou très éloignées, pas des erreurs de mesure. On les garde. Les arbres y sont peu sensibles, et la mise à l'échelle les conserve sans les écraser.
- **Distance verticale à l'eau négative (9,5 % des parcelles)** : la parcelle est simplement plus basse que le point d'eau le plus proche. C'est plausible.
- **Ensoleillement à 15 h égal à 0 (955 parcelles, isolées dans un pic sur l'histogramme)** : c'est **suspect**. Un versant peut être très sombre l'après-midi, mais pas exactement à 0 pour autant de parcelles. Ce sont probablement des valeurs manquantes codées 0. Elles ne représentent que 0,2 % des parcelles : on les garde, mais on le signale.

### 2.7 Les espèces ne se séparent pas par des lignes droites

![Altitude en fonction de la distance à la route, coloré par espèce](../../results/task5/task5_elevation_vs_roads.png)

- Même avec l'altitude, la meilleure feature, les espèces se chevauchent largement : l'épicéa/sapin et le pin tordu occupent la même bande entre 2 750 et 3 250 m.
- **Les frontières entre espèces ne sont pas des droites** : il faut combiner plusieurs features (altitude, zone, sol, distance à l'eau) de façon non linéaire.
- **Ce qu'on peut en attendre pour les modèles** : un modèle linéaire (régression logistique) devrait plafonner nettement plus bas que les arbres et les réseaux de neurones, qui savent découper l'espace en régions de forme quelconque.

### Ce que l'analyse change pour la suite

1. **Mesurer le F1 macro en plus de l'accuracy**, à cause du déséquilibre des classes.
2. **Mettre à l'échelle** les 10 features numériques pour la régression logistique et le réseau de neurones.
3. **Tester l'orientation en sinus et cosinus** pour ces mêmes modèles.
4. **S'attendre à ce que l'altitude, la zone et le sol** soient les features les plus importantes : à comparer avec l'importance mesurée par les arbres.
5. **S'attendre à ce que les modèles non linéaires** (arbres, ensembles, réseau de neurones) fassent nettement mieux que la régression logistique.

## 3. Modèles de référence

Ce sont les scores que tous les autres modèles devront battre.

### Protocole

- Chaque modèle est entraîné sur le jeu d'entraînement et évalué sur le **jeu de validation** (`task5_covertype/evaluate.py`, la même mesure pour tous les modèles). Le jeu de test n'est pas utilisé.
- Mesures : **accuracy**, **F1 macro** (moyenne du F1 de chaque classe, qui donne le même poids aux 7 espèces), temps d'entraînement, temps de prédiction des 87 152 parcelles de validation, taille du modèle sauvegardé.
- Régression logistique : même budget de 500 itérations pour toutes les variantes, en changeant **une seule chose à la fois**.
- Résultats enregistrés dans `results/task5/task5_covertype.csv` (tag `baselines`).

```powershell
uv run python -m task5_covertype.baselines
```

### Résultats (validation)

| Modèle | Accuracy | F1 macro | Entraînement | Prédiction | Taille |
|---|---|---|---|---|---|
| Classe majoritaire (toujours « pin tordu ») | 0,488 | 0,094 | 0,01 s | < 0,01 s | 0,002 Mo |
| Régression logistique, features brutes | 0,669 | 0,305 | 56 s (n'a pas convergé en 500 itérations) | 0,03 s | 0,005 Mo |
| **Régression logistique, mise à l'échelle** | **0,727** | **0,535** | 23 s (219 itérations) | 0,03 s | 0,005 Mo |
| + orientation en sinus et cosinus | 0,727 | 0,532 | 25 s (233 itérations) | 0,03 s | 0,005 Mo |
| + poids équilibrés des classes | 0,603 | 0,507 | 30 s (291 itérations) | 0,03 s | 0,005 Mo |

Recall par espèce (part des parcelles de chaque espèce correctement reconnues) :

| Espèce | Sans pondération | Poids équilibrés |
|---|---|---|
| Épicéa/sapin | 0,70 | 0,67 |
| Pin tordu | 0,80 | 0,53 |
| Pin ponderosa | 0,80 | 0,56 |
| Peuplier/saule | 0,42 | 0,86 |
| Tremble | **0,01** | **0,80** |
| Douglas | 0,29 | 0,67 |
| Krummholz | 0,58 | 0,89 |

![Matrices de confusion de la régression logistique, sans et avec poids équilibrés](../../results/task5/task5_baselines_confusion.png)

### Ce qu'on peut en conclure

1. **La classe majoritaire montre pourquoi l'accuracy seule est trompeuse** : 48,8 % d'accuracy sans rien apprendre, mais un F1 macro de 0,09, parce qu'elle ne reconnaît qu'une espèce sur sept. C'est le plancher : tout modèle utile doit faire nettement mieux sur les deux mesures.
2. **La mise à l'échelle est indispensable pour la régression logistique** : +5,8 points d'accuracy et +0,23 de F1 macro, et un entraînement 2,4 fois plus rapide (23 s au lieu de 56). Sans elle, les features ont des échelles si différentes (de quelques degrés à 7 000 m) que l'optimisation n'a pas convergé en 500 itérations.
3. **Coder l'orientation en sinus et cosinus ne change rien** (0,727 contre 0,727). C'est cohérent avec l'analyse : l'orientation distingue peu les espèces (section 2.3), donc mieux la coder n'apporte rien à ce modèle.
4. **Les poids équilibrés sont un compromis, pas une amélioration** :
   - les espèces rares sont enfin reconnues : le tremble passe de 1 % à 80 % de recall, le krummholz de 58 % à 89 % ;
   - mais au prix des grandes espèces : le pin tordu tombe de 80 % à 53 %, souvent pris pour du tremble (18 %) ;
   - l'accuracy chute de 12 points (0,727 → 0,603), et même le F1 macro baisse légèrement (0,535 → 0,507) : le modèle prédit maintenant trop souvent les espèces rares, ce qui fait baisser leur précision ;
   - le bon choix dépend donc de l'usage : si rater une espèce rare coûte cher, on préfère les poids équilibrés.
5. **Un modèle linéaire ne suffit pas**. Même la meilleure variante confond massivement des espèces qui partagent les mêmes altitudes : 96 % du tremble est pris pour du pin tordu, 42 % du krummholz pour de l'épicéa/sapin. C'est ce que l'analyse annonçait (section 2.7) : les frontières entre espèces ne sont pas des droites.
6. **Le modèle est très léger et très rapide** : 0,005 Mo, et 0,03 s pour prédire 87 152 parcelles. Il faudra mettre ces chiffres en regard des modèles plus précis.

**Référence retenue pour la suite : la régression logistique avec mise à l'échelle, 0,727 d'accuracy et 0,535 de F1 macro sur la validation.**

## 4. Arbre de décision

Un arbre de décision (CART) découpe les données par une suite de questions simples (« altitude ≤ 3 042 m ? »). Il n'a pas besoin de mise à l'échelle : il compare chaque feature à un seuil, l'unité ne change rien.

```powershell
uv run python -m task5_covertype.tree
```

### Un petit arbre lisible

![Arbre de décision limité à 3 niveaux](../../results/task5/task5_tree_depth3.png)

- **Les deux premiers niveaux ne regardent que l'altitude** (seuils à 2 510, 3 042 et 3 318 m), comme l'analyse le laissait prévoir. Puis viennent la distance à l'eau, un type de sol, l'ensoleillement et une zone naturelle.
- Les règles se lisent directement, par exemple : *au-dessus de 3 318 m et dans la zone 2 (Comanche Peak) → krummholz*.
- **Mais avec 3 niveaux seulement, l'arbre est moins bon que la régression logistique** : 0,681 d'accuracy et 0,427 de F1 macro sur la validation, contre 0,727 et 0,535. Il n'a que 8 feuilles et ne prédit jamais le tremble ni le douglas.

### La profondeur et l'overfitting

![Accuracy d'entraînement et de validation en fonction de la profondeur maximale](../../results/task5/task5_tree_depth_sweep.png)

| Profondeur maximale | 1 | 3 | 8 | 12 | 16 | 20 | 25 | 30 | 40 |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy entraînement | 0,633 | 0,676 | 0,746 | 0,818 | 0,886 | 0,942 | 0,984 | 0,997 | 1,000 |
| Accuracy validation | 0,637 | 0,681 | 0,748 | 0,809 | 0,866 | 0,904 | 0,929 | 0,935 | 0,936 |
| Feuilles | 2 | 8 | 235 | 1 793 | 6 080 | 11 899 | 18 062 | 21 306 | 22 218 |

- **Jusqu'à une profondeur de 8, les deux courbes sont confondues** : l'arbre est trop simple pour apprendre par cœur (*underfitting*).
- **Au-delà, l'écart se creuse** : à la profondeur 40, l'arbre classe parfaitement les parcelles d'entraînement (accuracy de 1,000) mais n'atteint que 0,936 sur la validation. Il a appris par cœur les cas particuliers de l'entraînement : c'est l'**overfitting**.
- **Pourtant, le score de validation ne baisse pas** : il plafonne vers 0,935. Avec 406 708 parcelles d'entraînement, même les découpes les plus fines correspondent encore en partie à de vraies régularités. Sur un petit jeu de données, comme l'exemple Iris du cours, la validation aurait baissé : le pre-pruning y est indispensable. Ici, il sert surtout à **réduire la taille** de l'arbre pour une perte faible : la profondeur 25 garde 0,929 d'accuracy avec 18 % de feuilles en moins.

### Le meilleur arbre (profondeur 40, choisie sur la validation)

| Modèle | Accuracy | F1 macro | Entraînement | Prédiction | Taille |
|---|---|---|---|---|---|
| Arbre, profondeur 3 | 0,681 | 0,427 | 1,1 s | 0,02 s | < 0,01 Mo |
| **Arbre, profondeur 40** | **0,936** | **0,894** | 6,1 s | 0,04 s | 5,3 Mo |
| *Référence : régression logistique* | *0,727* | *0,535* | *23 s* | *0,03 s* | *0,005 Mo* |

Features les plus utilisées par le meilleur arbre (importance, somme = 1) : altitude 0,34, distance à la route 0,15, distance aux points de feu 0,14, distances horizontale et verticale à l'eau 0,06 et 0,04.

### Ce qu'on peut en conclure

1. **Un arbre profond bat largement la référence linéaire** : +21 points d'accuracy et un F1 macro de 0,894 au lieu de 0,535, tout en s'entraînant 4 fois plus vite. C'est la confirmation que les frontières entre espèces ne sont pas des droites (section 2.7).
2. **Le compromis lisibilité / performance est net** : l'arbre de 3 niveaux s'explique sur une slide mais reste sous la régression logistique ; l'arbre performant a 22 218 feuilles et n'est plus lisible par un humain.
3. **L'altitude est la feature la plus importante**, conformément à l'analyse. En revanche, les distances à la route et aux points de feu arrivent devant la zone et le sol, que l'analyse annonçait importants. Une explication probable : ces distances repèrent finement la position de la parcelle dans la forêt, et l'arbre s'en sert comme de coordonnées.
4. **Le prix est la taille** : 5,3 Mo contre 0,005 Mo pour la régression logistique, soit environ 1 000 fois plus.
5. **Un arbre qui apprend par cœur l'entraînement est instable** : changer quelques parcelles changerait beaucoup ses découpes fines. C'est ce que corrigent les forêts aléatoires, qui font voter une centaine d'arbres (section suivante).

## 5. Méthodes d'ensemble

Un arbre seul apprend par cœur l'entraînement (section 4). Une méthode d'ensemble combine beaucoup d'arbres pour corriger ce défaut. Nous en avons testé deux, qui le corrigent de façons opposées :

- **Random forest** : une centaine d'arbres profonds entraînés **en parallèle**. Chacun voit un tirage aléatoire des parcelles et, à chaque découpe, un sous-ensemble des features. Les arbres se trompent chacun à leur manière, et leur **vote** annule une partie de ces erreurs.
- **Gradient boosting (LightGBM)** : de petits arbres (31 feuilles) construits **l'un après l'autre**, chacun corrigeant les erreurs des précédents. Le nombre de tours est choisi par **arrêt anticipé** : on arrête quand l'accuracy de validation ne progresse plus pendant 50 tours.

Comme pour l'arbre, aucune mise à l'échelle : ces méthodes comparent les features à des seuils.

```powershell
uv run python -m task5_covertype.ensemble
```

### Accuracy selon le nombre d'arbres

![Accuracy de validation selon le nombre d'arbres, pour la random forest et LightGBM](../../results/task5/task5_ensemble_curves.png)

| Arbres de la forêt | 1 | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|---|
| Accuracy validation | 0,856 | 0,927 | 0,940 | 0,950 | 0,952 | 0,953 |

- **Un arbre de la forêt, seul, est moins bon que l'arbre de la section 4** (0,856 contre 0,936) : il ne voit qu'un tirage des données et une partie des features à chaque découpe. **Dès 10 arbres, le vote dépasse l'arbre seul**, et le gain s'arrête vers 50 à 100 arbres.
- **LightGBM monte plus lentement mais plus haut** : il dépasse l'arbre seul vers 600 tours et atteint 0,964 au tour 1 912, où l'arrêt anticipé l'a stoppé.

### Un réglage nécessaire : l'instabilité de LightGBM

Avec les réglages par défaut, **l'entraînement de LightGBM divergeait** : l'accuracy de validation chutait brutalement vers le 120e tour et plafonnait à 0,87, et 80 % de l'importance allait à l'ensoleillement de 9 h, ce qui n'a aucun sens.

La cause : pour une espèce presque certaine, la courbure de la perte (le hessien, p(1 − p)) est presque nulle. La valeur d'une feuille, gradient divisé par hessien, explose alors. Le paramètre `min_child_weight` impose une somme minimale de hessien par feuille. Il vaut 0,001 par défaut, nous l'avons passé à 1. Sur 600 tours, l'accuracy passe ainsi de 0,881 à 0,937. C'est le seul réglage modifié.

C'est un point de **robustesse** : un modèle performant peut échouer sans erreur visible. Seule la courbe de validation a montré le problème.

### Résultats (validation)

| Modèle | Accuracy | F1 macro | Entraînement | Prédiction | Taille |
|---|---|---|---|---|---|
| *Régression logistique (référence)* | *0,727* | *0,535* | *23 s* | *0,03 s* | *0,005 Mo* |
| Arbre, profondeur 40 | 0,936 | 0,894 | 6,1 s | 0,04 s | 5,3 Mo |
| Random forest, 100 arbres | 0,953 | 0,920 | 14 s | 0,43 s | 968 Mo |
| **LightGBM, 1 912 tours** | **0,964** | **0,939** | 76 s | 19 s | 44 Mo |

Rappel par espèce (part des parcelles de chaque espèce bien reconnues) :

| Espèce | Épicéa/sapin | Pin tordu | Pin ponderosa | Peuplier/saule | Tremble | Douglas | Krummholz |
|---|---|---|---|---|---|---|---|
| Random forest | 0,94 | 0,97 | 0,96 | 0,83 | 0,76 | 0,90 | 0,94 |
| LightGBM | 0,96 | 0,97 | 0,97 | 0,83 | 0,86 | 0,93 | 0,97 |

Features les plus importantes (importance, somme = 1) :
- random forest : altitude 0,24, distance à la route 0,12, distance aux points de feu 0,11, distances horizontale et verticale à l'eau 0,06 ;
- LightGBM (gain) : altitude 0,43, distance à la route 0,12, distance aux points de feu 0,12, distance horizontale à l'eau 0,06.

### Ce qu'on peut en conclure

1. **Les deux méthodes d'ensemble battent l'arbre seul**, et LightGBM est le meilleur modèle jusqu'ici : 0,964 d'accuracy et 0,939 de F1 macro. Le gain le plus net porte sur les espèces rares : le rappel du tremble passe de 0,76 avec la forêt à 0,86 avec LightGBM.
2. **Les deux corrigent l'arbre de façons opposées**. La forêt fait voter des arbres qui apprennent par cœur, pour en moyenner les erreurs. Le boosting part d'arbres trop simples et les corrige pas à pas.
3. **Le prix est la taille et le temps**. La forêt pèse **968 Mo**, environ 180 fois l'arbre seul : 100 arbres profonds de plus de 20 000 feuilles chacun. LightGBM est 22 fois plus léger (44 Mo) mais 5 fois plus lent à entraîner, et surtout **44 fois plus lent à prédire** (19 s contre 0,43 s), car chaque prédiction parcourt 13 384 arbres (1 912 tours × 7 espèces).
4. **On perd la lisibilité** : on ne peut plus lire 100 arbres profonds, ni 13 384 petits. Il ne reste que les importances, qui confirment l'arbre seul : l'altitude en tête, puis les distances à la route et aux points de feu.
5. **Une réserve** : le nombre de tours de LightGBM a été choisi sur la validation, donc son score de validation est un peu optimiste. Le jeu de test, utilisé une seule fois à la fin, donnera le score définitif.

## 6. Réseau de neurones

Un **MLP** (perceptron multicouche) enchaîne des couches de neurones. Chaque neurone fait une somme pondérée de ses entrées, puis la passe dans une fonction non linéaire (ReLU). C'est le réseau de neurones de base pour des données en tableau.

- **Architecture** : les features en entrée, 2 couches cachées de 256 neurones, 7 sorties (une par espèce), soit environ 82 000 paramètres.
- **Entraînement** : PyTorch sur le GPU, optimiseur Adam (learning rate 0,001), batchs de 1 024 parcelles, perte d'entropie croisée.
- **Arrêt anticipé** : on mesure l'accuracy de validation à chaque époque, on s'arrête après 20 époques sans record et on garde les meilleurs poids.

Le même réseau est entraîné deux fois : sur les **données brutes**, puis avec **mise à l'échelle** des 10 colonnes numériques et l'orientation codée en sin/cos (section 1).

```powershell
uv run python -m task5_covertype.neural_net
```

### L'effet de la mise à l'échelle

![Perte d'entraînement et accuracy de validation par époque, sans et avec mise à l'échelle](../../results/task5/task5_neural_net_curves.png)

- **Contrairement aux arbres, le réseau a besoin de la mise à l'échelle.** Il fait des sommes pondérées : une altitude autour de 3 000 écrase les colonnes binaires qui valent 0 ou 1. Sur les données brutes, la perte de départ est 5 fois plus haute et l'accuracy de validation monte lentement, en dents de scie.
- **Avec la mise à l'échelle, le réseau apprend plus vite et mieux** : il dépasse 0,90 d'accuracy vers la 25e époque, alors que sur les données brutes il lui en faut environ 140. Il finit à 0,934 au lieu de 0,908.

### Un réglage nécessaire : la patience de l'arrêt anticipé

Au premier essai, l'entraînement s'arrêtait après 10 époques sans record. Il s'arrêtait alors vers la 60e époque, à 0,915 d'accuracy avec mise à l'échelle et à 0,888 sur les données brutes, alors que la perte d'entraînement baissait encore. L'accuracy de validation varie beaucoup d'une époque à l'autre : 10 époques sans record ne voulaient pas dire que le réseau avait fini d'apprendre. Avec une patience de 20 époques, il gagne environ 2 points. Comme pour LightGBM, c'est un point de **robustesse** : le résultat d'un réseau de neurones dépend de réglages d'entraînement qu'un arbre n'a pas.

### Résultats (validation)

| Modèle | Accuracy | F1 macro | Entraînement | Prédiction | Taille |
|---|---|---|---|---|---|
| *Régression logistique (référence)* | *0,727* | *0,535* | *23 s* | *0,03 s* | *0,005 Mo* |
| Arbre, profondeur 40 | 0,936 | 0,894 | 6,1 s | 0,04 s | 5,3 Mo |
| Random forest, 100 arbres | 0,953 | 0,920 | 14 s | 0,43 s | 968 Mo |
| LightGBM, 1 912 tours | 0,964 | 0,939 | 76 s | 19 s | 44 Mo |
| MLP, données brutes (180 époques) | 0,908 | 0,870 | 158 s (GPU) | 0,01 s (GPU) | 0,33 Mo |
| **MLP, mise à l'échelle (144 époques)** | **0,934** | **0,906** | 122 s (GPU) | 0,02 s (GPU) | 0,33 Mo |

Rappel par espèce du MLP avec mise à l'échelle : épicéa/sapin 0,92, pin tordu 0,95, pin ponderosa 0,92, peuplier/saule 0,89, tremble 0,83, douglas 0,93, krummholz 0,97.

### Ce qu'on peut en conclure

1. **Le réseau de neurones est bon mais ne bat pas les arbres** : 0,934 d'accuracy, au niveau de l'arbre seul (0,936) et sous la random forest (0,953) et LightGBM (0,964). C'est un résultat connu : sur des données en tableau, les méthodes à base d'arbres restent souvent devant les réseaux de neurones. Ici, les espèces se séparent par des seuils (« altitude > 3 042 m »), ce qu'un arbre fait directement et qu'un réseau doit approcher par des sommes pondérées.
2. **La mise à l'échelle est indispensable pour le réseau** (+2,6 points, et une convergence beaucoup plus rapide), alors qu'elle ne change rien pour un arbre.
3. **C'est de loin le modèle performant le plus léger** : 0,33 Mo, soit environ 130 fois moins que LightGBM et 3 000 fois moins que la random forest. La prédiction est aussi très rapide.
4. **Les temps ne sont pas comparables** : le réseau tourne sur le GPU, les autres modèles sur le processeur. Sur le processeur seul, l'entraînement serait nettement plus long.
5. **Le réseau n'est pas interprétable** : 82 000 poids sans signification directe, et pas d'importance des features simple à lire, contrairement aux arbres.
6. **Une réserve** : comme pour LightGBM, le nombre d'époques a été choisi sur la validation, donc le score de validation est un peu optimiste. Le jeu de test donnera le score définitif. Une décroissance du learning rate ou un réseau plus large gagnerait sans doute encore un peu, mais nous avons gardé un réseau simple.

## 7. Comparaison des modèles

Le sujet demande de comparer les modèles selon cinq critères : le score, le temps d'entraînement, l'interprétabilité, la robustesse et la taille. Tout est mesuré sur la **validation** : le jeu de test reste fermé jusqu'à l'évaluation finale.

```powershell
uv run python -m task5_covertype.compare
```

### Robustesse : 5 seeds par modèle

Jusqu'ici, chaque modèle n'avait été entraîné qu'une fois, avec la seed 0. Les 4 modèles qui comportent une part d'aléatoire (l'arbre, la random forest, LightGBM et le MLP) ont été réentraînés avec **5 seeds** (0 à 4), sur le même découpage : seule la part aléatoire du modèle change.

![Accuracy de validation de chaque seed, pour les 4 modèles aléatoires](../../results/task5/task5_comparison_seeds.png)

| Modèle | Accuracy min | Accuracy max | Écart-type |
|---|---|---|---|
| Arbre, profondeur 40 | 0,936 | 0,937 | 0,0003 |
| Random forest | 0,953 | 0,953 | 0,0002 |
| LightGBM | 0,964 | 0,965 | 0,0005 |
| MLP | 0,926 | 0,940 | 0,0057 |

- **Les modèles à base d'arbres sont très stables** : leur accuracy varie de moins d'un millième d'une seed à l'autre. L'écart entre l'arbre, la forêt et LightGBM (1 à 3 points) est donc bien réel, et pas un effet du hasard.
- **Le MLP est 10 à 30 fois moins stable** : selon la seed, son accuracy va de 0,926 à 0,940, soit 1,4 point d'écart, et sa meilleure époque va de la 75e à la 170e. Son classement face à l'arbre seul dépend donc de la seed : on peut seulement dire qu'ils sont au même niveau. Il dépend des poids de départ, de l'ordre des batchs et de l'arrêt anticipé.

### Tableau récapitulatif (validation)

Pour les 4 modèles aléatoires, les scores et les temps sont des moyennes sur les 5 seeds.

| Modèle | Accuracy | F1 macro | Entraînement | Prédiction | Taille | Interprétabilité |
|---|---|---|---|---|---|---|
| Classe majoritaire | 0,488 | 0,094 | 0,01 s | < 0,01 s | 0,002 Mo | sans objet : prédit toujours la même espèce |
| Régression logistique | 0,727 | 0,535 | 23 s | 0,03 s | 0,005 Mo | forte : un poids par feature et par espèce |
| Arbre, 3 niveaux | 0,681 | 0,427 | 1,1 s | 0,02 s | 0,004 Mo | forte : 8 règles lisibles sur une slide |
| Arbre, profondeur 40 | 0,936 ± 0,0003 | 0,895 | 6,0 s | 0,04 s | 5,3 Mo | moyenne : chaque décision se suit, mais 22 218 feuilles |
| Random forest, 100 arbres | 0,953 ± 0,0002 | 0,920 | 13 s | 0,45 s | 965 Mo | moyenne : importances des features seulement |
| **LightGBM, 1 912 tours** | **0,964 ± 0,0005** | **0,939** | 70 s | 17 s | 44 Mo | moyenne : importances des features seulement |
| MLP, mise à l'échelle | 0,931 ± 0,0057 | 0,905 | 98 s (GPU) | 0,01 s (GPU) | 0,33 Mo | faible : 82 000 poids sans signification directe |

### Les compromis

![Accuracy de validation selon la taille du modèle et selon le temps d'entraînement](../../results/task5/task5_comparison_tradeoffs.png)

- **Score et taille** : le MLP est le seul modèle performant en dessous de 1 Mo. Au-delà de 0,93 d'accuracy, chaque gain coûte beaucoup de taille : passer de l'arbre (0,936, 5 Mo) à la random forest (0,953) multiplie la taille par 180.
- **Score et temps** : tous les modèles performants s'entraînent en moins de 2 minutes. Le vrai écart est **à la prédiction** : LightGBM met 17 s pour 87 152 parcelles, contre 0,45 s pour la forêt et 0,04 s pour l'arbre. Les temps du MLP, mesurés sur GPU, ne sont pas directement comparables.
- **Score et interprétabilité** : les seuls modèles vraiment lisibles (le petit arbre et la régression logistique) plafonnent sous 0,73. Tout modèle au-dessus de 0,93 n'est plus lisible directement.

### Quel modèle choisir ?

Aucun modèle ne gagne sur tous les critères. Le choix dépend du besoin :

| Besoin | Modèle | Pourquoi |
|---|---|---|
| Le meilleur score | **LightGBM** | 0,964 d'accuracy et 0,939 de F1 macro, le meilleur sur les espèces rares, et stable |
| Un modèle léger ou rapide à prédire | **MLP** | 0,33 Mo, prédiction quasi instantanée, mais moins stable et besoin de mise à l'échelle |
| Un modèle fiable sans réglage | **Random forest** | 0,953 du premier coup, très stable, mais près de 1 Go |
| Un modèle explicable | **Arbre de 3 niveaux** | des règles qu'un forestier peut vérifier, mais 0,68 d'accuracy |

Pour prédire l'espèce dominante, **nous retenons LightGBM** : c'est le meilleur score, l'écart avec les autres est bien plus grand que la variation entre seeds, et sa taille (44 Mo) reste raisonnable. Son défaut principal, la lenteur de prédiction, ne gêne pas ici : il s'agit de classer des parcelles, pas de répondre en temps réel.

## 8. Évaluation finale sur le test

Tous les réglages ont été choisis sur la validation : la profondeur de l'arbre, le nombre d'arbres, le nombre de tours de LightGBM, l'époque du MLP, et le choix de LightGBM lui-même. Un score sur des données qui ont servi à choisir est un peu optimiste. Le jeu de test (87 152 parcelles, 15 %) n'avait jamais été utilisé : il donne **une estimation honnête** du score sur de nouvelles parcelles.

Protocole :
- **tout est figé avant d'ouvrir le test** : les 7 modèles gardent leurs réglages, avec la seed 0 ;
- chaque modèle est entraîné sur le train, puis **évalué une seule fois** sur le test. Le MLP utilise toujours la validation pour son arrêt anticipé, jamais le test ;
- **rien ne change ensuite** : le choix de LightGBM (section 7) ne dépend pas du test. Le script refuse de se relancer si des résultats de test sont déjà enregistrés.

```powershell
uv run python -m task5_covertype.final_test
```

### Validation et test

| Modèle | Accuracy validation | Accuracy test | Écart | F1 macro validation | F1 macro test | Écart |
|---|---|---|---|---|---|---|
| Classe majoritaire | 0,488 | 0,488 | 0,000 | 0,094 | 0,094 | 0,000 |
| Régression logistique | 0,727 | 0,722 | −0,005 | 0,535 | 0,527 | −0,008 |
| Arbre, 3 niveaux | 0,681 | 0,676 | −0,005 | 0,427 | 0,422 | −0,005 |
| Arbre, profondeur 40 | 0,936 | 0,936 | 0,000 | 0,894 | 0,896 | +0,002 |
| Random forest, 100 arbres | 0,953 | 0,951 | −0,002 | 0,920 | 0,919 | −0,001 |
| **LightGBM, 1 912 tours** | **0,964** | **0,963** | −0,002 | **0,939** | **0,940** | +0,002 |
| MLP, mise à l'échelle | 0,934 | 0,932 | −0,002 | 0,906 | 0,905 | −0,001 |

- **Les scores de test sont très proches de la validation** : tous les écarts sont inférieurs à 1 point. Il n'y a ni fuite de données, ni overfitting de la validation.
- **Le classement ne change pas** : LightGBM, puis la random forest, puis l'arbre profond et le MLP.
- **Les petits écarts sont du bruit de tirage.** La régression logistique et le petit arbre, qui n'ont presque rien choisi sur la validation, perdent pourtant 0,5 point, plus que LightGBM (0,2 point). L'optimisme lié au choix des réglages est donc trop faible pour se voir ici : avec 87 000 parcelles par jeu, l'écart attendu entre deux tirages est déjà de quelques millièmes.

### Le modèle retenu : LightGBM

**Score final sur le test : 0,963 d'accuracy et 0,940 de F1 macro.**

![Matrice de confusion de LightGBM sur le test](../../results/task5/task5_test_confusion.png)

Rappel par espèce sur le test : épicéa/sapin 0,954, pin tordu 0,975, pin ponderosa 0,964, peuplier/saule 0,879, tremble 0,864, douglas 0,940, krummholz 0,966.

Les erreurs qui restent sont celles que l'analyse laissait prévoir (section 2) : elles concernent des espèces qui vivent aux mêmes altitudes.
- **Le tremble est pris pour du pin tordu dans 11 % des cas.** C'est l'erreur la plus fréquente : le tremble est rare (1,6 % des parcelles) et pousse dans la même tranche d'altitude que le pin tordu, l'espèce la plus courante.
- **Le peuplier/saule est confondu avec le pin ponderosa (8 %) et le douglas (4 %)**, les trois espèces des basses altitudes.
- **L'épicéa/sapin et le pin tordu se confondent un peu (4 % et 2 %)** : ce sont les deux espèces majoritaires et elles se chevauchent en altitude.
- **Le krummholz, à la limite des arbres, n'est confondu qu'avec l'épicéa/sapin (3 %)**, son voisin juste en dessous.

### Conclusion de la tâche

- **Une méthode d'ensemble (LightGBM) prédit l'espèce dominante d'une parcelle avec 96,3 % de réussite sur des parcelles jamais vues**, contre 72 % pour la régression logistique et 49 % pour la classe majoritaire.
- **Les espèces rares restent les plus difficiles** : 86 à 88 % de rappel pour le tremble et le peuplier/saule.
- **Les autres modèles restent utiles selon le besoin** (section 7) : le MLP pour un modèle très léger, la random forest pour un bon score sans réglage, et le petit arbre pour expliquer.
