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

![Nombre de parcelles par espèce](../../results/task5_class_balance.png)

- **Les classes sont très déséquilibrées** : le pin tordu (48,8 %) et l'épicéa/sapin (36,5 %) font 85 % des parcelles ; le peuplier/saule n'en fait que 0,5 % (1 923 parcelles d'entraînement).
- **Conséquence pour l'évaluation** : un modèle qui répondrait toujours « pin tordu » aurait déjà 48,8 % d'accuracy, et un modèle qui ignore les classes rares peut avoir une très bonne accuracy. On mesurera donc aussi le **F1 macro**, qui donne le même poids à chaque classe.

### 2.2 Distribution des features numériques

![Histogramme de chacune des 10 features numériques](../../results/task5_feature_distributions.png)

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

![Boîtes à moustaches de chaque feature numérique, par espèce](../../results/task5_features_by_class.png)

- **L'altitude sépare nettement les espèces.** Altitudes médianes : krummholz 3 363 m, épicéa/sapin 3 146 m, pin tordu 2 936 m, tremble 2 796 m, douglas 2 428 m, pin ponderosa 2 403 m, peuplier/saule 2 232 m. C'est **cohérent avec l'intuition** : le krummholz (arbres nains déformés par le vent) pousse à la limite supérieure de la forêt, l'épicéa et le sapin en altitude, le pin ponderosa et le douglas sur les pentes basses et sèches. L'altitude devrait être la feature la plus importante des modèles.
- **Le peuplier/saule pousse au bord de l'eau** : sa distance horizontale à l'eau est la plus faible (médiane d'environ 30 m). C'est aussi **cohérent** : ce sont des espèces de berges.
- **Le pin ponderosa et le douglas** sont sur des pentes plus fortes et plus proches des routes, ce qui correspond aux vallées basses.
- **L'orientation et l'ensoleillement** distinguent peu les espèces prises une à une : leurs boîtes se chevauchent largement.

### 2.4 Corrélations entre features numériques

![Matrice de corrélation de Pearson des 10 features numériques](../../results/task5_correlations.png)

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

![Répartition des espèces dans chaque zone naturelle et sur chaque type de sol](../../results/task5_areas_and_soils.png)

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

![Altitude en fonction de la distance à la route, coloré par espèce](../../results/task5_elevation_vs_roads.png)

- Même avec l'altitude, la meilleure feature, les espèces se chevauchent largement : l'épicéa/sapin et le pin tordu occupent la même bande entre 2 750 et 3 250 m.
- **Les frontières entre espèces ne sont pas des droites** : il faut combiner plusieurs features (altitude, zone, sol, distance à l'eau) de façon non linéaire.
- **Ce qu'on peut en attendre pour les modèles** : un modèle linéaire (régression logistique) devrait plafonner nettement plus bas que les arbres et les réseaux de neurones, qui savent découper l'espace en régions de forme quelconque.

### Ce que l'analyse change pour la suite

1. **Mesurer le F1 macro en plus de l'accuracy**, à cause du déséquilibre des classes.
2. **Mettre à l'échelle** les 10 features numériques pour la régression logistique et le réseau de neurones.
3. **Tester l'orientation en sinus et cosinus** pour ces mêmes modèles.
4. **S'attendre à ce que l'altitude, la zone et le sol** soient les features les plus importantes : à comparer avec l'importance mesurée par les arbres.
5. **S'attendre à ce que les modèles non linéaires** (arbres, ensembles, réseau de neurones) fassent nettement mieux que la régression logistique.
