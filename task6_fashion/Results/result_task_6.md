# Task 6 : Clustering sur Fashion-MNIST

Tous les chiffres viennent de `results/task6/task6_fashion.csv` et `results/task6/task6_silhouette_vs_k.json` (générés par `uv run python -m task6_fashion.cluster`). Aucun calcul n'a été relancé pour écrire ce document. Les concepts et le détail du code sont dans [task6_explication.md](../task6_explication.md).

## 1. Objectif, entrées, sorties

- **Problème** : apprentissage **non supervisé**. On partitionne des images en K = 10 groupes (*clusters*) sans utiliser les étiquettes pour ajuster les modèles ; les étiquettes ne servent qu'après coup à mesurer si les groupes retrouvent les classes.
- **Données** : Fashion-MNIST, 70 000 images en niveaux de gris de 28 × 28 pixels, soit **784 features** (intensités entre 0 et 1), 10 classes de vêtements (T-shirt/top, Pantalon, Pull, Robe, Manteau, Sandale, Chemise, Basket, Sac, Bottine), réparties à parts égales.
- **Entrée des algorithmes** : selon le pipeline, les 784 pixels, ou une représentation réduite (PCA, UMAP, autoencodeur).
- **Sortie** : un numéro de cluster par image (0 à 9). Les numéros sont arbitraires.

| Jeu | Images | Usage |
|---|---|---|
| Entraînement | 60 000 | ajustement de la PCA, d'UMAP, de l'autoencodeur, de K-Means et du mélange gaussien |
| Test | 10 000 | scores hors échantillon (clusters prédits par le pipeline ajusté sur l'entraînement) |
| Test, ajusté dessus (`test_fit`) | 10 000 | Ward et HDBSCAN n'ont pas de `predict` : ils sont ajustés directement sur les 10 000 images de test |

Les scores `test_fit` ne sont donc **pas hors échantillon** et ne se comparent pas strictement aux scores `test`.

## 2. Méthodes et scores

- **Représentations** : pixels bruts, PCA (2, 10 et 50 composantes), UMAP à 10 dimensions (métrique euclidienne et cosinus, `n_neighbors = 15`, `min_dist = 0`), autoencodeur convolutionnel (latent de 32 dimensions, 15 époques).
- **Algorithmes** : K-Means (10 initialisations), mélange gaussien à covariance pleine (GMM), Ward (hiérarchique), HDBSCAN (`min_cluster_size = 50`, pas de K à fixer).
- **ARI** (*Adjusted Rand Index*) : compare les paires d'images regroupées ou séparées par les clusters et par les classes, corrigé du hasard ; 0 = hasard, 1 = parfait.
- **NMI** (*Normalized Mutual Information*) : information partagée entre clusters et classes, entre 0 et 1.
- **Silhouette** : mesure **non supervisée**, entre −1 et 1, calculée dans l'espace où on a clusterisé, sur 10 000 points. Elle ne se compare donc **pas** d'un espace à l'autre (voir §4.3).
- La durée inclut le calcul de la représentation (par exemple l'entraînement de l'autoencodeur).
- Tous les scores ci-dessous sont des scores de **train**, de **test** ou de **test_fit**, comme indiqué. Une seule graine (0).

| Méthode | Split | ARI | NMI | Silhouette | Durée (s) |
|---|---|---|---|---|---|
| `kmeans_raw` (pixels) | train | 0,347 | 0,511 | 0,154 | 13,9 |
| `kmeans_raw` (pixels) | test | 0,348 | 0,512 | 0,155 | 13,9 |
| `kmeans_pca2` | train | 0,264 | 0,419 | 0,395 | 0,5 |
| `kmeans_pca2` | test | 0,256 | 0,411 | 0,396 | 0,5 |
| `kmeans_pca10` | train | 0,346 | 0,509 | 0,293 | 0,5 |
| `kmeans_pca10` | test | 0,348 | 0,511 | 0,293 | 0,5 |
| `kmeans_pca50` | train | 0,347 | 0,511 | 0,201 | 0,8 |
| `kmeans_pca50` | test | 0,348 | 0,512 | 0,202 | 0,8 |
| `gmm_pca10` | train | 0,406 | 0,576 | 0,141 | 5,4 |
| `gmm_pca10` | test | 0,402 | 0,576 | 0,149 | 5,4 |
| `ward_pca50` | test_fit | 0,438 | 0,603 | 0,167 | 3,5 |
| `kmeans_umap10_euclidean` | train | 0,451 | 0,652 | 0,560 | 54,7 |
| `kmeans_umap10_euclidean` | test | 0,441 | 0,644 | 0,561 | 54,7 |
| `gmm_umap10_euclidean` | train | 0,513 | 0,648 | 0,524 | 56,3 |
| `gmm_umap10_euclidean` | test | **0,504** | 0,638 | 0,518 | 56,3 |
| `hdbscan_umap10_euclidean` | test_fit | 0,279 | 0,599 | 0,603 | 55,8 |
| `ward_umap10_euclidean` | test_fit | 0,439 | 0,639 | 0,551 | 57,0 |
| `kmeans_umap10_cosine` | train | 0,465 | 0,665 | 0,634 | 39,7 |
| `kmeans_umap10_cosine` | test | 0,453 | **0,657** | 0,634 | 39,7 |
| `gmm_umap10_cosine` | train | 0,469 | 0,663 | 0,609 | 40,3 |
| `gmm_umap10_cosine` | test | 0,461 | **0,657** | 0,609 | 40,3 |
| `hdbscan_umap10_cosine` | test_fit | 0,286 | 0,610 | 0,561 | 40,7 |
| `ward_umap10_cosine` | test_fit | 0,451 | **0,657** | 0,633 | 41,9 |
| `kmeans_ae` | train | 0,391 | 0,577 | 0,249 | 577,5 |
| `kmeans_ae` | test | 0,388 | 0,571 | 0,246 | 577,5 |
| `gmm_ae` | train | 0,437 | 0,615 | 0,172 | 584,4 |
| `gmm_ae` | test | 0,431 | 0,611 | 0,173 | 584,4 |

Meilleurs scores hors échantillon (test) : **ARI 0,504** pour GMM sur UMAP euclidien ; **NMI 0,657** pour K-Means et GMM sur UMAP cosinus (et Ward, en `test_fit`).

## 3. Figures commentées

### 3.1 Choix de K sans les étiquettes

![Silhouette en fonction du nombre de clusters](../../results/task6/task6_silhouette_vs_k.png)

Axes : nombre de clusters K en abscisse, silhouette (sans unité) en ordonnée ; K-Means sur l'UMAP-10 euclidien d'entraînement, K de 2 à 15.

- Le maximum est à **K = 5 (silhouette 0,658)**, puis 0,620 pour K = 6 et 0,616 pour K = 4. **K = 10 donne 0,560**, nettement plus bas.
- Le critère non supervisé ne retrouve donc pas les 10 classes : les données ont une structure naturelle à environ 5 grands groupes (voir §3.2). Le K = 10 des expériences vient du nombre de classes connu, pas de ce critère.

### 3.2 Les vraies classes dans l'espace UMAP-2D

![UMAP 2D du jeu de test, colorié par vraie classe](../../results/task6/task6_umap_true_labels.png)

Axes : deux dimensions UMAP (sans unité), calculées sur le test, uniquement pour la visualisation (`min_dist = 0,1`) ; elles diffèrent de l'UMAP-10 utilisé pour clusteriser.

- Trois ensembles bien séparés : les **chaussures** (Sandale, Basket, Bottine) en bas à droite, les **pantalons** en bas à gauche (très compacts), et les **hauts** en haut à gauche. Les **sacs** forment une branche séparée vers la droite, reliée par un pont à la zone des pulls.
- À l'intérieur des groupes, les classes se **chevauchent** : Pull, Manteau et Chemise sont complètement mélangés ; T-shirt et Robe se touchent ; Sandale, Basket et Bottine forment un continuum plutôt que trois blocs.

### 3.3 Les clusters K-Means dans le même espace

![UMAP 2D du jeu de test, colorié par cluster K-Means](../../results/task6/task6_umap_kmeans_clusters.png)

Mêmes axes, clusters prédits par K-Means sur l'UMAP-10 euclidien.

- Les structures nettes sont retrouvées : les pantalons forment un cluster à eux (2), les sacs deux clusters (3 et 9).
- **Les chaussures sont découpées en trois clusters (1, 5, 8)** le long du continuum, alors que Pull, Manteau et Chemise sont **fusionnés dans un seul grand cluster (6)**. K-Means impose des groupes compacts de taille comparable, il « dépense » donc ses 10 clusters en tranchant les zones étendues plutôt qu'en séparant les classes qui se recouvrent.

### 3.4 Matrice de contingence classes × clusters

![Fraction de chaque vraie classe dans chaque cluster](../../results/task6/task6_confusion_umap_kmeans.png)

Axes : cluster (0 à 9) en abscisse, vraie classe en ordonnée ; chaque ligne somme à 1. Les valeurs ci-dessous sont lues sur la figure (précision d'environ ±0,05).

| Classe | Cluster principal (part) | Autres clusters |
|---|---|---|
| Pantalon | 2 (≈ 0,95) | — |
| Pull | 6 (≈ 0,95) | — |
| Manteau | 6 (≈ 0,8) | 0 (≈ 0,15) |
| Chemise | 6 (≈ 0,6) | 4, 7 (≈ 0,15 chacun) |
| T-shirt | 4 (≈ 0,7) | 7 (≈ 0,15) |
| Robe | 7 (≈ 0,65) | 0 (≈ 0,25) |
| Basket | 5 (≈ 0,75) | 1 (≈ 0,2) |
| Sandale | 5 (≈ 0,4) | 8 (≈ 0,25), 1 (≈ 0,15) |
| Bottine | 8 (≈ 0,6) | 1 (≈ 0,3) |
| Sac | 9 (≈ 0,45) | 3 (≈ 0,35), 6 (≈ 0,1) |

- **Bien retrouvées** : Pantalon (cluster 2 quasi exclusif) et Pull (≈ 95 % dans le cluster 6, mais ce cluster contient aussi Manteau et Chemise).
- **Confusion principale : Pull, Manteau et Chemise** se retrouvent ensemble dans le cluster 6. La Chemise est la classe la moins bien identifiée : aucune part supérieure à 0,6 et aucun cluster qui lui soit propre.
- **Autres mélanges** : T-shirt/Robe (clusters 4, 7, 0), et les trois types de chaussures entre les clusters 1, 5 et 8 (Sandale est la plus dispersée).
- **Les sacs** sont répartis en deux clusters (≈ 0,45 et ≈ 0,35), un sac n'ayant pas une forme unique.

## 4. Interprétation

### 4.1 Pourquoi tel pipeline marche mieux

Comparaisons sur le test (hors échantillon), K-Means sauf indication :

| Changement | ARI | NMI |
|---|---|---|
| Pixels bruts | 0,348 | 0,512 |
| PCA 50 ou 10 composantes (≈ pixels) | 0,348 | 0,512 / 0,511 |
| PCA 2 composantes | 0,256 | 0,411 |
| Autoencodeur 32-d | 0,388 | 0,571 |
| UMAP-10 euclidien | 0,441 | 0,644 |
| UMAP-10 cosinus | 0,453 | 0,657 |

- **La PCA n'améliore pas la qualité, elle accélère.** PCA-50 et PCA-10 donnent les mêmes scores que les pixels (ARI 0,348), car la distance euclidienne est presque préservée, mais K-Means passe de 13,9 s à 0,5 s (PCA-10) : environ 26 × plus rapide. Avec 2 composantes seulement, on perd trop d'information (ARI 0,256).
- **UMAP est la représentation qui aide le plus** : +0,09 à +0,11 d'ARI et +0,13 à +0,15 de NMI par rapport aux pixels. Il conserve les voisinages locaux (un pantalon reste proche des pantalons), alors que dans l'espace à 784 dimensions les distances euclidiennes entre images sont peu discriminantes. Hypothèse non testée : `min_dist = 0` produit des blocs compacts, ce qui convient bien à K-Means.
- **L'autoencodeur apporte peu pour son coût** : +0,04 d'ARI et +0,06 de NMI par rapport aux pixels, mais pour **577 s** contre 40 à 55 s pour UMAP. Il est entraîné à reconstruire, pas à séparer les classes ; on n'a aucune raison que son espace soit favorable au clustering.
- **GMM > K-Means sur la plupart des représentations** : PCA-10 (ARI 0,402 contre 0,348), autoencodeur (0,431 contre 0,388), UMAP euclidien (0,504 contre 0,441). Sur UMAP cosinus, les deux sont à égalité (NMI 0,657 des deux côtés). La covariance pleine laisse des clusters elliptiques, ce que K-Means (clusters sphériques) ne sait pas faire.
- **Cosinus contre euclidien** : le cosinus donne un meilleur NMI (0,657 contre 0,644 pour K-Means ; 0,657 contre 0,638 pour GMM) et est plus rapide (40 s contre 55 s), mais l'ARI du GMM est meilleur en euclidien (0,504 contre 0,461). Le cosinus compare la forme indépendamment de la luminosité globale de l'image, ce qui peut aider, mais l'avantage est faible et dépend de l'indicateur.
- **Ward contre K-Means** : sur UMAP, ils sont équivalents (ARI 0,439 à 0,451). Sur PCA-50, Ward est très supérieur (ARI 0,438 contre 0,348) : les deux minimisent la même inertie intra-cluster, mais pas par le même chemin d'optimisation, et Ward aboutit à une partition plus proche des classes. Réserve : Ward est ajusté sur le test (`test_fit`) alors que K-Means l'est sur l'entraînement. Nous n'avons pas comparé l'inertie des deux solutions.
- **HDBSCAN** : NMI correct (0,599 et 0,610) mais **ARI faible (0,279 et 0,286)**. Le nombre de clusters et de points de bruit n'est pas enregistré, donc on ne peut pas dire pourquoi. L'hypothèse la plus plausible, d'après la figure 3.2, est que HDBSCAN isole les trois grands ensembles denses (chaussures, pantalons, hauts) et fusionne les classes qui se recouvrent ; à vérifier.

### 4.2 Généralisation

L'écart entre train et test est faible : au plus 0,012 d'ARI (UMAP cosinus K-Means : 0,465 → 0,453 ; GMM euclidien : 0,513 → 0,504). Le test est le plus souvent un peu en dessous du train ; seuls `kmeans_raw`, `kmeans_pca10` et `kmeans_pca50` ont un ARI test légèrement supérieur au train (de 0,001 à 0,002). Les pipelines ajustés sur 60 000 images s'appliquent à 10 000 images nouvelles avec peu de perte ; la petite baisse vient probablement du `transform` d'UMAP sur des points hors entraînement.

### 4.3 Limites des scores

- **La silhouette n'est pas comparable d'un espace à l'autre.** Les UMAP ont des silhouettes de 0,52 à 0,63, les pixels bruts 0,155, mais cela reflète des blocs plus compacts, pas une meilleure correspondance avec les classes : PCA-2 a une silhouette de 0,396 (supérieure à celle de PCA-50 : 0,202) alors que son ARI est le plus bas (0,256). C'est pourquoi on classe les pipelines sur NMI et ARI.
- **NMI et ARI ne disent pas la même chose** : le NMI est plus indulgent (0,66 contre 0,45 pour les mêmes clusters). L'ARI sanctionne davantage la fusion et le découpage de classes.
- **HDBSCAN** : les points de bruit sont exclus de la silhouette mais comptés dans NMI et ARI, donc la silhouette de HDBSCAN n'est pas comparable à celle des autres.
- **Une seule graine**, pas d'intervalle de confiance ; UMAP reste partiellement aléatoire au `transform`. Les écarts de l'ordre de 0,01 d'ARI (par exemple Ward contre K-Means sur UMAP) ne sont pas significatifs.
- **Le meilleur pipeline est choisi en regardant les scores de test**, avec les étiquettes du test : ce classement est descriptif, pas un test indépendant.
- **Hyperparamètres non réglés** : `n_neighbors`, `min_dist`, 10 dimensions UMAP, taille du latent de l'autoencodeur (32), `min_cluster_size` (50) sont fixés une fois.

## 5. Conclusion

- **Le clustering retrouve la grande structure, pas les 10 classes.** Le meilleur pipeline atteint **ARI 0,504 et NMI 0,638** (GMM sur UMAP euclidien, test), ou NMI 0,657 (UMAP cosinus), contre ARI 0,348 et NMI 0,512 pour K-Means sur les pixels (test). Cela reste loin d'un ARI de 1 : l'accord avec les classes n'est que partiel.
- **Ce qui est bien séparé** : pantalons, chaussures (en tant que groupe), sacs, et les hauts en tant que groupe. **Ce qui est confondu** : Pull, Manteau et Chemise (un seul cluster), T-shirt et Robe, et les trois types de chaussures entre eux. Le critère silhouette, qui n'utilise pas les étiquettes, indique d'ailleurs environ 5 groupes naturels (K = 5), pas 10.
- **Ce qui marche le mieux** : UMAP comme réduction de dimension (≈ +0,10 d'ARI par rapport aux pixels), GMM plutôt que K-Means, et K-Means, GMM ou Ward sur UMAP cosinus pour le NMI. **Ce qui marche le moins** : PCA-2, HDBSCAN (ARI < 0,3 ici) ; l'autoencodeur est trop coûteux (577 s) pour un gain modeste ; la PCA ne sert qu'à accélérer.
- **Le résultat est-il utilisable ?** Pour **explorer** le jeu ou regrouper grossièrement (chaussures / pantalons / sacs / hauts), oui. Pour **étiqueter** les 10 classes automatiquement, non : les classes de hauts sont indiscernables pour ces méthodes. Sur de nouvelles images, on peut s'attendre à des scores proches de ceux du test (ARI ≈ 0,44 à 0,50, NMI ≈ 0,64 à 0,66 pour K-Means ou GMM sur UMAP), l'écart entre train et test n'excédant pas 0,012 d'ARI. Si l'on a des étiquettes, un classifieur supervisé est plus approprié.
- **Pour aller plus loin** : plusieurs graines, régler `n_neighbors` et `min_dist`, journaliser le nombre de clusters de HDBSCAN et la part de bruit, calculer une pureté par cluster et une accuracy après appariement cluster-classe, et essayer un autoencodeur ou un encodeur auto-supervisé entraîné pour séparer les classes.
