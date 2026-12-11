# ADR 0007 — Feature engineering v2 et traitement des valeurs manquantes

**Statut :** accepté

## Contexte
La version 1 du modèle (44 features) atteint une ROC-AUC de 0,69 sur le test. Le jeu de test
(juin–août 2018) a déjà été consulté pendant le développement de la v1 (ADR 0004) : toute
nouvelle décision doit donc se prendre **uniquement en validation croisée**, et le test n'est
évalué qu'une fois, à la fin.

## Ce qui a été essayé
Six features candidates, toutes point-in-time et calculées en SQL dans `ml_order_features` :

| Groupe | Colonnes | Modèle SQL |
|---|---|---|
| marge vs vendeur | `promise_slack_vs_seller_days` | `int_pit__seller_history` (déjà existant) |
| fenêtre transporteur | `carrier_window_days`, `dispatch_slack_days` | `ml_order_features` |
| vendeur récent | `seller_late_rate_60d` | `int_pit__seller_recent` (nouveau, fenêtre glissante 60 j) |
| catégorie | `category_late_rate_prior`, `promise_slack_vs_category_days` | `int_pit__category_history` (nouveau, macro `pit_outcome_history`) |

Et une alternative au traitement natif des NULL par LightGBM : imputation par la médiane du
train + une colonne indicatrice par feature incomplète.

Protocole (`scripts/experiment_features.py`, `scripts/experiment_combos.py`) : configuration
LightGBM figée (`lgbm_09` de la v1), 8 plis mensuels sur labels mûris, écarts appariés au
modèle de référence. **Règle fixée avant les essais** : retenir l'ensemble au plus fort lift
de PR-AUC moyen, sans baisse de ROC-AUC moyenne.

## Résultats (validation croisée)

| Ensemble | Lift PR-AUC | Δ lift (ES) | ROC-AUC | Plis gagnés |
|---|---|---|---|---|
| v1 (référence) | 2,163 | — | 0,6920 | — |
| + marge vs vendeur | **2,194** | +0,031 (0,010) | 0,6942 | 7 / 8 |
| + catégorie | 2,180 | +0,017 (0,007) | 0,6934 | 6 / 8 |
| + fenêtre transporteur | 2,177 | +0,014 (0,010) | 0,6948 | 5 / 8 |
| + vendeur récent 60 j | 2,164 | +0,001 (0,010) | 0,6907 | 4 / 8 |
| + les six | 2,171 | +0,007 (0,014) | 0,6932 | 5 / 8 |
| NaN imputés (v1) | 2,189 | +0,026 (0,013) | 0,6914 | 5 / 8 |

Les combinaisons de groupes (marge + catégorie, marge + fenêtre, les trois) font moins bien que
la marge seule. Détail : `reports/feature_experiments.csv`, `reports/feature_combos.csv`.

## Décision
* **Ajouter `promise_slack_vs_seller_days`** (contrainte monotone décroissante) : seule feature
  dont le gain dépasse 3 erreurs standard. `NUMERIC_FEATURES_V2` dans `features.py`.
* Les cinq autres colonnes restent dans la table (contrat dbt, tests), listées dans
  `CANDIDATE_FEATURES_V2`, mais ne sont pas données au modèle.
* **Garder le traitement natif des NULL** par LightGBM : l'imputation gagne un peu de lift
  (≈ 2 ES) mais pas de ROC-AUC, et ajoute des colonnes. Les NULL signifient « pas encore
  d'historique » (vendeur, trajet ou région sans livraison connue) : c'est une information.

## Correctif d'infrastructure trouvé au passage
Le conteneur PostgreSQL a reçu `shm_size: 1gb` : avec les 64 Mo par défaut de Docker, les
requêtes parallèles de `fct_orders` échouaient (« could not resize shared memory segment »).

Second correctif : `_champion_score` (`train.py`) passait le jeu de test au champion avec la
liste de features *courante*. Après l'ajout d'une feature, l'ancien champion (44 colonnes)
plantait (« number of features in data (45) is not the same as it was in training data (44) »).
Il reçoit désormais exactement les colonnes vues à son entraînement.

## Résultat sur le test (évalué une fois, après la décision)
| Modèle | PR-AUC [IC 95 %] | ROC-AUC [IC 95 %] | Précision / rappel top 10 % |
|---|---|---|---|
| Logistique | 0,077 | 0,656 | 9,2 % / 20,1 % |
| LightGBM v1 (reproduit à l'identique) | 0,097 [0,083 ; 0,113] | 0,693 [0,671 ; 0,714] | 10,7 % / 23,3 % |
| LightGBM v2 | **0,103** [0,088 ; 0,119] | **0,702** [0,680 ; 0,723] | 11,9 % / 25,9 % |

Backtest mensuel (12 mois) : lift PR-AUC moyen 2,23 → 2,30, ROC-AUC 0,687 → 0,689.
Les intervalles se recouvrent : le gain est cohérent entre CV, backtest et test, pas significatif
sur le seul test. La v2 est enregistrée comme `@champion` (version 3 du registre MLflow).
