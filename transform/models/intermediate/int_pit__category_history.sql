/*
    Grain : une ligne par commande. Historique de livraison de la catégorie principale du
    panier (ex. « moveis_decoracao »), tel que connu au moment de l'achat.

    Ajouté lors du travail de feature engineering : certaines catégories (meubles, gros
    électroménager) partent par des transporteurs plus lents. Même macro point-in-time que
    pour le vendeur, le trajet et la région, donc mêmes garanties anti-fuite.
*/
{{ pit_outcome_history(
    outcome_keys="select order_id, coalesce(main_category, 'unknown') as k from " ~ ref('int_orders__items_agg'),
    prediction_keys="select order_id, coalesce(main_category, 'unknown') as k from " ~ ref('int_orders__items_agg'),
    prefix="category"
) }}
