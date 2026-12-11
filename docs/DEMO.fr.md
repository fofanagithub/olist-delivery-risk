# Lancer la démo

Tout tourne dans **Docker** : la base PostgreSQL, MLflow (registre des modèles) et l'API.
Sur le PC où le projet a déjà été exécuté, les données et le modèle sont déjà là, dans les
volumes Docker. Il suffit de redémarrer les services.

## 1. Démarrer (environ 1 minute)

1. Lancer **Docker Desktop** et attendre qu'il soit prêt.
2. Dans PowerShell, depuis le dossier du projet :

```powershell
.\demo.ps1
```

Si Windows refuse d'exécuter le script :

```powershell
powershell -ExecutionPolicy Bypass -File .\demo.ps1
```

Le navigateur s'ouvre sur **http://localhost:8000/demo**.

| Adresse | Contenu |
|---|---|
| http://localhost:8000/demo | Interface de démo (base de données, SQL, prédiction) |
| http://localhost:8000/docs | API (Swagger) : tester les routes à la main |
| http://localhost:5000 | MLflow : expériences, métriques, versions du modèle |
| http://localhost:8081 | Documentation dbt et graphe de lignage (avec `.\demo.ps1 -Docs`) |

Pour arrêter sans rien perdre : `.\demo.ps1 -Stop`. Ne jamais lancer `docker compose down -v` :
l'option `-v` efface la base.

## 2. L'interface de démo

**Onglet 1 · Explorer la base.** Les couches de l'entrepôt de gauche à droite :

`raw` → `staging` → `intermediate` → `marts` → `ml` → `serving`

Cliquer une couche, puis une table, affiche ses colonnes, leurs types, son nombre de lignes et
les 50 premières lignes.

**Onglet 2 · Requêtes SQL.** Une console en lecture seule (impossible de modifier ou de supprimer
des données) avec 10 requêtes d'exemple prêtes à lancer :

- les volumes à chaque couche ;
- l'impact du retard sur la note client ;
- le taux de retard par État ;
- une fonction de fenêtre ;
- l'historique point-in-time d'un vendeur ;
- le lissage bayésien ;
- les contrôles qualité ;
- les valeurs manquantes.

Toute requête `SELECT` peut aussi être écrite à la main ; `Ctrl + Entrée` l'exécute.

**Onglet 3 · Prédire un retard.** On choisit une commande de la période de test (juin–août 2018) :

- au hasard ;
- parmi les commandes livrées en retard ;
- parmi les commandes livrées à l'heure ;
- parmi les plus risquées selon le modèle.

Pour cette commande, l'interface montre :

- le risque prédit à l'achat ;
- l'alerte ;
- les facteurs qui font monter le risque (SHAP) ;
- à côté, ce qui s'est réellement passé : date de livraison, retard, note du client.

### Scénario conseillé (5 minutes)

1. **Explorer** : montrer `raw.orders` (99 441 lignes, tout en texte), puis `marts.fct_orders`
   (typé, enrichi, contrôles qualité), puis `ml.ml_order_features` (une ligne par commande).
2. **SQL** : lancer « Volumes à chaque couche », puis « Le retard fait chuter la note ».
3. **SQL** : lancer « Point-in-time : un vendeur dans le temps ». Les livraisons *connues*
   augmentent plus lentement que les commandes *reçues* : on ne connaît un retard qu'après coup.
   C'est ce qui évite la fuite d'information.
4. **Prédire** : cliquer « Les plus risquées selon le modèle », ouvrir la première, lire les
   raisons, puis comparer avec la réalité.

## 3. Voir la base avec pgAdmin (déjà installé)

pgAdmin 4 est installé avec PostgreSQL 17 (menu Démarrer → pgAdmin 4).

**Attention, il y a deux serveurs PostgreSQL sur ce PC :**

- PostgreSQL 17 installé sous Windows, sur le port **5432** : il ne contient pas le projet ;
- le PostgreSQL 16 du projet, dans Docker, sur le port **5433**.

Dans pgAdmin : clic droit sur *Servers* → *Register* → *Server…*

| Onglet | Champ | Valeur |
|---|---|---|
| General | Name | Olist (Docker) |
| Connection | Host name/address | `localhost` |
| Connection | Port | `5433` |
| Connection | Maintenance database | `warehouse` |
| Connection | Username | `olist` |
| Connection | Password | `olist` (valeur de `POSTGRES_PASSWORD` dans `.env`) |

Ensuite : *Olist (Docker)* → *Databases* → *warehouse* → *Schemas*. Clic droit sur une table →
*View/Edit Data* → *First 100 Rows*, ou *Tools* → *Query Tool* pour écrire du SQL. Le graphe
*ERD* (clic droit sur la base → *ERD For Database*) montre les tables et leurs colonnes.

Le même accès fonctionne avec DBeaver ou l'extension PostgreSQL de VS Code.

**En ligne de commande**, sans rien installer :

```powershell
docker compose exec postgres psql -U olist -d warehouse
```

Commandes utiles dans `psql` :

- `\dn` liste les schémas ;
- `\dt marts.*` liste les tables d'un schéma ;
- `\d ml.ml_order_features` décrit une table ;
- `\q` quitte.

## 4. Sur un autre PC (installation complète, environ 45 minutes)

Prérequis : Docker Desktop et Git.

```powershell
git clone https://github.com/fofanagithub/olist-delivery-risk.git
```

```powershell
cd olist-delivery-risk
```

```powershell
Copy-Item .env.example .env
```

Si un PostgreSQL local occupe déjà le port 5432, mettre `POSTGRES_PORT=5433` dans `.env`.

```powershell
docker compose up -d --build postgres mlflow
```

```powershell
docker compose run --rm pipeline olist download
```

```powershell
docker compose run --rm pipeline olist load
```

```powershell
docker compose run --rm pipeline bash -c "cd transform && dbt build --exclude ml_prediction_monitoring"
```

```powershell
docker compose run --rm pipeline olist train
```

```powershell
.\demo.ps1
```

`olist load` charge les fichiers dans `raw`, `dbt build` construit et teste toutes les couches
(plus de 140 tests), et `olist train` entraîne et enregistre le modèle dans MLflow.

## 5. En cas de problème

| Symptôme | Cause probable et solution |
|---|---|
| « Base : injoignable » | PostgreSQL n'est pas démarré : `docker compose up -d postgres`. |
| « Modèle : non chargé » | MLflow n'était pas prêt au démarrage de l'API : `docker compose restart api`. |
| La page ne s'ouvre pas | Voir les erreurs : `docker compose logs api --tail 50`. |
| pgAdmin : « password authentication failed » | Mauvais port : le projet est sur **5433**, pas 5432. |
| `dbt build` : « could not resize shared memory segment » | Déjà corrigé par `shm_size: 1gb` dans `docker-compose.yml`. |
