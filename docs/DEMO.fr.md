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

- **Prédire** : choisir une vraie commande, voir son risque de retard et les trois raisons
  principales, puis cliquer sur « Voir la réponse » pour découvrir ce qui s'est passé.
- **Comprendre** : quatre questions simples, calculées en direct dans PostgreSQL. La requête SQL
  de chaque réponse peut être affichée.
- **Base de données** : les cinq étapes, des fichiers bruts à la table du modèle, avec un aperçu
  de chaque table.

Pour écrire ses propres requêtes SQL, utiliser pgAdmin (section 3).

### Scénario conseillé (3 minutes)

1. **Base de données** : ouvrir « Fichiers bruts », puis « Modèle ».
2. **Comprendre** : « Un retard fait-il baisser la note du client ? », puis « Voir la requête SQL ».
3. **Prédire** : « Les plus risquées », ouvrir une commande, demander l'avis du public, puis
   afficher la réponse.

Le modèle se trompe souvent sur une commande isolée : sur la période de test, environ 16 % des
alertes sont de vrais retards, contre 4,6 % de retards en moyenne. Il sert à choisir quelles
commandes surveiller en premier.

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
