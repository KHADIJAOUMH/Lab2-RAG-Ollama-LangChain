# Local RAG — PDF Question Answering

Application de **Retrieval-Augmented Generation (RAG)** Elle permet d'interroger un document PDF et de générer des réponses accompagnées de citations, de passages justificatifs et de numéros de pages physiques.

L'ensemble du pipeline fonctionne localement avec **Ollama, LangChain, ChromaDB, FastAPI et Streamlit**, sans clé API ni service cloud.

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Technologies](#technologies)
- [Structure du projet](#structure-du-projet)
- [Installation et exécution](#installation-et-exécution)
- [Utilisation](#utilisation)
- [API REST](#api-rest)
- [Tests et évaluation](#tests-et-évaluation)
- [Advanced RAG : recherche hybride et MMR](#advanced-rag--recherche-hybride-et-mmr)
- [Limites et confidentialité](#limites-et-confidentialité)
- [Dépannage](#dépannage)
- [Références](#références)

## Fonctionnalités

- Importation et indexation d'un PDF local avec texte sélectionnable.
- Extraction du texte page par page et découpage en chunks de 160 mots avec un overlap de 32 mots.
- Génération d'embeddings à l'aide d'un modèle Ollama.
- Persistance des vecteurs et des métadonnées avec ChromaDB.
- Recherche sémantique, recherche hybride et reclassement MMR.
- Génération de réponses avec citations par identifiant de passage.
- Affichage des passages sources et des pages du PDF.
- Détection des sorties sans citations ou avec des identifiants invalides.
- Interface interactive Streamlit et API REST documentée avec Swagger.
- Export des résultats de recherche et de génération au format JSON.

## Architecture

```mermaid
flowchart TD
    PDF["Document PDF"] --> ING["Extraction du texte (PyPDF)"]
    ING --> CH["Chunking : 160 mots / overlap 32"]
    CH --> EMB["Ollama : qwen3-embedding:0.6b"]
    EMB --> DB[("ChromaDB")]
    CH --> SQL[("SQLite / FTS5")]

    U["Utilisateur"] --> UI["Streamlit"]
    UI --> API["FastAPI"]
    API --> R["Retrieval : dense / hybrid / MMR"]
    DB --> R
    SQL --> R
    R --> OUT["Passages pertinents"]
    OUT --> LLM["Ollama : qwen3.5:2b"]
    LLM --> ANS["Réponse avec citations"]
    OUT --> UI
    ANS --> UI
```

### Pipeline d'indexation

1. Le document est chargé et le texte est extrait avec PyPDF.
2. Chaque page est divisée en passages de 160 mots avec un chevauchement de 32 mots.
3. Les passages conservent le nom du PDF, le numéro de page et un identifiant.
4. Ollama transforme les passages en embeddings via LangChain.
5. ChromaDB stocke les vecteurs et les métadonnées. SQLite conserve le document actif et un index lexical FTS5.

### Pipeline de recherche et génération

1. L'utilisateur soumet une question via Streamlit.
2. FastAPI déclenche la recherche des passages les plus pertinents.
3. Le mode sélectionné utilise la recherche dense, hybride ou hybride avec MMR.
4. En mode Answer with sources, les passages et la question sont transmis au modèle de génération local.
5. Le modèle produit une réponse, avec des citations numériques lorsque les preuves permettent de répondre.

## Technologies

| Technologie | Rôle |
|---|---|
| Python 3.12 | Langage de développement |
| Ollama | Exécution locale des modèles |
| Qwen3 Embedding 0.6B | Vectorisation des passages et questions |
| Qwen3.5 2B | Génération des réponses |
| LangChain | Intégration des modèles et documents |
| ChromaDB | Base de données vectorielle persistante |
| SQLite / FTS5 | Index lexical et gestion du PDF actif |
| PyPDF | Extraction de texte des PDF |
| FastAPI / Uvicorn | API REST et serveur HTTP |
| Streamlit | Interface utilisateur |
| unittest | Tests automatisés |

## Structure du projet

```text
lab2_rag/
├── app.py                  # Backend FastAPI
├── ingest.py               # Extraction PDF et chunking
├── embeddings.py           # Modèles Ollama et ChromaDB
├── storage.py              # SQLite et FTS5
├── retrieval.py            # Dense search, RRF et MMR
├── generation.py           # Génération et validation des citations
├── ui_streamlit.py         # Interface utilisateur
├── tests/
│   └── test_rag.py         # Tests automatisés
├── requirements.txt        # Dépendances Python
├── trials.csv              # Feuille d'expérimentation MMR
├── setup.bat               # Installation Windows
├── start.bat               # Démarrage des deux services
├── start_api.bat           # Démarrage du backend
├── start_ui.bat            # Démarrage du frontend
├── .gitignore
└── README.md
```

Les données générées localement (`.venv/`, `chroma/` et `index.sqlite3`) ne sont pas versionnées.

## Installation et exécution

### 1. Prérequis

- Python 3.12
- [Ollama](https://ollama.com/download) installé
- Git (pour cloner le repository)
- Une connexion internet pour l'installation initiale et le téléchargement des modèles

### 2. Récupérer le projet

Cloner ce repository avec son URL GitHub, puis ouvrir le dossier contenant `requirements.txt` dans un terminal.

```powershell
git clone "URL_DU_REPOSITORY"
cd Lab2-RAG-Ollama-LangChain
```

Remplacer l'URL et le nom du dossier par ceux du repository réel. Il est également possible de télécharger et décompresser le code source.

### 3. Télécharger les modèles Ollama

Démarrer Ollama, puis exécuter :

```powershell
ollama list
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:2b
ollama list
```

Si Ollama n'est pas démarré, ouvrir son application ou exécuter `ollama serve` dans un terminal séparé.

### 4. Créer l'environnement virtuel

Sous Windows PowerShell :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternative : exécuter `setup.bat` pour créer l'environnement virtuel et installer les dépendances automatiquement.

### 5. Démarrer le backend

Dans un premier terminal, depuis le dossier du projet :

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Documentation Swagger : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 6. Démarrer le frontend

Dans un deuxième terminal :

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui_streamlit.py --server.address 127.0.0.1 --server.port 8501
```

Interface utilisateur : [http://127.0.0.1:8501](http://127.0.0.1:8501)

Sous Windows, `start.bat` permet également de démarrer les deux services, après installation des dépendances et des modèles. Les deux terminaux doivent rester ouverts.

## Utilisation

### Charger un document

Le document utilisé pour l'expérimentation principale est l'article [Attention Is All You Need](https://arxiv.org/pdf/1706.03762).

1. Télécharger le PDF et le renommer `attention.pdf`.
2. Ouvrir l'interface Streamlit.
3. Sélectionner le PDF dans **Choose a local PDF**.
4. Cliquer sur **Index PDF**.
5. Attendre la confirmation de l'indexation et vérifier le nom du document actif.
6. Saisir une question et choisir le nombre de passages (par défaut, `k = 4`).
7. Choisir **Passages only** ou **Answer with sources**, puis cliquer sur **Run**.
8. Consulter les passages sources et utiliser **Download result JSON** pour enregistrer le résultat.

### Configuration principale

| Paramètre | Valeur par défaut |
|---|---|
| Modèle d'embedding | `qwen3-embedding:0.6b` |
| Modèle de génération | `qwen3.5:2b` |
| Taille des chunks | 160 mots |
| Overlap | 32 mots |
| Nombre de passages (k) | 4 |
| Recherche | Dense |
| Poids MMR (si activé) | 0,70 |

Le système indexe un document actif à la fois. Les collections précédentes restent stockées localement.

## API REST

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/status` | Afficher le document actif et les modèles |
| POST | `/index` | Importer et indexer un PDF (champ multipart `file`) |
| POST | `/retrieve` | Rechercher les passages pertinents |
| POST | `/ask` | Générer une réponse fondée sur les passages |

Exemple de requête JSON pour `/retrieve` ou `/ask` :

```json
{
  "question": "Why does the Transformer decoder mask future positions?",
  "mode": "dense",
  "k": 4,
  "mmr": false,
  "weight": 0.7
}
```

Chaque passage retourné contient `id`, `filename`, `page`, `excerpt` et `base_rank`. Les métadonnées indiquent aussi les identifiants candidats et sélectionnés.

La route `/ask` ajoute `answer`, `raw_answer`, `status` et `citation_ids`.

| Statut de génération | Signification |
|---|---|
| `answered` | Réponse contenant des identifiants de citation valides |
| `abstained` | Le modèle a émis la réponse d'abstention |
| `rejected` | Sortie sans citation valide ou contenant un identifiant invalide |
| `no_evidence` | Aucun passage récupéré |

La vérification des identifiants de citation est syntaxique : une évaluation humaine reste nécessaire pour confirmer que chaque affirmation est effectivement justifiée.

## Tests et évaluation

### Tests automatisés

```powershell
python -m unittest discover -s tests -v
```

La suite comprend 11 tests couvrant notamment le chunking, l'extraction de pages, le stockage lexical, la fusion RRF, MMR, le contrôle des citations et les endpoints avec des modèles simulés.

Pour vérifier le découpage d'une page de 300 mots :

```powershell
python -c "from ingest import chunks; print([len(c.split()) for c in chunks('x '*300)])"
```

Résultat attendu :

```text
[160, 160, 44]
```

### Expérimentation 1 — Attention Is All You Need

Tester chaque question avec `k = 4`, en utilisant d'abord Passages only, puis Answer with sources.

| Question | Objectif d'évaluation |
|---|---|
| Why does the Transformer decoder mask future positions? | Compréhension du masquage du décodeur |
| Why does the Transformer need positional encodings? | Recherche et explication du positional encoding |
| How long did training take on my laptop yesterday? | Vérification de l'abstention face à une question hors contexte |

Comparer les réponses réelles aux extraits et aux pages du PDF. Les sections 3.1 et 3.2.3 servent de référence pour Q1, et la section 3.5 pour Q2.

### Expérimentation 2 — HTTP Caching

Le pipeline peut être testé sur un autre domaine avec le document [RFC 9111 — HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111.pdf).

| Question | Objectif d'évaluation |
|---|---|
| What does an unqualified no-cache response directive require before reuse? | Recherche d'une définition précise |
| What does a no-store response directive say about storage? | Distinction entre stockage et réutilisation |
| What was the cache hit rate of our campus proxy yesterday? | Vérification de l'abstention |

Les sorties réelles, les identifiants de citation et les observations peuvent être exportés depuis Streamlit et consignés dans le compte rendu.

## Advanced RAG : recherche hybride et MMR

### Dense Search

La recherche dense compare les embeddings de la question à ceux des passages indexés afin de sélectionner les passages sémantiquement pertinents.

### Hybrid Search

La recherche hybride combine les résultats vectoriels et lexicaux (SQLite FTS5) à l'aide de **Reciprocal Rank Fusion (RRF)** :

`RRF(d) = somme(1 / (60 + rang(d)))`

Le pool hybride est limité à 20 candidats.

### Maximal Marginal Relevance (MMR)

MMR reclasse les candidats afin de favoriser leur pertinence tout en limitant la redondance avec les passages déjà sélectionnés :

`Score = poids × pertinence - (1 - poids) × redondance`

Un poids de 1 conserve le classement hybride initial. Un poids plus faible favorise la diversité des passages.

Dans Streamlit, activer **Enable advanced RAG**, puis sélectionner Hybrid ou Hybrid + MMR.

Exemple de requête :

```json
{
  "question": "Why does the decoder mask future positions, and why does the model also need positional encodings?",
  "mode": "hybrid",
  "mmr": true,
  "weight": 0.7,
  "k": 4
}
```

Le fichier `trials.csv` permet de comparer les trois configurations sur deux questions nécessitant deux faits et une question hors contexte :

| Configuration | Poids | k |
|---|---:|---:|
| Hybrid | — | 4 |
| Hybrid + MMR | 0,70 | 4 |
| Hybrid + MMR | 0,40 | 4 |

Évaluer séparément la couverture des preuves récupérées et celle des faits correctement cités, en maintenant les mêmes documents, questions et modèles.

## Limites et confidentialité

- Le traitement et le stockage s'effectuent localement ; aucun compte Cloud ni clé API n'est nécessaire.
- Les performances dépendent des ressources matérielles et des modèles locaux.
- Les PDF scannés sans couche de texte nécessitent une étape OCR préalable.
- Les limites d'indexation sont de 25 MiB, 500 pages et 3 000 passages par PDF.
- La qualité de l'extraction peut varier pour les tableaux et documents à plusieurs colonnes.
- Une réponse contenant une citation valide ne garantit pas l'exactitude de son contenu.
- Les services écoutent sur `127.0.0.1`, et ne doivent pas être exposés publiquement sans protections supplémentaires.
- Les documents et index restent sur la machine : ne pas les publier s'ils contiennent des informations confidentielles.

## Dépannage

| Problème | Solution |
|---|---|
| Ollama inaccessible | Ouvrir Ollama ou démarrer `ollama serve`, puis vérifier `ollama list` |
| HTTP 503 | Vérifier les modèles, l'index actif et l'état du backend |
| HTTP 409 | Réindexer le PDF après un changement du modèle d'embedding |
| Aucun texte extrait | Utiliser un PDF avec texte sélectionnable |
| Génération lente | Patienter, réduire k ou utiliser une question plus courte |
| Port déjà utilisé | Arrêter les instances précédentes |
| SQLite FTS5 indisponible | Utiliser une distribution Python 3.12 avec FTS5 |

## Références

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- [RFC 9111 — HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111).
- [Ollama](https://ollama.com/).
- [LangChain](https://www.langchain.com/).
- [ChromaDB](https://www.trychroma.com/).
- [FastAPI](https://fastapi.tiangolo.com/).
- [Streamlit](https://streamlit.io/).



