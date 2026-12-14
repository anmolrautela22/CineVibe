# CineVibe — Mood & Context-Aware Movie Recommendation System

CineVibe is a semantic, mood- and context-aware movie discovery engine built with **FAISS**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **Bayesian weighted ratings**, **Maximal Marginal Relevance (MMR)** diversity re-ranking, **Gemini 2.5 Flash** batched explanations, and **TMDB v3** live upcoming releases.

## Architecture

The codebase enforces a strict boundary between **the ML/backend core (`src/`)** and **the presentation layer (`app.py`)**. Every module in `src/` returns standard Python dataclasses/dicts with zero Streamlit dependencies, making it straightforward to wrap in FastAPI and connect to a React frontend later.

```text
mood-movie-recommender/
├── data/
│   ├── raw/                  # Raw Kaggle CSV (gitignored)
│   └── processed/            # movies.parquet + movies.index (gitignored)
├── src/
│   ├── __init__.py
│   ├── build_index.py        # Offline ETL, Bayesian WR, embeddings, FAISS IndexFlatIP
│   ├── recommender.py        # Mood expansion, hybrid scoring, MMR, filter relaxation
│   ├── pitches.py            # Batched Gemini Flash pitch generator + deterministic fallback
│   └── tmdb.py               # TMDB v3 Upcoming Movies client (5s timeout, offline fallback)
├── app.py                    # Dark-mode Streamlit UI
├── .streamlit/config.toml    # Dark theme configuration
├── .env.example              # API key template
├── requirements.txt
├── Dockerfile
└── README.md
```

### Recommendation Pipeline

1. **Offline Indexing (`src/build_index.py`)**:
   - Filters `status == "Released"`, drops noisy financial/crew columns, keeps 17 core metadata columns, enforces `release_year >= 1980`, requires non-empty `title`/`overview` and `imdb_votes >= 50` OR `vote_count >= 50`, and deduplicates `(title, release_year)` by highest vote count.
   - Preserves `NaN`/`None` for missing values (never writing `"-"` into the DataFrame).
   - Computes IMDb's Bayesian Weighted Rating ($WR = \frac{v}{v+m}R + \frac{m}{v+m}C$, with $m$ at the 70th percentile of votes) min-max normalized to `[0, 1]` as `norm_rating`.
   - Encodes semantic movie profiles (`title`, `genres`, `keywords`, `tagline`, `overview`, top 5 `cast`, `director`) with `all-MiniLM-L6-v2` (L2-normalized) and builds a `faiss.IndexFlatIP` index.

2. **Online Retrieval & Re-ranking (`src/recommender.py`)**:
   - Expands mood chips into rich thematic descriptions, combined with the user's free-text vibe prompt, viewing company context, and optional anchor movie.
   - Applies hard filters (`company`, `runtime`, `era`, `language`) with graceful step-by-step relaxation (`era -> runtime -> company -> language`) when 0 candidates match.
   - Scores top `K=150` candidates with `0.65 * semantic_score + 0.35 * norm_rating`.
   - Applies **MMR (`lambda_mult = 0.7`)** to select 6 diverse recommendations so sequels/franchises don't crowd results.

3. **LLM Pitches & Live Banner (`src/pitches.py`, `src/tmdb.py`)**:
   - Generates all 6 `"Why this fits your vibe"` pitches in a single structured-JSON `gemini-2.5-flash` call, falling back cleanly to metadata-grounded explanations if `GEMINI_API_KEY` is missing or fails.
   - Fetches upcoming theatrical releases from TMDB v3 with a 5-second timeout and graceful offline fallback.

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)

```bash
cp .env.example .env
```

Fill in `TMDB_API_KEY` and `GEMINI_API_KEY` in `.env` if available. The app runs cleanly even without either key (using deterministic vibe pitches and hiding the upcoming-movies banner).

### 3. Place Dataset & Build Offline Index

Download the Kaggle TMDB/IMDb movies CSV into `data/raw/`, then run:

```bash
python -m src.build_index
```

This generates `data/processed/movies.parquet` and `data/processed/movies.index`.

### 4. Launch Streamlit App

```bash
streamlit run app.py
```

### 5. Run Tests

```bash
pytest -v
```

---

## Docker

```bash
docker build -t cinevibe .
docker run -p 8501:8501 --env-file .env -v $(pwd)/data/processed:/app/data/processed cinevibe
```
