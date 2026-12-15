# CineVibe — Mood & Context-Aware Movie Recommendation System

**▶ Live demo: [cine-vibe.streamlit.app](https://cine-vibe.streamlit.app/)**

Pick a mood, describe your vibe, set the context — company, runtime, era, language — and CineVibe returns 6 diverse movie picks with a short "why this fits your vibe" pitch for each. No setup needed, just open the link.

CineVibe is a semantic, mood- and context-aware movie discovery engine built with **FAISS**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, **Bayesian weighted ratings**, **Maximal Marginal Relevance (MMR)** diversity re-ranking, **Gemini 2.5 Flash** batched explanations, and **TMDB v3** live upcoming releases.

The deployed app serves a **20,000-movie catalog** (top titles by votes, plus Hindi/Korean/Japanese depth so the language filter stays useful); the full offline pipeline builds a **196,477-movie** index locally.

## How it works

1. **Offline indexing** — the Kaggle TMDB/IMDb catalog is cleaned (released films from 1980+, quality floor on votes, deduplicated by title + year), scored with IMDb's Bayesian weighted rating, and each movie's semantic profile (title, genres, keywords, tagline, overview, top cast, director) is encoded with `all-MiniLM-L6-v2` into a FAISS `IndexFlatIP` index.
2. **Retrieval & re-ranking** — mood chips expand into rich thematic descriptions, combined with your free-text vibe, viewing company, and an optional anchor movie. Hard filters (company, runtime, era, language) relax gracefully step by step when nothing matches. The top 150 candidates are scored `0.65 · semantic + 0.35 · rating`, then MMR (λ = 0.7) picks 6 diverse results so sequels and franchises don't crowd the list.
3. **Pitches & live banner** — all 6 explanations come from a single structured-JSON Gemini 2.5 Flash call, with a deterministic metadata-grounded fallback when no API key is configured. Upcoming theatrical releases come from TMDB v3 with a 5-second timeout and clean offline fallback.

## Architecture

The ML/backend core (`src/`) is strictly separated from the presentation layer (`app.py`): every core module returns plain dataclasses/dicts with zero Streamlit dependencies, so it can be wrapped in FastAPI and a React frontend later.

```text
├── data/deploy/        # 20k deploy catalog (movies.parquet + movies.index)
├── src/
│   ├── build_index.py  # Offline ETL, Bayesian WR, embeddings, FAISS index
│   ├── recommender.py  # Mood expansion, hybrid scoring, MMR, filter relaxation
│   ├── pitches.py      # Batched Gemini Flash pitches + deterministic fallback
│   └── tmdb.py         # TMDB v3 upcoming releases (timeout + offline fallback)
├── app.py              # Dark-mode Streamlit UI
├── requirements.txt
└── Dockerfile
```
