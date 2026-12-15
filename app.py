"""Sleek dark-mode Streamlit frontend ("the face") for CineVibe."""

from __future__ import annotations

import html

import streamlit as st

from src.pitches import generate_pitches
from src.recommender import (
    COMPANY_OPTIONS,
    ERA_OPTIONS,
    LANGUAGE_OPTIONS,
    MOOD_OPTIONS,
    RUNTIME_OPTIONS,
    MovieRecommendation,
    MovieRecommender,
)
from src.tmdb import UpcomingMovie, fetch_upcoming_movies

st.set_page_config(
    page_title="CineVibe | Mood & Context Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #182032 0%, #0B0E14 48%, #07090E 100%);
        color: #F3F4F6;
    }
    .hero-header {
        padding: 0.75rem 0 1.25rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1.5rem;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #F59E0B;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #FDE68A 55%, #F59E0B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #9CA3AF;
        font-size: 1rem;
        margin-top: 0.35rem;
    }
    .section-label {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #F59E0B;
        margin-bottom: 0.65rem;
    }
    .upcoming-card {
        background: rgba(19, 24, 35, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        overflow: hidden;
        height: 100%;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .upcoming-card:hover {
        transform: translateY(-2px);
        border-color: rgba(245, 158, 11, 0.45);
    }
    .upcoming-poster {
        width: 100%;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        display: block;
    }
    .upcoming-meta {
        padding: 0.6rem 0.7rem;
    }
    .upcoming-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #F9FAFB;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .upcoming-date {
        font-size: 0.74rem;
        color: #9CA3AF;
        margin-top: 0.15rem;
    }
    .movie-card {
        background: linear-gradient(180deg, rgba(22, 28, 42, 0.95) 0%, rgba(14, 18, 28, 0.98) 100%);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 16px;
        overflow: hidden;
        margin-bottom: 1.25rem;
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.35);
    }
    .movie-poster-wrap {
        width: 100%;
        aspect-ratio: 2 / 3;
        background: #0F1420;
        overflow: hidden;
    }
    .movie-poster-img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .poster-fallback {
        width: 100%;
        height: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        background: linear-gradient(135deg, #161E2E 0%, #0E131F 100%);
        color: #6B7280;
        font-size: 0.9rem;
        text-align: center;
        padding: 1.25rem;
    }
    .movie-body {
        padding: 1.05rem 1.15rem 1.2rem 1.15rem;
    }
    .movie-title-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }
    .movie-title {
        font-size: 1.12rem;
        font-weight: 750;
        color: #F9FAFB;
        line-height: 1.3;
    }
    .movie-rating-pill {
        flex-shrink: 0;
        font-size: 0.78rem;
        font-weight: 700;
        color: #FDE68A;
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 8px;
        padding: 0.2rem 0.5rem;
    }
    .movie-stats {
        font-size: 0.82rem;
        color: #9CA3AF;
        margin-bottom: 0.55rem;
    }
    .movie-genres {
        font-size: 0.8rem;
        color: #D1D5DB;
        margin-bottom: 0.8rem;
    }
    .vibe-pitch-box {
        background: rgba(245, 158, 11, 0.08);
        border-left: 3px solid #F59E0B;
        border-radius: 0 10px 10px 0;
        padding: 0.7rem 0.85rem;
        margin-bottom: 0.75rem;
    }
    .vibe-pitch-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #FBBF24;
        margin-bottom: 0.25rem;
    }
    .vibe-pitch-text {
        font-size: 0.88rem;
        line-height: 1.45;
        color: #F3F4F6;
    }
    .imdb-link {
        display: inline-block;
        font-size: 0.8rem;
        font-weight: 600;
        color: #F59E0B !important;
        text-decoration: none;
    }
    .imdb-link:hover {
        text-decoration: underline;
    }
</style>
"""


@st.cache_data(ttl=3600, show_spinner=False)
def load_upcoming_banner() -> list[UpcomingMovie]:
    return fetch_upcoming_movies(limit=6, timeout=5.0)


@st.cache_resource(show_spinner="Loading cinema intelligence engine...")
def load_recommender() -> MovieRecommender:
    # Deployed catalog (top 20k movies, committed to the repo) if present,
    # otherwise the full local catalog built by src.build_index.
    from pathlib import Path

    deploy_dir = Path("data/deploy")
    if (deploy_dir / "movies.parquet").exists() and (deploy_dir / "movies.index").exists():
        return MovieRecommender(
            parquet_path=deploy_dir / "movies.parquet",
            index_path=deploy_dir / "movies.index",
        )
    return MovieRecommender()


@st.cache_data(show_spinner=False)
def load_anchor_options(_recommender: MovieRecommender, limit: int = 5000) -> list[str]:
    return ["None"] + _recommender.get_anchor_options(limit=limit)


def _fmt_display(value: object) -> str:
    if value is None:
        return "-"
    text = str(value).strip()
    return text if text else "-"


def _format_rating(movie: MovieRecommendation) -> str:
    if movie.imdb_rating is not None:
        return f"★ {movie.imdb_rating:.1f} IMDb"
    if movie.vote_average is not None:
        return f"★ {movie.vote_average:.1f} TMDB"
    return "★ -"


def _format_genres(genres: str | None) -> str:
    if not genres:
        return "-"
    cleaned = [g.strip() for g in genres.replace("|", ",").split(",") if g.strip()]
    return " · ".join(cleaned[:3]) if cleaned else "-"


def _render_upcoming_banner(upcoming: list[UpcomingMovie]) -> None:
    if not upcoming:
        return

    st.markdown('<div class="section-label">Coming Soon to Theaters</div>', unsafe_allow_html=True)
    cols = st.columns(len(upcoming), gap="small")
    for col, item in zip(cols, upcoming):
        with col:
            title_esc = html.escape(item.title)
            date_esc = html.escape(_fmt_display(item.release_date))
            if item.poster_url:
                poster_html = (
                    f'<img class="upcoming-poster" src="{html.escape(item.poster_url)}" '
                    f'alt="{title_esc}" />'
                )
            else:
                poster_html = (
                    '<div class="poster-fallback" style="aspect-ratio:2/3;">'
                    "🎬<br/>Poster Unavailable</div>"
                )
            st.markdown(
                f"""
                <div class="upcoming-card">
                    {poster_html}
                    <div class="upcoming-meta">
                        <div class="upcoming-title" title="{title_esc}">{title_esc}</div>
                        <div class="upcoming-date">{date_esc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("<div style='margin-bottom: 1.5rem;'></div>", unsafe_allow_html=True)


def _render_movie_card(movie: MovieRecommendation, pitch: str) -> None:
    title_esc = html.escape(movie.title)
    year_str = str(movie.release_year) if movie.release_year is not None else "-"
    runtime_str = f"{movie.runtime}m" if movie.runtime is not None else "-"
    rating_str = html.escape(_format_rating(movie))
    genres_str = html.escape(_format_genres(movie.genres))
    lang_str = html.escape((movie.original_language or "-").upper())
    pitch_esc = html.escape(pitch)

    if movie.poster_url:
        poster_html = (
            f'<img class="movie-poster-img" src="{html.escape(movie.poster_url)}" '
            f'alt="{title_esc} poster" />'
        )
    else:
        poster_html = (
            '<div class="poster-fallback">'
            f'<div style="font-size:2rem;margin-bottom:0.4rem;">🎞️</div>'
            f'<div>{title_esc}</div>'
            "</div>"
        )

    imdb_html = ""
    if movie.imdb_url:
        imdb_html = (
            f'<a class="imdb-link" href="{html.escape(movie.imdb_url)}" '
            'target="_blank" rel="noopener noreferrer">View on IMDb →</a>'
        )

    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-poster-wrap">{poster_html}</div>
            <div class="movie-body">
                <div class="movie-title-row">
                    <div class="movie-title">{title_esc}</div>
                    <div class="movie-rating-pill">{rating_str}</div>
                </div>
                <div class="movie-stats">{year_str} · {runtime_str} · {lang_str}</div>
                <div class="movie-genres">{genres_str}</div>
                <div class="vibe-pitch-box">
                    <div class="vibe-pitch-label">Why this fits your vibe</div>
                    <div class="vibe-pitch-text">{pitch_esc}</div>
                </div>
                {imdb_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-badge">Mood &amp; Context Cinema Discovery</div>
            <h1 class="hero-title">CineVibe</h1>
            <div class="hero-subtitle">
                Semantic FAISS retrieval, Bayesian quality weighting, and MMR diversity — tuned to how you feel tonight.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Hero Banner (hidden cleanly if offline/blocked/no key).
    upcoming = load_upcoming_banner()
    _render_upcoming_banner(upcoming)

    try:
        recommender = load_recommender()
    except FileNotFoundError as exc:
        st.error(
            f"Processed catalog files are missing ({exc}). "
            "Place your Kaggle movie CSV in `data/raw/` and run `python -m src.build_index` first."
        )
        return

    st.markdown('<div class="section-label">Vibe Check</div>', unsafe_allow_html=True)

    with st.container(border=True):
        pills_fn = getattr(st, "pills", None)
        if callable(pills_fn):
            selected_moods = pills_fn(
                "What mood are you in?",
                options=list(MOOD_OPTIONS),
                selection_mode="multi",
            )
            selected_moods = list(selected_moods or [])
        else:
            selected_moods = st.multiselect(
                "What mood are you in?",
                options=list(MOOD_OPTIONS),
            )

        prompt = st.text_area(
            "Describe your vibe",
            placeholder="e.g., A lonely sci-fi movie with stunning visuals and a haunting score",
            height=80,
        )

        anchor_options = load_anchor_options(recommender, limit=5000)
        col_anchor, col_company, col_runtime, col_era, col_lang = st.columns(
            [1.6, 1.0, 1.0, 1.0, 1.0]
        )
        with col_anchor:
            anchor_choice = st.selectbox(
                "Like this movie, but...",
                options=anchor_options,
                index=0,
            )
        with col_company:
            company = st.selectbox("Company", options=list(COMPANY_OPTIONS), index=0)
        with col_runtime:
            runtime = st.selectbox("Runtime", options=list(RUNTIME_OPTIONS), index=0)
        with col_era:
            era = st.selectbox("Era", options=list(ERA_OPTIONS), index=0)
        with col_lang:
            language = st.selectbox("Language", options=list(LANGUAGE_OPTIONS), index=0)

        submitted = st.button("Find My 6 Picks", type="primary", use_container_width=True)

    if submitted:
        if not selected_moods and not prompt.strip():
            st.warning("Pick at least one mood chip or describe your vibe to get recommendations.")
            return

        anchor_movie = None if anchor_choice == "None" else anchor_choice

        with st.spinner("Curating diverse matches for your vibe..."):
            result = recommender.recommend(
                moods=selected_moods,
                prompt=prompt,
                company=company,
                runtime=runtime,
                era=era,
                language=language,
                anchor_movie=anchor_movie,
            )
            pitches = generate_pitches(
                movies=result.recommendations,
                moods=selected_moods,
                prompt=prompt,
                company=company,
                anchor_movie=anchor_movie,
            )

        if result.relaxed_filters:
            st.info(
                "No exact matches existed for every constraint, so we gently loosened: "
                + " · ".join(result.relaxed_filters)
            )

        if not result.recommendations:
            st.warning("No matching movies were found in the catalog. Try broadening your request.")
            return

        st.markdown(
            '<div class="section-label" style="margin-top: 1.25rem;">Your Curated Lineup</div>',
            unsafe_allow_html=True,
        )

        for row_start in range(0, len(result.recommendations), 3):
            row_movies = result.recommendations[row_start : row_start + 3]
            row_pitches = pitches[row_start : row_start + 3]
            cols = st.columns(3, gap="medium")
            for col, movie, pitch in zip(cols, row_movies, row_pitches):
                with col:
                    _render_movie_card(movie, pitch)


if __name__ == "__main__":
    main()
