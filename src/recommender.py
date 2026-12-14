"""Mood- and context-aware movie recommendation engine backed by FAISS and MMR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

import faiss
import numpy as np
import pandas as pd

from src.build_index import DEFAULT_MODEL_NAME, DEFAULT_PROCESSED_DIR
from src.tmdb import build_poster_url

MOOD_DESCRIPTIONS: dict[str, str] = {
    "Mind-bending": (
        "Cerebral, twist-filled psychological thriller or sci-fi puzzle with reality-warping "
        "concepts, nonlinear storytelling, and thought-provoking mystery."
    ),
    "Comfort / Cozy": (
        "Warm, heartwarming, gentle feel-good story with charming characters, nostalgic "
        "atmosphere, low stakes, and an uplifting sense of comfort."
    ),
    "Need a good cry": (
        "Deeply emotional, poignant drama about love, loss, grief, or human connection "
        "that delivers a cathartic tearjerker payoff."
    ),
    "Turn my brain off": (
        "Fast-paced, pure popcorn entertainment with big spectacle, effortless fun, "
        "accessible humor or action, and zero homework required."
    ),
    "Adrenaline rush": (
        "High-octane, edge-of-your-seat action, relentless suspense, intense chases, "
        "heists, or survival stakes that keep the pulse racing."
    ),
    "Dark & gritty": (
        "Brooding, atmospheric noir, crime drama, or bleak thriller exploring moral "
        "ambiguity, shadowed underworlds, and raw intensity."
    ),
    "Inspiring": (
        "Uplifting triumph-of-the-human-spirit story featuring perseverance, passion, "
        "underdogs overcoming adversity, and resonant hope."
    ),
    "Romantic": (
        "Intimate, passionate, chemistry-driven romance filled with longing, memorable "
        "relationships, and emotional warmth."
    ),
    "Laugh-out-loud": (
        "Sharp, witty, hilarious comedy packed with memorable comedic timing, absurd "
        "situations, and genuine crowd-pleasing laughs."
    ),
}

MOOD_OPTIONS: tuple[str, ...] = tuple(MOOD_DESCRIPTIONS.keys())
COMPANY_OPTIONS: tuple[str, ...] = ("Any", "Solo", "Friends", "Date night", "Family")
RUNTIME_OPTIONS: tuple[str, ...] = (
    "Any",
    "Quick (< 100m)",
    "Standard (100–140m)",
    "Epic (140m+)",
)
ERA_OPTIONS: tuple[str, ...] = (
    "Any",
    "1980s",
    "1990s",
    "2000s",
    "2010s",
    "Modern (2020+)",
)
LANGUAGE_OPTIONS: tuple[str, ...] = (
    "Any",
    "English",
    "Hindi",
    "Korean",
    "Japanese",
    "Other",
)

RELAXATION_ORDER: tuple[str, ...] = ("era", "runtime", "company", "language")
FAMILY_BLOCKED_CERTS: tuple[str, ...] = ("R", "NC-17", "TV-MA")
LANGUAGE_CODE_MAP: dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Korean": "ko",
    "Japanese": "ja",
}
COMPANY_CONTEXT: dict[str, str] = {
    "Solo": "An immersive personal watch ideal for watching alone.",
    "Friends": "An entertaining crowd-pleasing watch great for a group of friends.",
    "Date night": "An engaging, atmospheric, and memorable pick for date night.",
    "Family": "A family-friendly movie suitable for all ages to enjoy together.",
}

_ANCHOR_PATTERN = re.compile(r"^(?P<title>.+?)\s*\((?P<year>\d{4})\)\s*$")


def _opt_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _opt_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _opt_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(round(float(value)))


@dataclass(frozen=True)
class MovieRecommendation:
    """Single recommended movie with clean Python primitives suitable for UI or JSON APIs."""

    title: str
    release_year: int | None
    release_date: str | None
    runtime: int | None
    original_language: str | None
    overview: str | None
    tagline: str | None
    genres: str | None
    keywords: str | None
    cast: str | None
    director: str | None
    vote_average: float | None
    vote_count: int | None
    imdb_rating: float | None
    imdb_votes: int | None
    imdb_id: str | None
    imdb_url: str | None
    poster_path: str | None
    poster_url: str | None
    certification_us: str | None
    norm_rating: float
    semantic_score: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RecommendationResult:
    """Full recommendation response including MMR-selected picks and relaxed filters."""

    recommendations: list[MovieRecommendation]
    relaxed_filters: list[str]
    expanded_query: str
    total_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendations": [rec.to_dict() for rec in self.recommendations],
            "relaxed_filters": list(self.relaxed_filters),
            "expanded_query": self.expanded_query,
            "total_candidates": self.total_candidates,
        }


class MovieRecommender:
    """Loads processed Parquet metadata and FAISS IndexFlatIP once to serve recommendations."""

    def __init__(
        self,
        parquet_path: Path | str | None = None,
        index_path: Path | str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        model: Any | None = None,
    ) -> None:
        self.parquet_path = Path(parquet_path or (DEFAULT_PROCESSED_DIR / "movies.parquet"))
        self.index_path = Path(index_path or (DEFAULT_PROCESSED_DIR / "movies.index"))

        if not self.parquet_path.exists():
            raise FileNotFoundError(f"Processed movie metadata not found: {self.parquet_path}")
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        self.df = pd.read_parquet(self.parquet_path).reset_index(drop=True)
        self.index = faiss.read_index(str(self.index_path))

        if self.index.ntotal != len(self.df):
            raise ValueError(
                f"Index size ({self.index.ntotal}) does not match metadata rows ({len(self.df)})."
            )

        if model is None:
            from sentence_transformers import SentenceTransformer

            device = self._resolve_device()
            try:
                self.model = SentenceTransformer(
                    model_name,
                    device=device,
                    local_files_only=True,
                )
            except Exception:
                self.model = SentenceTransformer(model_name, device=device)
        else:
            self.model = model

        # Precompute vote sort order for anchor dropdown usability.
        imdb_v = pd.to_numeric(self.df["imdb_votes"], errors="coerce").fillna(0.0)
        tmdb_v = pd.to_numeric(self.df["vote_count"], errors="coerce").fillna(0.0)
        self._popularity_order = np.argsort(-np.maximum(imdb_v.to_numpy(), tmdb_v.to_numpy()))

    @staticmethod
    def _resolve_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def get_anchor_options(self, limit: int | None = None) -> list[str]:
        """Return formatted ``Title (Year)`` options ordered by vote count."""
        indices = self._popularity_order if limit is None else self._popularity_order[:limit]
        titles = self.df["title"].to_numpy()[indices]
        years = self.df["release_year"].to_numpy()[indices]
        options: list[str] = []
        for raw_title, raw_year in zip(titles, years):
            title = _opt_str(raw_title)
            if not title:
                continue
            year = _opt_int(raw_year)
            options.append(f"{title} ({year})" if year else title)
        return options

    def _resolve_anchor(self, anchor_movie: str | None) -> tuple[int | None, dict[str, Any] | None]:
        if not anchor_movie or not anchor_movie.strip():
            return None, None
        cleaned = anchor_movie.strip()
        match = _ANCHOR_PATTERN.match(cleaned)

        titles_lower = self.df["title"].astype(str).str.strip().str.lower()
        if match:
            target_title = match.group("title").strip().lower()
            target_year = int(match.group("year"))
            hits = self.df[(titles_lower == target_title) & (self.df["release_year"] == target_year)]
        else:
            hits = self.df[titles_lower == cleaned.lower()]

        if hits.empty:
            return None, None
        idx = int(hits.index[0])
        return idx, hits.iloc[0].to_dict()

    def _build_expanded_query(
        self,
        moods: list[str],
        prompt: str,
        company: str,
        anchor_row: dict[str, Any] | None,
    ) -> str:
        sections: list[str] = []

        for mood in moods:
            desc = MOOD_DESCRIPTIONS.get(mood)
            if desc:
                sections.append(f"{mood}: {desc}")
            elif mood.strip():
                sections.append(mood.strip())

        if prompt.strip():
            sections.append(f"Viewer request: {prompt.strip()}")

        if company in COMPANY_CONTEXT:
            sections.append(COMPANY_CONTEXT[company])

        if anchor_row:
            anchor_parts: list[str] = []
            if _opt_str(anchor_row.get("title")):
                anchor_parts.append(f"Similar in spirit to {_opt_str(anchor_row.get('title'))}")
            if _opt_str(anchor_row.get("genres")):
                anchor_parts.append(f"Genres: {str(anchor_row['genres']).replace('|', ', ')}")
            if _opt_str(anchor_row.get("keywords")):
                anchor_parts.append(f"Themes: {str(anchor_row['keywords']).replace('|', ', ')}")
            if _opt_str(anchor_row.get("overview")):
                anchor_parts.append(f"Premise: {_opt_str(anchor_row.get('overview'))}")
            if anchor_parts:
                sections.append(". ".join(anchor_parts))

        return "\n".join(sections)

    def _build_filter_mask(
        self,
        company: str,
        runtime: str,
        era: str,
        language: str,
        exclude_idx: int | None = None,
    ) -> np.ndarray:
        mask = pd.Series(True, index=self.df.index)

        if exclude_idx is not None and 0 <= exclude_idx < len(self.df):
            mask.iloc[exclude_idx] = False

        if company == "Family":
            certs = self.df["certification_us"].astype(str).str.strip().str.upper()
            is_restricted = self.df["certification_us"].notna() & certs.isin(FAMILY_BLOCKED_CERTS)
            is_horror = self.df["genres"].astype(str).str.contains("horror", case=False, na=False)
            mask &= ~is_restricted & ~is_horror

        if runtime != "Any":
            rt = pd.to_numeric(self.df["runtime"], errors="coerce")
            if runtime == "Quick (< 100m)":
                mask &= rt.notna() & (rt < 100)
            elif runtime in ("Standard (100–140m)", "Standard (100-140m)"):
                mask &= rt.notna() & (rt >= 100) & (rt <= 140)
            elif runtime == "Epic (140m+)":
                mask &= rt.notna() & (rt > 140)

        if era != "Any":
            yr = pd.to_numeric(self.df["release_year"], errors="coerce")
            if era == "1980s":
                mask &= yr.notna() & (yr >= 1980) & (yr <= 1989)
            elif era == "1990s":
                mask &= yr.notna() & (yr >= 1990) & (yr <= 1999)
            elif era == "2000s":
                mask &= yr.notna() & (yr >= 2000) & (yr <= 2009)
            elif era == "2010s":
                mask &= yr.notna() & (yr >= 2010) & (yr <= 2019)
            elif era == "Modern (2020+)":
                mask &= yr.notna() & (yr >= 2020)

        if language != "Any":
            lang = self.df["original_language"].astype(str).str.strip().str.lower()
            has_lang = self.df["original_language"].notna()
            if language in LANGUAGE_CODE_MAP:
                mask &= has_lang & (lang == LANGUAGE_CODE_MAP[language])
            elif language == "Other":
                mask &= has_lang & (~lang.isin(list(LANGUAGE_CODE_MAP.values())))

        return mask.to_numpy(dtype=bool)

    @staticmethod
    def _mmr_select(
        candidate_indices: list[int],
        candidate_final_scores: list[float],
        candidate_vectors: np.ndarray,
        top_k: int,
        lambda_mult: float,
    ) -> list[int]:
        """Select diverse top-K positions into ``candidate_indices`` using MMR."""
        n = len(candidate_indices)
        if n <= top_k:
            order = sorted(range(n), key=lambda i: candidate_final_scores[i], reverse=True)
            return order

        sim_matrix = candidate_vectors @ candidate_vectors.T
        selected_pos: list[int] = []
        remaining = set(range(n))

        # Pick the highest hybrid-scored item first, then balance relevance vs redundancy.
        first_pos = max(remaining, key=lambda i: candidate_final_scores[i])
        selected_pos.append(first_pos)
        remaining.remove(first_pos)

        while len(selected_pos) < top_k and remaining:
            best_pos = -1
            best_mmr = -float("inf")
            for pos in remaining:
                max_sim_to_selected = max(float(sim_matrix[pos, s]) for s in selected_pos)
                mmr_score = (
                    lambda_mult * candidate_final_scores[pos]
                    - (1.0 - lambda_mult) * max_sim_to_selected
                )
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_pos = pos
            selected_pos.append(best_pos)
            remaining.remove(best_pos)

        return selected_pos

    def _row_to_recommendation(
        self,
        row: pd.Series,
        semantic_score: float,
        final_score: float,
    ) -> MovieRecommendation:
        poster_path = _opt_str(row.get("poster_path"))
        imdb_id = _opt_str(row.get("imdb_id"))
        imdb_url = f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None

        return MovieRecommendation(
            title=_opt_str(row.get("title")) or "Untitled",
            release_year=_opt_int(row.get("release_year")),
            release_date=_opt_str(row.get("release_date")),
            runtime=_opt_int(row.get("runtime")),
            original_language=_opt_str(row.get("original_language")),
            overview=_opt_str(row.get("overview")),
            tagline=_opt_str(row.get("tagline")),
            genres=_opt_str(row.get("genres")),
            keywords=_opt_str(row.get("keywords")),
            cast=_opt_str(row.get("cast")),
            director=_opt_str(row.get("director")),
            vote_average=_opt_float(row.get("vote_average")),
            vote_count=_opt_int(row.get("vote_count")),
            imdb_rating=_opt_float(row.get("imdb_rating")),
            imdb_votes=_opt_int(row.get("imdb_votes")),
            imdb_id=imdb_id,
            imdb_url=imdb_url,
            poster_path=poster_path,
            poster_url=build_poster_url(poster_path),
            certification_us=_opt_str(row.get("certification_us")),
            norm_rating=float(row.get("norm_rating", 0.0)),
            semantic_score=float(semantic_score),
            final_score=float(final_score),
        )

    def recommend(
        self,
        moods: list[str] | None = None,
        prompt: str = "",
        company: str = "Any",
        runtime: str = "Any",
        era: str = "Any",
        language: str = "Any",
        anchor_movie: str | None = None,
        top_k: int = 6,
        candidate_k: int = 150,
        lambda_mult: float = 0.7,
    ) -> RecommendationResult:
        """Recommend up to ``top_k`` diverse movies matching mood, context, and filters."""
        clean_moods = [m.strip() for m in (moods or []) if m and m.strip()]
        clean_prompt = (prompt or "").strip()

        if not clean_moods and not clean_prompt:
            raise ValueError("Please select at least one mood or describe your vibe in the prompt.")

        anchor_idx, anchor_row = self._resolve_anchor(anchor_movie)
        expanded_query = self._build_expanded_query(
            moods=clean_moods,
            prompt=clean_prompt,
            company=company,
            anchor_row=anchor_row,
        )

        # Graceful filter relaxation: era -> runtime -> company -> language.
        active_filters = {
            "era": era,
            "runtime": runtime,
            "company": company,
            "language": language,
        }
        filter_labels = {
            "era": "Era",
            "runtime": "Runtime",
            "company": "Company",
            "language": "Language",
        }
        relaxed_filters: list[str] = []

        mask = self._build_filter_mask(
            company=active_filters["company"],
            runtime=active_filters["runtime"],
            era=active_filters["era"],
            language=active_filters["language"],
            exclude_idx=anchor_idx,
        )

        if int(mask.sum()) == 0:
            for key in RELAXATION_ORDER:
                if active_filters[key] != "Any":
                    original_val = active_filters[key]
                    active_filters[key] = "Any"
                    relaxed_filters.append(f"{filter_labels[key]}: {original_val}")
                    mask = self._build_filter_mask(
                        company=active_filters["company"],
                        runtime=active_filters["runtime"],
                        era=active_filters["era"],
                        language=active_filters["language"],
                        exclude_idx=anchor_idx,
                    )
                    if int(mask.sum()) > 0:
                        break

        total_matching = int(mask.sum())
        if total_matching == 0:
            return RecommendationResult(
                recommendations=[],
                relaxed_filters=relaxed_filters,
                expanded_query=expanded_query,
                total_candidates=0,
            )

        query_emb = self.model.encode(
            [expanded_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.ascontiguousarray(np.asarray(query_emb, dtype=np.float32))
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        scores, indices = self.index.search(query_vec, self.index.ntotal)

        candidate_indices: list[int] = []
        candidate_semantic_scores: list[float] = []
        candidate_final_scores: list[float] = []

        norm_ratings = self.df["norm_rating"].to_numpy(dtype=np.float64)
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or not mask[idx]:
                continue
            sem_score = float(score)
            fin_score = 0.65 * sem_score + 0.35 * float(norm_ratings[idx])
            candidate_indices.append(int(idx))
            candidate_semantic_scores.append(sem_score)
            candidate_final_scores.append(fin_score)
            if len(candidate_indices) >= candidate_k:
                break

        candidate_vectors = np.vstack(
            [self.index.reconstruct(idx) for idx in candidate_indices]
        ).astype(np.float32)

        selected_positions = self._mmr_select(
            candidate_indices=candidate_indices,
            candidate_final_scores=candidate_final_scores,
            candidate_vectors=candidate_vectors,
            top_k=top_k,
            lambda_mult=lambda_mult,
        )

        recommendations = [
            self._row_to_recommendation(
                row=self.df.iloc[candidate_indices[pos]],
                semantic_score=candidate_semantic_scores[pos],
                final_score=candidate_final_scores[pos],
            )
            for pos in selected_positions
        ]

        return RecommendationResult(
            recommendations=recommendations,
            relaxed_filters=relaxed_filters,
            expanded_query=expanded_query,
            total_candidates=len(candidate_indices),
        )
