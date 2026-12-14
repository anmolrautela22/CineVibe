"""Offline ETL, Bayesian weighted rating, embedding generation, and FAISS indexing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

KEPT_SOURCE_COLUMNS: tuple[str, ...] = (
    "title",
    "release_date",
    "runtime",
    "original_language",
    "overview",
    "tagline",
    "genres",
    "keywords",
    "cast",
    "director",
    "vote_average",
    "vote_count",
    "imdb_rating",
    "imdb_votes",
    "imdb_id",
    "poster_path",
    "certification_us",
)

DROPPED_NOISY_COLUMNS: tuple[str, ...] = (
    "revenue",
    "budget",
    "popularity",
    "original_title",
    "production_companies",
    "production_countries",
    "spoken_languages",
    "director_of_photography",
    "writers",
    "producers",
    "music_composer",
    "status",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "runtime",
    "vote_average",
    "vote_count",
    "imdb_rating",
    "imdb_votes",
)

STRING_COLUMNS: tuple[str, ...] = (
    "title",
    "release_date",
    "original_language",
    "overview",
    "tagline",
    "genres",
    "keywords",
    "cast",
    "director",
    "imdb_id",
    "poster_path",
    "certification_us",
)


@dataclass(frozen=True)
class IndexBuildResult:
    """Summary returned after completing the offline index build."""

    total_raw_rows: int
    released_rows: int
    filtered_rows: int
    deduplicated_rows: int
    embedding_dim: int
    device: str
    parquet_path: str
    index_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_raw_csv(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Locate the raw Kaggle CSV file inside ``data/raw/``."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {raw_dir}. Place your Kaggle movie dataset CSV there."
        )
    if len(csv_files) > 1:
        names = ", ".join(p.name for p in csv_files)
        raise ValueError(
            f"Multiple CSV files found in {raw_dir} ({names}). Pass --csv explicitly."
        )
    return csv_files[0]


def _clean_string_series(series: pd.Series) -> pd.Series:
    """Normalize empty/whitespace-only strings to None without placeholder dashes."""
    def _clean_val(val: Any) -> str | None:
        if pd.isna(val):
            return None
        text = str(val).strip()
        if not text or text.lower() == "nan":
            return None
        return text

    return series.map(_clean_val)


def _split_delimited_items(value: str | None) -> list[str]:
    """Split pipe- or comma-delimited metadata fields cleanly."""
    if not value:
        return []
    sep = "|" if "|" in value else ","
    return [item.strip() for item in value.split(sep) if item.strip()]


def format_semantic_text(row: dict[str, Any]) -> str:
    """Build a clean semantic representation for one movie, skipping missing fields."""
    parts: list[str] = []

    title = row.get("title")
    if title and pd.notna(title):
        parts.append(f"Title: {str(title).strip()}")

    genres_raw = row.get("genres")
    if genres_raw and pd.notna(genres_raw):
        genres = ", ".join(_split_delimited_items(str(genres_raw)))
        if genres:
            parts.append(f"Genres: {genres}")

    keywords_raw = row.get("keywords")
    if keywords_raw and pd.notna(keywords_raw):
        keywords = ", ".join(
            [kw.strip() for kw in str(keywords_raw).replace("|", ", ").split(",") if kw.strip()]
        )
        if keywords:
            parts.append(f"Keywords: {keywords}")

    tagline = row.get("tagline")
    if tagline and pd.notna(tagline):
        parts.append(f"Tagline: {str(tagline).strip()}")

    overview = row.get("overview")
    if overview and pd.notna(overview):
        parts.append(f"Overview: {str(overview).strip()}")

    cast_raw = row.get("cast")
    if cast_raw and pd.notna(cast_raw):
        top_cast = _split_delimited_items(str(cast_raw))[:5]
        if top_cast:
            parts.append(f"Cast: {', '.join(top_cast)}")

    director = row.get("director")
    if director and pd.notna(director):
        parts.append(f"Director: {str(director).strip()}")

    return ". ".join(parts)


def compute_bayesian_norm_rating(df: pd.DataFrame) -> pd.Series:
    """Compute IMDb Bayesian Weighted Rating and min-max normalize to [0, 1]."""
    use_imdb = df["imdb_rating"].notna() & df["imdb_votes"].notna()
    rating = df["imdb_rating"].where(use_imdb, df["vote_average"]).astype("float64")
    votes = df["imdb_votes"].where(use_imdb, df["vote_count"]).astype("float64")

    valid_votes = votes.dropna()
    valid_ratings = rating.dropna()

    if valid_ratings.empty or valid_votes.empty:
        return pd.Series(np.full(len(df), 0.5, dtype="float64"), index=df.index)

    mean_rating = float(valid_ratings.mean())
    min_votes_threshold = float(valid_votes.quantile(0.70))

    r_filled = rating.fillna(mean_rating)
    v_filled = votes.fillna(0.0)
    denom = v_filled + min_votes_threshold

    weighted_rating = np.where(
        denom > 0,
        (v_filled / denom) * r_filled + (min_votes_threshold / denom) * mean_rating,
        mean_rating,
    )
    wr_series = pd.Series(weighted_rating, index=df.index, dtype="float64")

    wr_min = float(wr_series.min())
    wr_max = float(wr_series.max())
    if wr_max > wr_min:
        return ((wr_series - wr_min) / (wr_max - wr_min)).astype("float64")
    return pd.Series(np.full(len(df), 0.5, dtype="float64"), index=df.index)


def load_and_clean_movies(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the raw Kaggle CSV, prune columns, apply quality filters, and score ratings."""
    df = pd.read_csv(csv_path, encoding="utf-8", low_memory=False)
    df.columns = [str(col).lstrip("\ufeff").strip() for col in df.columns]
    total_raw_rows = len(df)

    # Drop any unnamed index columns first.
    unnamed_cols = [col for col in df.columns if col.lower().startswith("unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Use status ONLY to filter Released movies, then drop it.
    if "status" in df.columns:
        df = df[df["status"] == "Released"].copy()
    released_rows = len(df)

    # Explicitly drop noisy/redundant columns if present.
    cols_to_drop = [col for col in DROPPED_NOISY_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Guarantee exact column schema, keeping missing optional columns as NaN/None.
    for col in KEPT_SOURCE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[list(KEPT_SOURCE_COLUMNS)].copy()

    # Preserve NaN for missing numeric values and None for missing strings.
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in STRING_COLUMNS:
        df[col] = _clean_string_series(df[col])

    # Extract release_year and filter release_year >= 1980.
    parsed_dates = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = parsed_dates.dt.year
    df = df[df["release_year"].notna() & (df["release_year"] >= 1980)].copy()
    df["release_year"] = df["release_year"].astype("int64")

    # Drop rows with missing/empty overview or title.
    df = df[df["title"].notna() & df["overview"].notna()].copy()

    # Keep quality films with imdb_votes >= 50 OR vote_count >= 50.
    imdb_votes_cmp = df["imdb_votes"].fillna(0)
    tmdb_votes_cmp = df["vote_count"].fillna(0)
    df = df[(imdb_votes_cmp >= 50) | (tmdb_votes_cmp >= 50)].copy()
    filtered_rows = len(df)

    # Deduplicate by (title, release_year), keeping the row with highest vote count.
    df["_sort_votes"] = np.maximum(
        df["imdb_votes"].fillna(0.0),
        df["vote_count"].fillna(0.0),
    )
    df = df.sort_values(by="_sort_votes", ascending=False, kind="mergesort")
    df = df.drop_duplicates(subset=["title", "release_year"], keep="first")
    df = df.drop(columns=["_sort_votes"]).reset_index(drop=True)
    deduplicated_rows = len(df)

    df["norm_rating"] = compute_bayesian_norm_rating(df)

    stats = {
        "total_raw_rows": total_raw_rows,
        "released_rows": released_rows,
        "filtered_rows": filtered_rows,
        "deduplicated_rows": deduplicated_rows,
    }
    return df, stats


def _resolve_device() -> str:
    """Use CUDA automatically when available, otherwise fall back to CPU."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def build_index(
    csv_path: Path | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 128,
    model: Any | None = None,
) -> IndexBuildResult:
    """Run offline ETL, encode movie embeddings, and persist Parquet + FAISS IndexFlatIP."""
    resolved_csv = Path(csv_path) if csv_path is not None else find_raw_csv(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df, stats = load_and_clean_movies(resolved_csv)
    if df.empty:
        raise ValueError("No movies remained after filtering; cannot build an empty index.")

    semantic_texts = [format_semantic_text(rec) for rec in df.to_dict(orient="records")]

    device = _resolve_device()
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)

    embeddings = model.encode(
        semantic_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    vectors = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
    if vectors.ndim != 2 or vectors.shape[0] != len(df):
        raise RuntimeError(
            f"Unexpected embedding matrix shape {vectors.shape} for {len(df)} movies."
        )

    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    parquet_path = processed_dir / "movies.parquet"
    index_path = processed_dir / "movies.index"

    df.to_parquet(parquet_path, index=False)
    faiss.write_index(index, str(index_path))

    return IndexBuildResult(
        total_raw_rows=stats["total_raw_rows"],
        released_rows=stats["released_rows"],
        filtered_rows=stats["filtered_rows"],
        deduplicated_rows=stats["deduplicated_rows"],
        embedding_dim=dim,
        device=device,
        parquet_path=str(parquet_path),
        index_path=str(index_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build cleaned Parquet metadata and FAISS IndexFlatIP from raw Kaggle CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional explicit path to the raw CSV file (defaults to sole CSV in data/raw/).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing the raw CSV file.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Output directory for movies.parquet and movies.index.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Embedding encoding batch size.",
    )
    args = parser.parse_args()

    result = build_index(
        csv_path=args.csv,
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
    )
    print(
        "Index build complete:\n"
        f"  Raw rows:          {result.total_raw_rows:,}\n"
        f"  Released rows:     {result.released_rows:,}\n"
        f"  Quality filtered:  {result.filtered_rows:,}\n"
        f"  Deduplicated:      {result.deduplicated_rows:,}\n"
        f"  Embedding dim:     {result.embedding_dim} ({result.device})\n"
        f"  Parquet saved to:  {result.parquet_path}\n"
        f"  FAISS saved to:    {result.index_path}"
    )


if __name__ == "__main__":
    main()
