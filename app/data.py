import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load dataset
df = kagglehub.dataset_load(
    KaggleDatasetAdapter.PANDAS,
    "cryptexcode/mpst-movie-plot-synopses-with-tags",
    "mpst_full_data.csv",
)
df = df.set_index("imdb_id")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Precompute embeddings and similarity matrix
synopsis_list = list(df["plot_synopsis"])
embeddings = model.encode(synopsis_list)
cosine_sim_matrix = cosine_similarity(embeddings)
cosine_sim_df = pd.DataFrame(cosine_sim_matrix, index=df.index, columns=df.index)


def get_most_similar_movies(imdb_id: str, n: int = 5) -> list[dict]:
    if imdb_id not in cosine_sim_df.index:
        raise ValueError(f"IMDb ID {imdb_id} not found")
    similar = (
        cosine_sim_df.loc[imdb_id].sort_values(ascending=False).head(n + 1).iloc[1:]
    )
    result: list[dict] = []
    for idx, score in similar.items():
        title = df.loc[idx, "title"]
        result.append({"imdb_id": idx, "title": title, "similarity": float(score)})
    return result


def search_movies_by_title(query: str, limit: int = 100) -> pd.DataFrame:
    if not query:
        return df[["title"]].head(limit)
    mask = df["title"].str.contains(query, case=False, na=False)
    return df.loc[mask, ["title"]].head(limit)


def get_movie_title(imdb_id: str) -> str:
    if imdb_id not in df.index:
        raise ValueError(f"IMDb ID {imdb_id} not found")
    return str(df.loc[imdb_id, "title"])
