import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path for absolute imports when run via `streamlit run app/ui.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data import (  # noqa: E402
    get_most_similar_movies,
    search_movies_by_title,
    get_movie_title,
)


try:
    import plotly.express as px
except Exception:
    px = None

st.set_page_config(page_title="Semantic Movie Search", layout="wide")
st.title("Semantic Movie Search")
st.caption("Search by title, pick a movie, and explore similar movies by plot.")


@st.cache_data(show_spinner=False)
def cached_search(query: str) -> pd.DataFrame:
    return search_movies_by_title(query, limit=200)


col_search, col_picker = st.columns([2, 3])
with col_search:
    query = st.text_input("Search title", placeholder="Type part of a movie title...")
    results_df = cached_search(query)
    st.write(f"Found {len(results_df)} matches")
    displayed_df = results_df.reset_index().rename(columns={"imdb_id": "IMDb ID"})
    st.dataframe(
        displayed_df,
        width="stretch",
        height=300,
        selection_mode="single-row",
        on_select="rerun",
        key="search_table",
    )

with col_picker:
    selected_imdb = None
    selection = (
        st.session_state.get("search_table", {}).get("selection", {}).get("rows", [])
    )
    if selection:
        selected_row = displayed_df.iloc[selection[0]]
        selected_imdb = (
            str(selected_row["IMDb ID"]) if "IMDb ID" in selected_row else None
        )
    st.caption("Tip: Click a row in the table to select the movie.")

st.divider()

if selected_imdb:
    title = get_movie_title(selected_imdb)
    st.subheader(f"Selected: {title} — {selected_imdb}")

    top_n = st.slider("Number of similar movies", 3, 20, 10)
    similar = get_most_similar_movies(selected_imdb, n=top_n)

    sim_df = pd.DataFrame(similar)
    st.write("Similar movies")
    st.dataframe(sim_df, width="stretch", height=300)

    # Plot similarity scores if plotly is available
    if px is not None:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            fig = px.bar(
                sim_df,
                x="title",
                y="similarity",
                title="Similarity Scores",
                labels={"title": "Movie", "similarity": "Cosine Similarity"},
            )
            fig.update_layout(xaxis_tickangle=-45, height=400)
            st.plotly_chart(fig, config={"responsive": True, "displaylogo": False})
        with chart_col2:
            # Optionally a scatter to show distribution (index on x just for order)
            sim_df_plot = sim_df.reset_index().rename(columns={"index": "rank"})
            fig2 = px.scatter(
                sim_df_plot,
                x="rank",
                y="similarity",
                hover_name="title",
                title="Similarity Distribution",
            )
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, config={"responsive": True, "displaylogo": False})
    else:
        st.warning(
            "Plotly is not installed. Install it to see charts: `uv add plotly`",
            icon="⚠️",
        )
else:
    st.info("Use the search box to find and select a movie.")
