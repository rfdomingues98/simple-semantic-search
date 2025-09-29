# Semantic Search Engine

This project is a simple semantic search engine for movies based on their plot synopses. It uses embeddings from Sentence Transformers to compute similarities between movie plots.

## Features

- Search movies by title
- Find similar movies based on plot similarity
- Streamlit UI for interactive exploration
- FastAPI backend for recommendations

## Installation

1. Clone the repository:
   ```
   git clone <repo-url>
   cd semantic-search-engine
   ```

2. Install dependencies using uv:
   ```
   uv sync
   ```

## Usage

### Running the Streamlit UI

```
streamlit run app/ui.py
```

Open http://localhost:8501 in your browser.

### Running the FastAPI Server

```
uvicorn app.main:app --reload
```

- Access the API at http://localhost:8000
- Recommendations: http://localhost:8000/recommend/{imdb_id}?n=5

## Development

- `main.ipynb`: Prototyping notebook for data loading, embedding computation, and similarity functions.
- `app/data.py`: Core data loading and similarity computation.
- `app/ui.py`: Streamlit user interface.
- `app/main.py`: FastAPI application.

## Dataset

Uses the MPST movie plot synopses dataset from Kaggle.

## Technologies

- Python 3.13+
- Sentence Transformers
- scikit-learn
- Streamlit
- FastAPI
- Pandas
- Plotly (optional for charts in UI)

This project was built as a learning experience for semantic search and RAG concepts, keeping implementations simple.
