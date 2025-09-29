from fastapi import FastAPI

from .data import get_most_similar_movies


app = FastAPI()


@app.get("/")
def root():
    return {"message": "Hello from semantic-search-engine!"}


@app.get("/recommend/{imdb_id}")
def recommend(imdb_id: str, n: int = 5):
    try:
        return get_most_similar_movies(imdb_id, n)
    except ValueError as e:
        return {"error": str(e)}, 404
