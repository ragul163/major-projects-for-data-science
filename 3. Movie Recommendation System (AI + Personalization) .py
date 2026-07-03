import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split as surprise_split, GridSearchCV
from surprise import accuracy


# 1. Load Data

movies = pd.read_csv("movies.csv")   # movieId, title, genres
ratings = pd.read_csv("ratings.csv") # userId, movieId, rating, timestamp

print(f"Movies: {movies.shape}, Ratings: {ratings.shape}")


# PART A: CONTENT-BASED FILTERING


# Clean genres (pipe-separated -> space-separated for TF-IDF)
movies["genres_clean"] = movies["genres"].str.replace("|", " ", regex=False)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres_clean"])

# Cosine similarity between all movies
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

movie_indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

def content_based_recommend(title, top_n=10):
    """Recommend movies similar to given title based on genre similarity."""
    if title not in movie_indices:
        return f"'{title}' not found in dataset."
    idx = movie_indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # skip itself
    movie_idx = [i[0] for i in sim_scores]
    return movies["title"].iloc[movie_idx].tolist()

print("\nContent-based recs for 'Toy Story (1995)':")
print(content_based_recommend("Toy Story (1995)"))


# PART B: COLLABORATIVE FILTERING (Matrix Factorization - SVD)


reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)

trainset, testset = surprise_split(data, test_size=0.2, random_state=42)

# Hyperparameter tuning for SVD
param_grid = {
    "n_factors": [50, 100, 150],
    "n_epochs": [20, 30],
    "lr_all": [0.002, 0.005],
    "reg_all": [0.02, 0.1]
}

gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=3, n_jobs=-1)
gs.fit(data)

print(f"\nBest RMSE: {gs.best_score['rmse']:.4f}")
print(f"Best params: {gs.best_params['rmse']}")

# Train final SVD model with best params
best_params = gs.best_params["rmse"]
svd = SVD(**best_params, random_state=42)
svd.fit(trainset)

preds = svd.test(testset)
print(f"Test RMSE: {accuracy.rmse(preds):.4f}")
print(f"Test MAE: {accuracy.mae(preds):.4f}")

def collaborative_recommend(user_id, top_n=10):
    """Recommend top-N unseen movies for a user based on predicted rating."""
    all_movie_ids = movies["movieId"].unique()
    seen = ratings[ratings["userId"] == user_id]["movieId"].tolist()
    unseen = [m for m in all_movie_ids if m not in seen]

    predictions = [(m, svd.predict(user_id, m).est) for m in unseen]
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_movie_ids = [m[0] for m in predictions[:top_n]]

    return movies[movies["movieId"].isin(top_movie_ids)]["title"].tolist()

print(f"\nCollaborative recs for user 1:")
print(collaborative_recommend(user_id=1))


# PART C: HYBRID MODEL


def hybrid_recommend(user_id, title, top_n=10, content_weight=0.4, collab_weight=0.6):
    """
    Combine content-based similarity + collaborative predicted rating
    into a single hybrid score.
    """
    if title not in movie_indices:
        return f"'{title}' not found in dataset."

    idx = movie_indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))

    hybrid_scores = []
    for movie_idx, sim in sim_scores:
        movie_id = movies.iloc[movie_idx]["movieId"]
        if movie_id in ratings[ratings["userId"] == user_id]["movieId"].values:
            continue  # skip already-rated movies
        pred_rating = svd.predict(user_id, movie_id).est
        # Normalize predicted rating to 0-1 scale (rating is 0.5-5.0)
        norm_rating = (pred_rating - 0.5) / (5.0 - 0.5)
        score = content_weight * sim + collab_weight * norm_rating
        hybrid_scores.append((movie_idx, score))

    hybrid_scores = sorted(hybrid_scores, key=lambda x: x[1], reverse=True)[:top_n]
    top_idx = [i[0] for i in hybrid_scores]
    return movies["title"].iloc[top_idx].tolist()

print(f"\nHybrid recs for user 1 based on 'Toy Story (1995)':")
print(hybrid_recommend(user_id=1, title="Toy Story (1995)"))