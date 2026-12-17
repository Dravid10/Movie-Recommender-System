import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"


def load_movielens(data_dir=DATA):
    if not (Path(data_dir) / "ratings.csv").exists():
        raise SystemExit("data not found - run `python download_data.py` first")
    ratings = pd.read_csv(Path(data_dir) / "ratings.csv")
    movies = pd.read_csv(Path(data_dir) / "movies.csv")
    tags = pd.read_csv(Path(data_dir) / "tags.csv")
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$").astype(float)
    return ratings, movies, tags


def split_per_user(ratings, test_frac=0.2, seed=42):
    """Hold out a random 20% of EACH user's ratings. A plain random split
    could leave some users with nothing in train."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(ratings), dtype=bool)
    for _, idx in ratings.groupby("userId").indices.items():
        n_test = int(round(len(idx) * test_frac))
        is_test[rng.choice(idx, n_test, replace=False)] = True
    return ratings[~is_test].reset_index(drop=True), ratings[is_test].reset_index(drop=True)


class IdMap:
    """movieId / userId -> 0..n-1 index and back."""

    def __init__(self, ids):
        self.ids = np.array(sorted(set(ids)))
        self.index = {v: i for i, v in enumerate(self.ids)}

    def __len__(self):
        return len(self.ids)

    def encode(self, values):
        return np.array([self.index.get(v, -1) for v in values])


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class Popularity:
    """Recommends the movies with the highest damped mean rating.

    Damping (a.k.a. Bayesian average) pulls movies with few ratings towards
    the global mean, otherwise the top list is full of movies with one 5-star
    rating."""

    def __init__(self, damping=10):
        self.damping = damping

    def fit(self, ratings):
        mu = ratings["rating"].mean()
        g = ratings.groupby("movieId")["rating"].agg(["sum", "count"])
        self.scores = ((g["sum"] + self.damping * mu) / (g["count"] + self.damping)).sort_values(ascending=False)
        # for ranking I use number of ratings * damped mean: "popular AND liked"
        self.rank_scores = (self.scores * np.log1p(g["count"])).sort_values(ascending=False)
        return self

    def recommend(self, seen=(), n=10):
        seen = set(seen)
        return [m for m in self.rank_scores.index if m not in seen][:n]


class BiasBaseline:
    """rating ~ global_mean + user_bias + item_bias, fitted with a few
    rounds of regularised alternating least squares."""

    def __init__(self, reg=10.0, n_iter=10):
        self.reg, self.n_iter = reg, n_iter

    def fit(self, ratings):
        self.users, self.items = IdMap(ratings.userId), IdMap(ratings.movieId)
        u, i = self.users.encode(ratings.userId), self.items.encode(ratings.movieId)
        r = ratings["rating"].to_numpy(float)
        self.mu = r.mean()
        self.bu, self.bi = np.zeros(len(self.users)), np.zeros(len(self.items))
        for _ in range(self.n_iter):
            res = r - self.mu - self.bu[u]
            self.bi = np.bincount(i, res, len(self.items)) / (np.bincount(i, minlength=len(self.items)) + self.reg)
            res = r - self.mu - self.bi[i]
            self.bu = np.bincount(u, res, len(self.users)) / (np.bincount(u, minlength=len(self.users)) + self.reg)
        return self

    def predict(self, user_ids, movie_ids):
        u, i = self.users.encode(user_ids), self.items.encode(movie_ids)
        bu = np.where(u >= 0, self.bu[u], 0)
        bi = np.where(i >= 0, self.bi[i], 0)
        return np.clip(self.mu + bu + bi, 0.5, 5.0)


# ---------------------------------------------------------------------------
# Matrix factorisation (collaborative filtering)
# ---------------------------------------------------------------------------

class MatrixFactorization:
    """Biased matrix factorisation (the "Funk SVD" from the Netflix prize):

        r_hat(u, i) = mu + b_u + b_i + p_u . q_i

    trained with mini-batch SGD on the squared error + L2 regularisation.
    Each movie ends up with a latent vector q_i - movies that the same people
    like get similar vectors, which is also what `similar_movies` uses.
    """

    def __init__(self, n_factors=50, lr=0.01, reg=0.05, n_epochs=40, batch_size=256, seed=0):
        self.k, self.lr, self.reg = n_factors, lr, reg
        self.n_epochs, self.batch_size, self.seed = n_epochs, batch_size, seed
        self.history = []

    def fit(self, ratings, valid=None, verbose=False):
        rng = np.random.default_rng(self.seed)
        self.users, self.items = IdMap(ratings.userId), IdMap(ratings.movieId)
        u = self.users.encode(ratings.userId)
        i = self.items.encode(ratings.movieId)
        r = ratings["rating"].to_numpy(float)
        self.mu = r.mean()
        nu, ni = len(self.users), len(self.items)
        self.log_counts = np.log1p(np.bincount(i, minlength=ni))
        self.P = rng.normal(0, 0.1, (nu, self.k))
        self.Q = rng.normal(0, 0.1, (ni, self.k))
        self.bu, self.bi = np.zeros(nu), np.zeros(ni)

        for epoch in range(self.n_epochs):
            order = rng.permutation(len(r))
            for start in range(0, len(r), self.batch_size):
                b = order[start:start + self.batch_size]
                ub, ib = u[b], i[b]
                pu, qi = self.P[ub], self.Q[ib]
                err = r[b] - (self.mu + self.bu[ub] + self.bi[ib] + (pu * qi).sum(1))
                # np.add.at so that repeated users/items in a batch add up correctly
                np.add.at(self.bu, ub, self.lr * (err - self.reg * self.bu[ub]))
                np.add.at(self.bi, ib, self.lr * (err - self.reg * self.bi[ib]))
                np.add.at(self.P, ub, self.lr * (err[:, None] * qi - self.reg * pu))
                np.add.at(self.Q, ib, self.lr * (err[:, None] * pu - self.reg * qi))
            if valid is not None:
                rmse = np.sqrt(np.mean((self.predict(valid.userId, valid.movieId) - valid.rating) ** 2))
                self.history.append(rmse)
                if verbose:
                    print(f"  epoch {epoch + 1:2d}  valid RMSE {rmse:.4f}")
        return self

    def predict(self, user_ids, movie_ids):
        u, i = self.users.encode(user_ids), self.items.encode(movie_ids)
        known_u, known_i = u >= 0, i >= 0
        pred = np.full(len(u), self.mu)
        pred += np.where(known_u, self.bu[u], 0) + np.where(known_i, self.bi[i], 0)
        both = known_u & known_i
        pred[both] += (self.P[u[both]] * self.Q[i[both]]).sum(1)
        return np.clip(pred, 0.5, 5.0)

    def score_all(self, user_id):
        u = self.users.index[user_id]
        return self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]

    def recommend(self, user_id, seen=(), n=10, pop_weight=0.0, min_ratings=None, counts=None):
        """Top-n unseen movies for a known user.

        pop_weight adds pop_weight * log(1 + n_ratings) to each score. Pure MF
        is trained to predict ratings, not to rank, and on its own it pushes
        obscure movies with a few high ratings to the top. A small popularity
        prior fixes most of that (see README for the numbers)."""
        scores = self.score_all(user_id) + pop_weight * self.log_counts
        return self._top(scores, seen, n, min_ratings, counts)

    def recommend_for_new_user(self, liked, n=10, pop_weight=0.0, min_ratings=None, counts=None):
        """Cold start: estimate a user vector from a few rated movies by solving
        a small ridge regression against the (fixed) movie vectors."""
        idx = [self.items.index[m] for m, _ in liked if m in self.items.index]
        if not idx:
            raise ValueError("none of those movies are in the model")
        y = np.array([r for m, r in liked if m in self.items.index]) - self.mu - self.bi[idx]
        Q = self.Q[idx]
        p = np.linalg.solve(Q.T @ Q + 0.1 * np.eye(self.k), Q.T @ y)
        scores = self.mu + self.bi + self.Q @ p + pop_weight * self.log_counts
        return self._top(scores, [m for m, _ in liked], n, min_ratings, counts)

    def similar_movies(self, movie_id, n=10, min_ratings=None, counts=None):
        return self.similar_to_many([movie_id], n, min_ratings, counts)

    def similar_to_many(self, movie_ids, n=10, min_ratings=None, counts=None):
        """Average cosine similarity (in latent space) to a set of movies."""
        Qn = normalize(self.Q)
        idx = [self.items.index[m] for m in movie_ids if m in self.items.index]
        sims = Qn @ Qn[idx].mean(axis=0)
        return self._top(sims, movie_ids, n, min_ratings, counts)

    def _top(self, scores, exclude, n, min_ratings, counts):
        scores = scores.copy()
        ex = [self.items.index[m] for m in exclude if m in self.items.index]
        scores[ex] = -np.inf
        if min_ratings and counts is not None:
            c = counts.reindex(self.items.ids).fillna(0).to_numpy()
            scores[c < min_ratings] = -np.inf
        top = np.argsort(-scores)[:n]
        return [(int(self.items.ids[t]), float(scores[t])) for t in top]


# ---------------------------------------------------------------------------
# Content based
# ---------------------------------------------------------------------------

class ContentModel:
    """Movie similarity from genres + user tags (TF-IDF + cosine).

    Useful for brand-new or rarely rated movies where collaborative filtering
    has nothing to go on."""

    def fit(self, movies, tags):
        tag_text = (tags.assign(tag=tags["tag"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
                                .str.replace(" ", "_"))
                    .groupby("movieId")["tag"].apply(" ".join))
        genre_text = movies.set_index("movieId")["genres"].str.replace("|", " ").str.replace("-", "_")
        # genres repeated twice so they count a bit more than the free-form tags
        docs = (genre_text + " " + genre_text + " " + tag_text.reindex(genre_text.index).fillna(""))
        self.movie_ids = docs.index.to_numpy()
        self.index = {m: k for k, m in enumerate(self.movie_ids)}
        self.X = TfidfVectorizer(token_pattern=r"[^ ]+").fit_transform(docs)
        return self

    def similar_movies(self, movie_id, n=10):
        k = self.index[movie_id]
        sims = (self.X @ self.X[k].T).toarray().ravel()
        sims[k] = -1
        top = np.argsort(-sims)[:n]
        return [(int(self.movie_ids[t]), float(sims[t])) for t in top]


def find_movie(movies, query):
    """Case-insensitive title search, prefers exact-ish matches."""
    q = query.lower().strip()
    hits = movies[movies["title"].str.lower().str.contains(re.escape(q))]
    if hits.empty:
        raise ValueError(f"no movie matching '{query}'")
    exact = hits[hits["title"].str.lower().str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True) == q]
    return int((exact if not exact.empty else hits).iloc[0]["movieId"])
