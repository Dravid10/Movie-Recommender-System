import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate import ranking_metrics  # noqa: E402
from recommender import (BiasBaseline, ContentModel, MatrixFactorization,  # noqa: E402
                         Popularity, find_movie, split_per_user)


def toy_ratings():
    """Two groups of users with opposite taste: users 1-3 love movies 10-12 and
    hate 20-22, users 4-6 the other way round."""
    rows = []
    for u in range(1, 7):
        for m in [10, 11, 12, 20, 21, 22]:
            likes_first = u <= 3
            good = (m < 20) == likes_first
            rows.append((u, m, 5.0 if good else 1.0))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating"])


def test_split_keeps_every_user_in_train():
    r = toy_ratings()
    train, test = split_per_user(r, test_frac=0.34, seed=0)
    assert set(train.userId) == set(r.userId)
    assert len(train) + len(test) == len(r)
    assert not set(map(tuple, train.values)) & set(map(tuple, test.values))


def test_bias_baseline_learns_item_effects():
    r = pd.DataFrame({"userId": [1, 2, 3, 1, 2, 3], "movieId": [1, 1, 1, 2, 2, 2],
                      "rating": [5, 5, 4, 1, 2, 1.0]})
    b = BiasBaseline(reg=0.1).fit(r)
    p = b.predict([1, 1], [1, 2])
    assert p[0] > 4 and p[1] < 2
    # unknown user / movie falls back to the global mean
    assert abs(b.predict([99], [99])[0] - r.rating.mean()) < 1e-9


def test_mf_learns_two_taste_groups():
    r = toy_ratings()
    # hide a different rating for each user and check MF fills them in
    movies = [10, 11, 12, 20, 21, 22]
    hidden = [(u, movies[u - 1]) for u in range(1, 7)]
    is_test = r.apply(lambda row: (row.userId, row.movieId) in hidden, axis=1)
    test, train = r[is_test], r[~is_test]
    mf = MatrixFactorization(n_factors=4, lr=0.05, reg=0.01, n_epochs=300, batch_size=8).fit(train)
    pred = mf.predict(test.userId, test.movieId)
    assert np.abs(pred - test.rating.to_numpy()).max() < 1.0


def test_recommend_excludes_seen():
    r = toy_ratings()
    mf = MatrixFactorization(n_factors=2, n_epochs=5).fit(r)
    recs = [m for m, _ in mf.recommend(1, seen={10, 11}, n=4)]
    assert 10 not in recs and 11 not in recs


def test_popularity_damping():
    r = pd.DataFrame({"userId": [1] + list(range(2, 12)) * 2, "movieId": [1] + [2] * 10 + [3] * 10,
                      "rating": [5.0] + [4.5] * 10 + [3.0] * 10})
    pop = Popularity(damping=10).fit(r)
    # one 5-star rating should NOT beat ten 4.5-star ratings
    assert pop.scores.index[0] == 2
    assert pop.recommend(n=1) == [2]


def test_content_model_finds_same_genre():
    movies = pd.DataFrame({"movieId": [1, 2, 3], "title": ["A (2000)", "B (2001)", "C (2002)"],
                           "genres": ["Animation|Children", "Animation|Children|Comedy", "Horror|Thriller"]})
    tags = pd.DataFrame({"userId": [1], "movieId": [1], "tag": ["pixar"]})
    sims = ContentModel().fit(movies, tags).similar_movies(1, n=2)
    assert sims[0][0] == 2


def test_find_movie():
    movies = pd.DataFrame({"movieId": [1, 2], "title": ["Toy Story (1995)", "Toy Story 2 (1999)"]})
    assert find_movie(movies, "toy story") == 1
    assert find_movie(movies, "Toy Story 2") == 2


def test_ranking_metrics_perfect_recommender():
    train = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [4.0]})
    test = pd.DataFrame({"userId": [1, 1], "movieId": [2, 3], "rating": [5.0, 4.0]})
    res = ranking_metrics(lambda u, seen: [2, 3], train, test, k=10)
    assert res["recall@10"] == 1.0 and res["hit_rate@10"] == 1.0
    assert res["precision@10"] == 0.2
