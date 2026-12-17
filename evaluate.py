"""Evaluate the recommenders and save the final model.

    python evaluate.py

Two kinds of evaluation:
  1. rating prediction - RMSE / MAE on held-out ratings
  2. top-10 ranking    - of the movies a user rated >= 4 in the test set,
                         how many show up in our top-10 list? (precision/recall@10)
Hyperparameters are picked on a validation split carved out of the training
data, so the test set is only touched once at the end.
"""

import json
import pickle
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recommender import (BiasBaseline, MatrixFactorization, Popularity, load_movielens,
                         split_per_user)

ROOT = Path(__file__).parent
K = 10


def rmse_mae(pred, true):
    err = np.asarray(pred) - np.asarray(true)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def ranking_metrics(recommend_fn, train, test, k=K, threshold=4.0):
    seen = train.groupby("userId")["movieId"].apply(set)
    liked = test[test.rating >= threshold].groupby("userId")["movieId"].apply(set)
    precisions, recalls, hits = [], [], 0
    for user, relevant in liked.items():
        recs = recommend_fn(user, seen.get(user, set()))[:k]
        n_hit = len(set(recs) & relevant)
        hits += n_hit > 0
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(relevant))
    return {"precision@10": float(np.mean(precisions)), "recall@10": float(np.mean(recalls)),
            "hit_rate@10": hits / len(liked)}


def main():
    ratings, movies, tags = load_movielens()
    print(f"{len(ratings):,} ratings | {ratings.userId.nunique()} users | {ratings.movieId.nunique():,} movies | "
          f"density {len(ratings) / (ratings.userId.nunique() * ratings.movieId.nunique()):.2%}")
    train, test = split_per_user(ratings, seed=42)
    sub_train, valid = split_per_user(train, seed=7)

    # --- hyperparameter search on the validation split ---
    print("\ngrid search (validation RMSE):")
    grid = {}
    for k, reg in product([50, 100], [0.05, 0.1, 0.15]):
        mf = MatrixFactorization(n_factors=k, reg=reg, n_epochs=40).fit(sub_train)
        grid[(k, reg)] = rmse_mae(mf.predict(valid.userId, valid.movieId), valid.rating)[0]
        print(f"  factors={k:<4} reg={reg:<5} RMSE={grid[(k, reg)]:.4f}")
    best_k, best_reg = min(grid, key=grid.get)
    print(f"best: factors={best_k}, reg={best_reg}")

    # popularity weight for ranking, also tuned on validation (by precision@10)
    mf_val = MatrixFactorization(n_factors=best_k, reg=best_reg, n_epochs=40).fit(sub_train)
    pw_scores = {}
    for w in [0.0, 0.2, 0.4, 0.6, 1.0]:
        fn = lambda u, seen, w=w: [m for m, _ in mf_val.recommend(u, seen, K, pop_weight=w)]  # noqa: E731
        pw_scores[w] = ranking_metrics(fn, sub_train, valid)["precision@10"]
        print(f"  pop_weight={w:<4} valid precision@10={pw_scores[w]:.4f}")
    best_w = max(pw_scores, key=pw_scores.get)
    print(f"best pop_weight: {best_w}")

    # --- final models on the full training split, evaluated once on test ---
    mean_pred = np.full(len(test), train.rating.mean())
    bias = BiasBaseline().fit(train)
    mf = MatrixFactorization(n_factors=best_k, reg=best_reg, n_epochs=40).fit(train, valid=test)
    pop = Popularity().fit(train)

    results = {"rating_prediction": {}, "ranking": {},
               "best_params": {"n_factors": best_k, "reg": best_reg, "pop_weight": best_w}}
    for name, pred in [("global_mean", mean_pred),
                       ("user_item_bias", bias.predict(test.userId, test.movieId)),
                       ("matrix_factorization", mf.predict(test.userId, test.movieId))]:
        r, m = rmse_mae(pred, test.rating)
        results["rating_prediction"][name] = {"rmse": round(r, 4), "mae": round(m, 4)}
        print(f"  {name:<22} RMSE {r:.4f}  MAE {m:.4f}")

    all_items = train.movieId.unique()
    rng = np.random.default_rng(0)
    counts = train.groupby("movieId").size()
    rankers = {
        "random": lambda u, seen: [m for m in rng.permutation(all_items) if m not in seen][:K],
        "popularity": lambda u, seen: pop.recommend(seen, K),
        "matrix_factorization": lambda u, seen: [m for m, _ in mf.recommend(u, seen, K)],
        # two ways to stop MF from recommending obscure movies:
        "mf_min20_ratings": lambda u, seen: [m for m, _ in mf.recommend(u, seen, K, min_ratings=20, counts=counts)],
        "mf_plus_popularity": lambda u, seen: [m for m, _ in mf.recommend(u, seen, K, pop_weight=best_w)],
    }
    print("\ntop-10 ranking:")
    for name, fn in rankers.items():
        res = ranking_metrics(fn, train, test)
        results["ranking"][name] = {m: round(v, 4) for m, v in res.items()}
        print(f"  {name:<22} " + "  ".join(f"{m} {v:.4f}" for m, v in res.items()))

    # --- plots + save ---
    (ROOT / "images").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(range(1, len(mf.history) + 1), mf.history, label="matrix factorization")
    ax.axhline(results["rating_prediction"]["user_item_bias"]["rmse"], color="gray", ls="--", label="bias baseline")
    ax.set(xlabel="epoch", ylabel="test RMSE", title="Matrix factorization training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "images" / "mf_training.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ratings.rating.value_counts().sort_index().plot.bar(ax=ax, color="#4a7ebb")
    ax.set(xlabel="rating", ylabel="count", title="Rating distribution")
    fig.tight_layout()
    fig.savefig(ROOT / "images" / "rating_distribution.png", dpi=120)

    # final model for the app / CLI: retrain on ALL ratings
    final = MatrixFactorization(n_factors=best_k, reg=best_reg, n_epochs=40).fit(ratings)
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "mf_model.pkl", "wb") as f:
        pickle.dump(final, f)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print("\nsaved models/mf_model.pkl and results.json")


if __name__ == "__main__":
    main()
