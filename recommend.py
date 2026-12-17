"""Command line recommendations.

    python recommend.py --user 1                    # top 10 for an existing user
    python recommend.py --similar "Toy Story"       # movies like this one
    python recommend.py --liked "Matrix, The" "Inception" "Interstellar"   # cold start
"""

import argparse
import json
import pickle
from pathlib import Path

from recommender import ContentModel, find_movie, load_movielens

ROOT = Path(__file__).parent


def load_model():
    path = ROOT / "models" / "mf_model.pkl"
    if not path.exists():
        raise SystemExit("model not found - run `python evaluate.py` first")
    with open(path, "rb") as f:
        return pickle.load(f)


def pop_weight():
    res = ROOT / "results.json"
    return json.loads(res.read_text())["best_params"]["pop_weight"] if res.exists() else 0.6


def show(title, recs, movies):
    names = movies.set_index("movieId")["title"]
    print(f"\n{title}")
    for rank, (mid, score) in enumerate(recs, 1):
        print(f"  {rank:2d}. {names[mid]:<60} {score:6.3f}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--user", type=int)
    g.add_argument("--similar", type=str)
    g.add_argument("--liked", nargs="+")
    p.add_argument("-n", type=int, default=10)
    args = p.parse_args()

    ratings, movies, tags = load_movielens()
    mf = load_model()
    counts = ratings.groupby("movieId").size()
    names = movies.set_index("movieId")["title"]

    if args.user is not None:
        user_r = ratings[ratings.userId == args.user]
        if user_r.empty:
            raise SystemExit(f"user {args.user} not found (ids go from 1 to {ratings.userId.max()})")
        fav = user_r.sort_values("rating", ascending=False).head(5)
        print(f"user {args.user} rated {len(user_r)} movies. Favourites:")
        for _, row in fav.iterrows():
            print(f"  {row.rating:.1f}  {names[row.movieId]}")
        show("Recommended:", mf.recommend(args.user, set(user_r.movieId), args.n, pop_weight=pop_weight()), movies)

    elif args.similar:
        mid = find_movie(movies, args.similar)
        print(f"movie: {names[mid]}")
        show("Similar (collaborative - people who liked it also liked):",
             mf.similar_movies(mid, args.n, min_ratings=20, counts=counts), movies)
        show("Similar (content - genres + tags):",
             ContentModel().fit(movies, tags).similar_movies(mid, args.n), movies)

    else:
        liked = [(find_movie(movies, q), 5.0) for q in args.liked]
        print("you liked:", ", ".join(names[m] for m, _ in liked))
        show("You might also like:", mf.recommend_for_new_user(
            liked, args.n, pop_weight=0.2, min_ratings=10, counts=counts), movies)
        show("Closest to your picks (item similarity):",
             mf.similar_to_many([m for m, _ in liked], args.n, min_ratings=20, counts=counts), movies)


if __name__ == "__main__":
    main()
