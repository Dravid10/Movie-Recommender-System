"""Streamlit front-end.   streamlit run app.py"""

import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from recommender import ContentModel, load_movielens

ROOT = Path(__file__).parent
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


@st.cache_resource
def load_everything():
    ratings, movies, tags = load_movielens()
    with open(ROOT / "models" / "mf_model.pkl", "rb") as f:
        mf = pickle.load(f)
    content = ContentModel().fit(movies, tags)
    counts = ratings.groupby("movieId").size()
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    return ratings, movies, mf, content, counts, stats


if not (ROOT / "models" / "mf_model.pkl").exists():
    st.error("Run `python download_data.py` and `python evaluate.py` first.")
    st.stop()

ratings, movies, mf, content, counts, stats = load_everything()
titles = movies.set_index("movieId")["title"]
genres = movies.set_index("movieId")["genres"]
popular = counts.sort_values(ascending=False).index[:3000]
title_to_id = {titles[m]: m for m in popular}


def show_table(recs, score_name):
    df = pd.DataFrame(recs, columns=["movieId", score_name])
    df["Title"] = df.movieId.map(titles)
    df["Genres"] = df.movieId.map(genres).str.replace("|", ", ")
    df["Avg rating"] = df.movieId.map(stats["mean"]).round(2)
    df["# ratings"] = df.movieId.map(stats["count"]).fillna(0).astype(int)
    st.dataframe(df[["Title", "Genres", "Avg rating", "# ratings", score_name]].round(3),
                 hide_index=True, width="stretch")


st.title("🎬 Movie Recommender")
st.caption("Matrix factorization + content-based filtering on MovieLens (100k ratings, 610 users)")

tab1, tab2 = st.tabs(["Recommend for me", "Find similar movies"])

with tab1:
    picks = st.multiselect("Pick a few movies you like (3+ works best)", list(title_to_id),
                           default=["Matrix, The (1999)", "Inception (2010)"])
    n = st.slider("How many recommendations", 5, 25, 10)
    if picks:
        ids = [title_to_id[t] for t in picks]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Your taste profile")
            st.caption("Fits a user vector to your picks, then scores every movie")
            show_table(mf.recommend_for_new_user([(m, 5.0) for m in ids], n, pop_weight=0.2,
                                                 min_ratings=10, counts=counts), "score")
        with c2:
            st.subheader("Closest to your picks")
            st.caption("Average similarity to your picks in the learned movie space")
            show_table(mf.similar_to_many(ids, n, min_ratings=20, counts=counts), "similarity")

with tab2:
    title = st.selectbox("Movie", list(title_to_id), index=list(title_to_id).index("Toy Story (1995)"))
    mid = title_to_id[title]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("People who liked it also liked")
        show_table(mf.similar_movies(mid, 10, min_ratings=20, counts=counts), "similarity")
    with c2:
        st.subheader("Similar genres & tags")
        show_table(content.similar_movies(mid, 10), "similarity")
