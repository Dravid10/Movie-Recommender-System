# Movie Recommender System

A movie recommender built on the MovieLens dataset. It has a **collaborative filtering** model (matrix factorization written in NumPy) and a **content-based** model (TF-IDF on genres and user tags), plus a Streamlit app where you pick movies you like and get recommendations.

The interesting part was the evaluation. The model with the best rating-prediction error was **terrible** at actually recommending things until I fixed how it ranks. Details below.

## Dataset

[MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/): 100,836 ratings (0.5–5 stars) from 610 users on 9,724 movies, plus 3,683 free-text tags. The user × movie matrix is only **1.7% filled**, which is the whole challenge of recommender systems.

## Models

| Model | Idea |
|---|---|
| Global mean | predict the average rating for everything (sanity baseline) |
| User + item bias | `mean + how generous this user is + how good this movie is` |
| **Matrix factorization** | `mean + b_user + b_movie + p_user · q_movie`, trained with mini-batch SGD + L2 (the "Funk SVD" from the Netflix Prize) |
| Popularity | damped mean rating × log(#ratings) |
| Content-based | cosine similarity of TF-IDF vectors built from genres + tags |

The matrix factorization is implemented from scratch in `recommender.py`. It is vectorised with `np.add.at` so a full epoch over 80k ratings takes about 0.2 s.

## Results

Each user's ratings are split 80/20, so every user appears in both train and test. Hyperparameters were chosen on a validation split taken out of the training data. The test set was used once at the end.

### Rating prediction (lower is better)

| Model | RMSE | MAE |
|---|---|---|
| Global mean | 1.045 | 0.828 |
| User + item bias | 0.873 | 0.673 |
| **Matrix factorization** (100 factors, reg 0.1) | **0.851** | **0.653** |

![training](images/mf_training.png)

### Top-10 recommendations

This is what a user actually sees. For each user I take the movies they rated ≥ 4 in the test set and check how many appear in the model's top 10 (out of ~8,800 unseen candidates).

| Recommender | Precision@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|
| Random | 0.002 | 0.001 | 2.0% |
| Popularity | 0.124 | 0.100 | 55.2% |
| Matrix factorization (raw scores) | 0.014 | 0.013 | 12.1% |
| MF, only movies with ≥ 20 ratings | 0.056 | 0.048 | 35.6% |
| **MF + popularity prior** | **0.132** | **0.108** | **57.3%** |

**What happened:** MF has the best RMSE, but sorted by predicted rating its top-10 is *worse than recommending popular movies*. It puts obscure films that a handful of people rated 5 stars at the top. Predicting a rating well and ranking well are different problems. Users also don't rate movies at random: they mostly watch and rate things they expect to like, so popular movies are much more likely to show up in anyone's test set.

Adding a small popularity prior (`score + 0.6 · log(1 + #ratings)`, with the 0.6 tuned on validation) fixes this. It beats pure popularity while still being personalised.

## Cold start

A new user has no ratings, so they have no user vector. `recommend_for_new_user` estimates one from a few liked movies with a small ridge regression against the (fixed) movie vectors. This is what the app uses.

```
$ python recommend.py --similar "Toy Story"
Similar (collaborative - people who liked it also liked):
   1. Aladdin (1992)
   2. Wallace & Gromit: The Wrong Trousers (1993)
   3. Toy Story 2 (1999)
   ...
Similar (content - genres + tags):
   1. Bug's Life, A (1998)
   2. Toy Story 2 (1999)
   ...
```

The two approaches complement each other. Content-based finds "same kind of movie", while collaborative finds "same audience". That's why Wallace & Gromit shows up on the collaborative side even though it doesn't share a single tag with Toy Story.

## Running it

```bash
pip install -r requirements.txt
python download_data.py        # ~3 MB
python evaluate.py             # grid search + evaluation + saves the final model (~1 min)
python recommend.py --user 1
python recommend.py --liked "Matrix, The" "Inception" "Interstellar"
streamlit run app.py
pytest tests
```

## Files

```
movie-recommender/
|-- recommender.py     # all the models
|-- evaluate.py        # tuning + offline evaluation
|-- recommend.py       # CLI
|-- app.py             # Streamlit app
|-- results.json       # numbers from the last evaluation run
|-- images/
`-- tests/
```

## Limitations / next steps

- With only 610 users, the cold-start recommendations lean towards "generally great movies" (Godfather, Pulp Fiction...) more than I'd like. More data, or a model trained directly for ranking (BPR, implicit ALS), should help.
- No time awareness. A random split lets the model "see the future"; a time-based split would be more realistic.
- The content model only uses genres and tags. Plot summaries with sentence embeddings would make it much better.
