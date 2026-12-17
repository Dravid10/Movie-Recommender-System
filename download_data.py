"""Downloads MovieLens "latest-small" (100k ratings, 9.7k movies, 610 users).

Tries the official GroupLens zip first, then falls back to a GitHub mirror of
the same CSV files.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).parent / "data"
OFFICIAL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MIRROR = "https://raw.githubusercontent.com/smanihwr/ml-latest-small/master/"
FILES = ["ratings.csv", "movies.csv", "tags.csv", "links.csv"]


def main():
    DATA.mkdir(exist_ok=True)
    if all((DATA / f).exists() for f in FILES):
        print("data already downloaded")
        return
    try:
        print("downloading from grouplens.org ...")
        raw = urllib.request.urlopen(OFFICIAL, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for f in FILES:
                (DATA / f).write_bytes(z.read(f"ml-latest-small/{f}"))
    except Exception as e:  # noqa: BLE001
        print(f"official download failed ({e}), using GitHub mirror")
        for f in FILES:
            urllib.request.urlretrieve(MIRROR + f, DATA / f)
    print("done:", ", ".join(FILES))


if __name__ == "__main__":
    main()
