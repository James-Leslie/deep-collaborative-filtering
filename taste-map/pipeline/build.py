import json
from pathlib import Path

import numpy as np
import pandas as pd
import umap

from pipeline.als import ALPHA, LAMBDA, artist_factors
from pipeline.genres import GENRES, genres_and_tags
from pipeline.lastfm import DATA, load_plays

SITE = Path(__file__).resolve().parents[1] / "site"
FACTOR_SCALE = 1000


def project(unit_factors: np.ndarray, dimensions: int) -> np.ndarray:
    points = umap.UMAP(
        n_components=dimensions,
        n_neighbors=20,
        min_dist=0.25,
        metric="cosine",
        random_state=7,
    ).fit_transform(unit_factors)
    points -= points.mean(0)
    return points / np.abs(points).max()


def main() -> None:
    plays = load_plays()
    factors = artist_factors(plays)
    unit = factors / np.linalg.norm(factors, axis=1, keepdims=True)
    flat, depth = project(unit, 2), project(unit, 3)
    genre, tags = genres_and_tags(plays.artist_ids)
    listeners = np.bincount(plays.artist, minlength=plays.n_artists)
    total_plays = np.bincount(plays.artist, weights=plays.playcount, minlength=plays.n_artists)
    details = pd.read_csv(DATA / "artists.csv").set_index("artistId").loc[plays.artist_ids]

    records = [
        {
            "n": name,
            "s": url.split("/music/")[-1],
            "l": int(listeners[i]),
            "p": int(total_plays[i]),
            "g": int(genre[i]),
            "t": tags[i],
            "a": [round(float(v), 4) for v in flat[i]],
            "b": [round(float(v), 4) for v in depth[i]],
            "f": [round(float(v) * FACTOR_SCALE) for v in factors[i]],
        }
        for i, (name, url) in enumerate(zip(details.name, details.url))
    ]
    lines = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in records)
    (SITE / "artists.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")
    (SITE / "model.json").write_text(
        json.dumps(
            {
                "users": int(plays.n_users),
                "alpha": ALPHA,
                "lambda": LAMBDA,
                "factorScale": FACTOR_SCALE,
                "genres": GENRES,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"{len(records)} artists from {plays.n_users} listeners written to {SITE}")


if __name__ == "__main__":
    main()
