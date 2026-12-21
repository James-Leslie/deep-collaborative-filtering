import numpy as np

from pipeline.lastfm import Plays

FACTORS = 32
ALPHA = 5.0
LAMBDA = 10.0
ITERATIONS = 20


def _solve_side(fixed, rows, cols, weight, n_rows):
    order = np.argsort(rows, kind="stable")
    rows, cols, weight = rows[order], cols[order], weight[order]
    starts = np.searchsorted(rows, np.arange(n_rows + 1))
    gram = fixed.T @ fixed + LAMBDA * np.eye(FACTORS)
    solved = np.zeros((n_rows, FACTORS))
    for row in range(n_rows):
        start, end = starts[row], starts[row + 1]
        if start == end:
            continue
        seen = fixed[cols[start:end]]
        confidence = ALPHA * weight[start:end]
        solved[row] = np.linalg.solve(
            gram + (seen * confidence[:, None]).T @ seen,
            ((1 + confidence)[:, None] * seen).sum(0),
        )
    return solved


def artist_factors(plays: Plays, seed: int = 0) -> np.ndarray:
    artists = np.random.default_rng(seed).normal(0, 0.1, (plays.n_artists, FACTORS))
    for _ in range(ITERATIONS):
        users = _solve_side(artists, plays.user, plays.artist, plays.weight, plays.n_users)
        artists = _solve_side(users, plays.artist, plays.user, plays.weight, plays.n_artists)
    return artists


def fold_in(artists: np.ndarray, liked: np.ndarray) -> np.ndarray:
    seen = artists[liked]
    return np.linalg.solve(
        artists.T @ artists + LAMBDA * np.eye(FACTORS) + ALPHA * seen.T @ seen,
        (1 + ALPHA) * seen.sum(0),
    )
