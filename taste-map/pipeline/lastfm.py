from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "lastfm"
MIN_LISTENERS = 3


@dataclass
class Plays:
    user: np.ndarray
    artist: np.ndarray
    weight: np.ndarray
    playcount: np.ndarray
    artist_ids: np.ndarray
    n_users: int

    @property
    def n_artists(self) -> int:
        return len(self.artist_ids)

    def of_users(self, users: np.ndarray) -> "Plays":
        rows = np.isin(self.user, users)
        return Plays(
            self.user[rows],
            self.artist[rows],
            self.weight[rows],
            self.playcount[rows],
            self.artist_ids,
            self.n_users,
        )


def load_plays() -> Plays:
    plays = pd.read_csv(DATA / "plays.csv")
    listeners = plays.groupby("artistId").userId.nunique()
    plays = plays[plays.artistId.isin(listeners[listeners >= MIN_LISTENERS].index)]
    user_codes, _ = pd.factorize(plays.userId, sort=True)
    artist_codes, artist_ids = pd.factorize(plays.artistId, sort=True)
    median = plays.groupby("userId").playcount.transform("median")
    weight = np.log2(1 + plays.playcount / median)
    return Plays(
        user_codes,
        artist_codes,
        weight.to_numpy(),
        plays.playcount.to_numpy(),
        np.asarray(artist_ids),
        user_codes.max() + 1,
    )
