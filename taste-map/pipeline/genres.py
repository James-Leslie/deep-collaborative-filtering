import re

import numpy as np
import pandas as pd

from pipeline.lastfm import DATA

GENRES = [
    "Rock",
    "Indie & alternative",
    "Pop",
    "Electronic",
    "Metal & hardcore",
    "Hip-hop, R&B & soul",
    "Folk, jazz & roots",
]
UNTAGGED = len(GENRES)

FIRST_MATCH_WINS = [
    (4, r"metal|hardcore|screamo|grindcore|deathcore|\bemo\b|thrash|doom|djent"),
    (5, r"hip-hop|hip hop|\brap\b|rnb|r&b|soul|funk|motown|urban|reggaeton"),
    (
        3,
        r"electro|techno|house|trance|ambient|idm|trip-hop|downtempo|chillout|synth"
        r"|industrial|ebm|dubstep|drum and bass|dnb|dance|darkwave|breakbeat|lounge"
        r"|disco|new age",
    ),
    (
        6,
        r"folk|jazz|blues|country|classical|acoustic|singer-songwriter|soundtrack"
        r"|world|latin|reggae|brazil|mpb|bossa|celtic|swing|americana|bluegrass"
        r"|instrumental|piano|composer|ska|samba|fado|flamenco|tango|opera",
    ),
    (
        1,
        r"indie|alternative|post-punk|new wave|shoegaze|post-rock|britpop|lo-fi"
        r"|dream pop|experimental|noise|math rock|goth|psychedelic|art rock"
        r"|krautrock|avant-garde",
    ),
    (2, r"\bpop\b|female vocalist|boy band|teen|diva|idol"),
    (0, r"rock|punk|grunge|progressive|rockabilly|glam"),
]
NOT_A_STYLE = re.compile(
    r"seen live|favou?rit|awesome|amazing|beautiful|sexy|love|cool|good|best|great"
    r"|albums i own|vocalist|^\d0s$|american|british|german|swedish|canadian|french"
    r"|^uk$|^usa$|cover|fun|catchy|hot|perfect|legend|genius"
)


def _genre_of(tag: str) -> int | None:
    for genre, pattern in FIRST_MATCH_WINS:
        if re.search(pattern, tag):
            return genre
    return None


def genres_and_tags(artist_ids: np.ndarray) -> tuple[np.ndarray, list[list[str]]]:
    applied = pd.read_csv(DATA / "user_tags.csv").merge(
        pd.read_csv(DATA / "tags.csv"), on="tagId"
    )
    applied = applied[applied.artistId.isin(artist_ids)]
    applied["tag"] = applied.tagValue.str.lower().str.strip()
    counts = applied.groupby(["artistId", "tag"]).size().rename("uses").reset_index()
    counts["genre"] = counts.tag.map(_genre_of)

    votes = (
        counts.dropna(subset="genre")
        .groupby(["artistId", "genre"])
        .uses.sum()
        .unstack(fill_value=0)
    )
    genre = pd.Series(UNTAGGED, index=artist_ids)
    genre.loc[votes.index] = votes.idxmax(axis=1).astype(int)

    styles = counts[~counts.tag.str.contains(NOT_A_STYLE)].sort_values(
        "uses", ascending=False
    )
    top = styles.groupby("artistId").tag.apply(lambda tags: tags.head(3).tolist())
    return genre.to_numpy(), [top.get(artist, []) for artist in artist_ids]
