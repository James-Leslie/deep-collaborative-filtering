import numpy as np

from pipeline.als import artist_factors, fold_in
from pipeline.lastfm import load_plays

TOP = 20
FEW_LIKES = 8


def main() -> None:
    plays = load_plays()
    rng = np.random.default_rng(1)
    held_out = rng.choice(plays.n_users, plays.n_users // 5, replace=False)
    training = plays.of_users(np.setdiff1d(np.arange(plays.n_users), held_out))
    factors = artist_factors(training)
    popularity = np.bincount(training.artist, minlength=plays.n_artists).astype(float)

    recall = {"model": {"few": [], "half": []}, "popular": {"few": [], "half": []}}
    for user in held_out:
        theirs = rng.permutation(plays.artist[plays.user == user])
        if len(theirs) < 2 * FEW_LIKES:
            continue
        half = len(theirs) // 2
        hidden = set(theirs[half:].tolist())
        for given_name, given in (("few", theirs[:FEW_LIKES]), ("half", theirs[:half])):
            for name, scores in (
                ("model", factors @ fold_in(factors, given)),
                ("popular", popularity.copy()),
            ):
                scores[given] = -np.inf
                top = np.argpartition(-scores, TOP)[:TOP]
                recall[name][given_name].append(len(hidden & set(top.tolist())) / TOP)

    print(f"Recall@{TOP} over {len(recall['model']['few'])} held-out listeners")
    for name, by_given in recall.items():
        print(
            f"  {name:8} from {FEW_LIKES} likes {np.mean(by_given['few']):.3f}"
            f"   from half their artists {np.mean(by_given['half']):.3f}"
        )


if __name__ == "__main__":
    main()
