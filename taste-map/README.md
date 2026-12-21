# taste-map

An interactive 2D and 3D map of 4,614 Last.fm artists. A matrix factorisation model
places artists by who listens to them. The page scores your picks in the browser as if
you were a new listener, lights up the artists that match, and ranks what to try next.

You need [mise](https://mise.jdx.dev). From the repo root:

```sh
mise trust && mise install
mise run taste-map:serve
```

| Command                       | What it does                                                           |
| ----------------------------- | ---------------------------------------------------------------------- |
| `mise run taste-map:serve`    | Builds the data files if they are stale, then serves the map           |
| `mise run taste-map:build`    | Trains on `data/lastfm` and writes the data files `site/` loads        |
| `mise run taste-map:evaluate` | Recall@20 for held-out listeners, against recommending what is popular |

The data is HetRec 2011: the top artists of 1,882 listeners, so nothing after early 2011.
