"""What a window probe's printed board score allows: the likelihood of the score for each count of molecules.

A window probe submits a molecule's ranked candidates at 25 places in a random order (`pipeline/submission.py --probe
window-26-50`). Each scored molecule with the answer in the window then adds 1/k to the sum, k uniform on 1 to 25, and
the board prints sum / N to three decimals. This prints, for each printed score and each N, the likelihood of that
score for T = 0 to 15 such molecules, the counts that can print it at all, and the range of T under a flat prior.
Monte Carlo, 2,000,000 draws per T, seed 0; it reads no data.

    .venv/bin/python -I -B pipeline/results/board_probes/window_likelihood.py
"""
import numpy as np

DRAWS = 2_000_000
SCORES = (0.000, 0.004)  # the printed scores of the windows 26 to 50 and 51 to 75 (30 November 2026)
SCORED = (120, 124, 128)  # the public board scores about 31% of about 400 molecules; the count is not published


def main():
    rng = np.random.default_rng(0)
    for score in SCORES:
        for n in SCORED:
            like = []
            for t in range(16):
                s = (1.0 / rng.integers(1, 26, size=(DRAWS, t))).sum(axis=1) / n if t else np.zeros(1)
                like.append(float(((s >= score - 0.0005) & (s < score + 0.0005)).mean()))
            like = np.array(like)
            post = like / like.sum()
            cum = post.cumsum()
            lo, hi = int(np.searchsorted(cum, 0.05)), int(np.searchsorted(cum, 0.95))
            shown = " ".join(f"{t}:{x:.3f}" for t, x in enumerate(like) if x > 0.0005)
            print(f"score {score:.3f}, {n} molecules scored: likelihood by count {shown}")
            can = [t for t in range(41) if t / n >= score - 0.0005 and t / 25 / n < score + 0.0005]  # all at place 1; all at place 25
            print(f"    possible for {can[0]} to {can[-1]} molecules; flat prior on 0 to 15: most likely {int(post.argmax())}, "
                  f"90% range {lo} to {hi}")


if __name__ == "__main__":
    main()
