"""Inter-rater agreement for the capability-profile ratings.

Usage:  python agreement.py <folder with rating_*.csv>  [--demo]

Computes Krippendorff's alpha for ordinal data (overall and per criterion),
the agreement of each rater with the published profiles in selection.py,
the median profile, and the entries with a two-level disagreement.
--demo generates three synthetic raters (published profile + random +-1 noise)
to show the output format; it is NOT data.
"""
import csv, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import selection as S  # noqa: E402

COLS = ['r1_model_needed', 'c2_performance', 'c3_coupling', 'c4_nonlinearity',
        'c5_uncertainty', 'c6_constraints', 'r7_compute_needed', 'c8_smoothness']
IDS = [m[0] for m in S.BASE]
PUB = np.array([m[8] for m in S.BASE], float)          # 23 x 8


def load(folder):
    raters = []
    for f in sorted(glob.glob(os.path.join(folder, 'rating_*.csv'))):
        M = np.full((len(IDS), len(COLS)), np.nan)
        with open(f, encoding='utf-8-sig') as fh:
            for row in csv.DictReader(fh):
                if row['method_id'] in IDS:
                    i = IDS.index(row['method_id'])
                    for j, c in enumerate(COLS):
                        v = row.get(c, '').strip()
                        if v in ('1', '2', '3'):
                            M[i, j] = int(v)
        raters.append((os.path.basename(f), M))
    return raters


def kalpha_ordinal(data):
    """Krippendorff's alpha, ordinal metric. data: raters x units (nan = missing)."""
    vals = np.array([1, 2, 3], float)
    units = [u[~np.isnan(u)] for u in data.T]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return np.nan
    # coincidence matrix
    o = np.zeros((3, 3))
    for u in units:
        m = len(u)
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[int(u[a]) - 1, int(u[b]) - 1] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    # ordinal distance
    d = np.zeros((3, 3))
    for c in range(3):
        for k in range(3):
            lo, hi = min(c, k), max(c, k)
            d[c, k] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[k]) / 2.0) ** 2
    Do = (o * d).sum() / n
    De = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return 1.0 - Do / De if De > 0 else np.nan


def report(raters):
    R = np.stack([M for _, M in raters])                 # raters x 23 x 8
    print("Raters:", ", ".join(n for n, _ in raters))
    a_all = kalpha_ordinal(R.reshape(len(raters), -1))
    print("\nKrippendorff alpha (ordinal), all entries: %.3f" % a_all)
    for j, c in enumerate(COLS):
        print("  %-20s alpha = %.3f" % (c, kalpha_ordinal(R[:, :, j])))
    print("\nAgreement with the published profiles (share of identical entries / within one level):")
    for (n, M) in raters:
        ok = ~np.isnan(M)
        same = np.mean(M[ok] == PUB[ok]); near = np.mean(np.abs(M[ok] - PUB[ok]) <= 1)
        print("  %-24s %.0f%% / %.0f%%" % (n, 100 * same, 100 * near))
    med = np.round(np.nanmedian(R, axis=0))
    print("\nEntries where the rater median differs from the published value:")
    for i, mid in enumerate(IDS):
        for j, c in enumerate(COLS):
            if med[i, j] != PUB[i, j]:
                print("  %-4s %-20s published %d  median %d" % (mid, c, PUB[i, j], med[i, j]))
    print("\nEntries with a two-level disagreement between raters:")
    rng_ = np.nanmax(R, axis=0) - np.nanmin(R, axis=0)
    for i, j in zip(*np.where(rng_ >= 2)):
        print("  %-4s %-20s ratings %s" % (IDS[i], COLS[j], R[:, i, j].tolist()))
    with open(os.path.join(HERE, 'median_profiles.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['method_id'] + COLS)
        for i, mid in enumerate(IDS):
            w.writerow([mid] + [int(v) for v in med[i]])
    print("\nwrote median_profiles.csv")


if __name__ == '__main__':
    if '--demo' in sys.argv:
        rng = np.random.default_rng(0)
        raters = []
        for k in range(3):
            M = PUB + rng.choice([-1, 0, 0, 0, 0, 1], PUB.shape)
            raters.append(('DEMO_rater%d (synthetic)' % (k + 1), np.clip(M, 1, 3)))
        report(raters)
    else:
        raters = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'ratings'))
        if len(raters) < 2:
            sys.exit("Need at least two rating_*.csv files.")
        report(raters)
