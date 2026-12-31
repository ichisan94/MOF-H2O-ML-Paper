"""Strong-end boundary ties for Table S84. Run from the archive root."""
from math import ceil
import pandas as pd

scores = ['reg', 'cat9', 'tail', 'OM', 'ET']
records = []
for seed in range(21):
    frame = pd.read_csv(f'matched/{seed}.csv')
    other = pd.read_csv(f'new/full{seed}.csv')
    data = frame.merge(other, on='row', validate='one_to_one', sort=False)
    assert len(data) == len(frame) == len(other)
    assert data[['ref'] + scores].notna().all().all()
    for fraction in (0.01, 0.02, 0.05, 0.10):
        k = ceil(len(data) * fraction)
        # Keep the reference list fixed while varying the prediction tie order.
        ref = data.ref.rank(ascending=False, method='first') <= k
        for score in scores:
            x = data[score]
            boundary = x.nlargest(k).min()
            above, tied = x > boundary, x == boundary
            t, slots = int(tied.sum()), k - int(above.sum())
            pos, base = int((ref & tied).sum()), int((ref & above).sum())
            reported = int(ref.loc[x.nlargest(k, keep='first').index].sum())
            minimum = base + max(0, slots + pos - t)
            expected = base + slots * pos / t
            maximum = base + min(slots, pos)
            assert minimum <= reported <= maximum and minimum <= expected <= maximum
            records.append([seed, fraction, score, k, boundary, t, slots, pos,
                            reported, minimum, expected, maximum])

z = pd.DataFrame(records, columns=['seed','fraction','score','k','boundary','tied',
                                  'open','positives','reported','minimum','expected','maximum'])
z.to_csv('new/ties.csv', index=False)
# Seed 20 is the primary split. Report medians over the other 20 splits.
z = z[z.seed < 20].copy()
z['spread'] = z.maximum - z.minimum
metrics = ['reported','minimum','expected','maximum']
z[metrics] = z[metrics].div(z.k, axis=0)
g = z.groupby(['fraction','score'], sort=False)
summary = g[metrics].median()
summary['affected'] = g.spread.apply(lambda s: (s > 0).sum())
summary['largest_change'] = g.spread.max()
summary.to_csv('new/ties_summary.csv')
print(summary.to_string())
