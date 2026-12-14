"""ICC(1) and ICC(2) of school mean ESCS on observed data (reported in the Results, two-level paragraph). Needs the PISA data."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, ROOT + '/sens')
import numpy as np, pandas as pd
from sens_analysis import D
e = D.d.ESCS.to_numpy(float); g = D.sidx; ok = ~np.isnan(e); e = e[ok]; g = g[ok]
df = pd.DataFrame(dict(e=e, g=g)); k = df.groupby('g').size(); n = len(df); G = len(k)
gm = df.groupby('g').e.transform('mean'); msb = ((df.groupby('g').e.mean() - e.mean()) ** 2 * k).sum() / (G - 1); msw = ((e - gm) ** 2).sum() / (n - G)
k0 = (n - (k ** 2).sum() / n) / (G - 1)
print('ICC(1) =', round((msb - msw) / (msb + (k0 - 1) * msw), 3), ' ICC(2) =', round((msb - msw) / msb, 3), ' students per school =', round(len(D.w) / G, 1))
