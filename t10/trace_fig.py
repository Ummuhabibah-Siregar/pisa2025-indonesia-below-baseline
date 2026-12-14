import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import glob, pickle, numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Inter'})
V = ['ESCS', 'BELONG', 'FEELSAFE', 'FAMSUP', 'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO', 'SKIPDAY', 'SKIPCLS']
L = {'id': ['ESCS', 'Rasa memiliki', 'Rasa aman', 'Dukungan keluarga', 'Adaptabilitas kognitif', 'Regulasi diri', 'Kesenangan memecahkan masalah', 'Rasa ingin tahu', 'Bolos sehari', 'Bolos sebagian pelajaran'],
     'en': ['ESCS', 'Sense of belonging', 'Feeling safe', 'Family support', 'Cognitive adaptability', 'Self-regulation', 'Enjoyment of problem solving', 'Curiosity', 'Skipped a day', 'Skipped classes']}
R = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(ROOT + '/t4/pilot_summary/pilot/pmm_pv1_m*.pkl'))]
for lang in ('id', 'en'):
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.5), sharex=True)
    for ax, (ci, c) in zip(axes.ravel(), enumerate(V)):
        arr = np.array([r['trace'][1:, ci, 0] for r in R])
        for ch in arr: ax.plot(np.arange(1, arr.shape[1] + 1), ch, lw=0.6, alpha=0.7)
        ax.set_title(L[lang][ci], fontsize=9); ax.tick_params(labelsize=7)
    fig.supxlabel('Siklus' if lang == 'id' else 'Cycle', fontsize=9); fig.supylabel('Rata-rata nilai imputasi' if lang == 'id' else 'Mean of imputed values', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{ROOT}/t10/FigA1_{lang}.png', dpi=200); plt.close(fig)
print(len(R))
