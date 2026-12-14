import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd, pickle, sys
sys.path.insert(0,ROOT + '/main'); import analysis_v2 as A
plt.rcParams.update({'font.family': 'Inter', 'font.size': 9, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#0b0b0b', 'axes.linewidth': 0.8})
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'; CAT3 = ['#2a78d6', '#eb6834', '#1baf7a']
s = pickle.load(open('supp_fast.pkl', 'rb')); F = A.FULL
LANG = sys.argv[1]
if LANG == 'en':
    blocksdef = [('Student dispositions', ['CURIO', 'SELFREG', 'COGABIL', 'ENPROBS']), ('School and family engagement', ['BELONG', 'FEELSAFE', 'FAMSUP', 'SKIP_DAY_1-2x', 'SKIP_CLASS_1-2x']),
                 ('School conditions', ['SCH_ESCS', 'LOC_CITY', 'CERT_TEACH']), ('Controls', ['ESCS', 'MALE'])]
    lab = {'CURIO': 'Curiosity', 'SELFREG': 'Self-regulation', 'COGABIL': 'Cognitive adaptability', 'ENPROBS': 'Enjoyment of problem solving', 'BELONG': 'Sense of belonging', 'FEELSAFE': 'Feeling safe', 'FAMSUP': 'Family support', 'SKIP_DAY_1-2x': 'Skipped a day (1-2 times)', 'SKIP_CLASS_1-2x': 'Skipped classes (1-2 times)', 'SCH_ESCS': 'School mean ESCS', 'LOC_CITY': 'City or larger (vs village)', 'CERT_TEACH': 'Certified teachers (proportion)', 'ESCS': 'ESCS (student)', 'MALE': 'Boy (vs girl)'}
    thr = ['Reaching 1b or above', 'Reaching 1a or above', 'Reaching Level 2 or above']; xl = 'Odds ratio (log scale), 95% CI'
    t4 = ['Sense of belonging', 'Self-regulation'], ['10th pct', 'Median', '90th pct'], 'Student ESCS', 'Predicted % below Level 2', 'Predictor level', ['-1 SD', 'Mean', '+1 SD']
else:
    blocksdef = [('Disposisi siswa', ['CURIO', 'SELFREG', 'COGABIL', 'ENPROBS']), ('Keterlibatan dengan sekolah dan keluarga', ['BELONG', 'FEELSAFE', 'FAMSUP', 'SKIP_DAY_1-2x', 'SKIP_CLASS_1-2x']),
                 ('Kondisi sekolah', ['SCH_ESCS', 'LOC_CITY', 'CERT_TEACH']), ('Kontrol', ['ESCS', 'MALE'])]
    lab = {'CURIO': 'Rasa ingin tahu', 'SELFREG': 'Regulasi diri', 'COGABIL': 'Adaptabilitas kognitif', 'ENPROBS': 'Kesenangan memecahkan masalah', 'BELONG': 'Rasa memiliki sekolah', 'FEELSAFE': 'Rasa aman', 'FAMSUP': 'Dukungan keluarga', 'SKIP_DAY_1-2x': 'Bolos sehari (1–2 kali)', 'SKIP_CLASS_1-2x': 'Bolos pelajaran (1–2 kali)', 'SCH_ESCS': 'Rata-rata ESCS sekolah', 'LOC_CITY': 'Kota besar (vs desa)', 'CERT_TEACH': 'Guru bersertifikat (proporsi)', 'ESCS': 'ESCS (siswa)', 'MALE': 'Laki-laki (vs perempuan)'}
    thr = ['Mencapai 1b ke atas', 'Mencapai 1a ke atas', 'Mencapai Level 2 ke atas']; xl = 'Rasio odds (skala log), IK 95%'
    t4 = ['Rasa memiliki sekolah', 'Regulasi diri'], ['Persentil ke-10', 'Median', 'Persentil ke-90'], 'ESCS siswa', 'Prediksi % di bawah Level 2', 'Tingkat prediktor', ['−1 SD', 'Rata-rata', '+1 SD']
fig, ax = plt.subplots(figsize=(6.9, 6.4), dpi=300); y = 0; yt, yl, bl = [], [], []
for bi, (bn, ks) in enumerate(blocksdef):
    if bi: y += 0.6
    bl.append((y, bn)); y += 0.9
    for k in ks:
        i = F.index(k)
        for t in range(3):
            p = s['thr'][t]; yy = y + (t - 1) * 0.24
            ax.plot(np.exp([p['lo'][i], p['hi'][i]]), [yy, yy], color=CAT3[t], lw=1.4, solid_capstyle='round')
            ax.plot(np.exp(p['qbar'][i]), yy, 'o', ms=4.6, color=CAT3[t], mec='white', mew=0.8, zorder=3)
        yt.append(y); yl.append(lab[k]); y += 1
ax.set_xscale('log'); ax.set_xticks([0.25, 0.5, 1, 2, 4], ['0.25', '0.5', '1', '2', '4'] if LANG == 'en' else ['0,25', '0,5', '1', '2', '4']); ax.minorticks_off()
ax.set_xlim(0.18, 7); ax.axvline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax.set_yticks(yt, yl); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
for yb, b in bl: ax.text(0.185, yb, b, fontsize=8.5, fontweight='bold', color=INK, va='center')
for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlabel(xl, color=MUTED)
hs = [plt.Line2D([], [], color=CAT3[i], marker='o', lw=1.4, ms=4.6, mec='white') for i in range(3)]
ax.legend(hs, thr, ncol=3, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), fontsize=8.5)
fig.tight_layout(); fig.savefig(f'Figure_3_{LANG}.png', bbox_inches='tight'); plt.close(fig)
f = s['fig4']; q = f['qbar'].reshape(2, 3, 3); se = f['se'].reshape(2, 3, 3); lo = f['lo'].reshape(2, 3, 3); hi = f['hi'].reshape(2, 3, 3)
fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.2), dpi=300, sharey=True); cols = ['#9ec5f4', '#3987e5', '#104281']
for a, ax in enumerate(axs):
    xn = np.arange(3)
    for lv in range(3):
        off = (lv - 1) * 0.08
        ax.errorbar(xn + off, q[a, :, lv], yerr=[q[a, :, lv] - lo[a, :, lv], hi[a, :, lv] - q[a, :, lv]], color=cols[lv], marker='o', ms=4.5, lw=1.6, capsize=0, elinewidth=1, mec='white', mew=0.7, label=t4[5][lv])
    ax.set_xticks(xn, t4[1], fontsize=8); ax.set_title(t4[0][a], fontsize=9, color=INK, loc='left', fontweight='bold')
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlabel(t4[2], color=MUTED)
axs[0].set_ylabel(t4[3], color=MUTED); axs[0].set_ylim(75, 94)
if LANG == 'id': axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
axs[1].legend(title=t4[4], frameon=False, fontsize=8, title_fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(f'Figure_4_{LANG}.png', bbox_inches='tight'); plt.close(fig)
