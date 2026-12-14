import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, os, time, glob, pickle, numpy as np
sys.path.insert(0, ROOT + '/main'); import analysis_v2 as A
D = A.Data(); consts = pickle.load(open('consts.pkl', 'rb')); os.makedirs('res', exist_ok=True)
TOTAL = 200 + 50 + 200
while True:
    todo = [f for f in sorted(glob.glob('imp/*.npz')) if not os.path.exists('res/' + os.path.basename(f)[:-4] + '.pkl')]
    if not todo:
        if len(glob.glob('res/*.pkl')) >= TOTAL: break
        time.sleep(30); continue
    for f in todo:
        name = os.path.basename(f)[:-4]; route = name.split('_')[0]; j = int(name.split('_pv')[1][:2]) - 1
        try:
            comp = np.load(f)['X']
        except Exception:
            time.sleep(5); continue                     # file still being written
        t0 = time.time(); res = A.analyse_dataset(D, route, j, comp, consts)
        pickle.dump(res, open('res/' + name + '.pkl', 'wb'))
        print(name, round(time.time() - t0, 1), flush=True)
print('DONE', flush=True)
