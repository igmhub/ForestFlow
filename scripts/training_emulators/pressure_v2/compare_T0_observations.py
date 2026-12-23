"""T0 and gamma of every MP-Gadget box against Gaikwad+21 (diagonal errors; correlations between redshifts ignored).

python compare_T0_observations.py TRAINING_CACHE.npz mpg_thermal_histories.csv"""
import csv
import sys
import numpy as np
from cup1d.models.igm.mean_flux_measurements import get_mean_flux_measurements
g,_=get_mean_flux_measurements()
a=dict(np.load(sys.argv[1])); nom=np.isclose(a['flux'],1)
H={}
for r in csv.DictReader(open(sys.argv[2])): H.setdefault(r['simulation'],[]).append((float(r['z']),float(r['T0_K'])))
out=[]
for s,h in H.items():
    q=(a['group']==s)&nom
    if not q.any(): continue
    z,T=np.array(sorted(h)).T; o=np.argsort(a['z'][q]); gam=np.interp(g['z'],a['z'][q][o],a['raw'][q][o,4]); T=np.interp(g['z'],z,T)
    d=(T-g['T0'])/g['T0_err']; dg=(gam-g['gamma'])/g['gamma_err']; A=(T*g['T0']/g['T0_err']**2).sum()/(T**2/g['T0_err']**2).sum()
    out.append((s,(d**2).sum(),(((A*T-g['T0'])/g['T0_err'])**2).sum(),A,(dg**2).sum(),d,dg))
out.sort(key=lambda r:r[1])
for i,r in enumerate(out):
    if i<6 or r[0] in('mpg_reio','mpg_central','mpg_seed'): print(i+1,r[0],'chi2 T0 %.1f | shape only (free amplitude) %.1f A=%.2f | gamma %.1f'%r[1:5],'T0 pulls',np.round(r[5],1),'gamma pulls',np.round(r[6],1))
sh=sorted((r[2],r[0]) for r in out); print('best shapes',[(round(x,1),s) for x,s in sh[:5]],'n boxes',len(out))
