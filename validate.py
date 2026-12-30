"""Regression checks for obstructed-beam-fidelity 1.3.0."""
from pathlib import Path
import json
import numpy as np

for path in (Path("results.json"), Path("outputs/results.json")):
    if not path.exists() and path.parent != Path("."):
        continue
    d = json.loads(path.read_text())
    for b in d["full_field_fidelity"].values():
        assert max(abs(x-b["P"]) for x in b.values()) < 1e-7
    for key in ("law_coherent", "law_gsm"):
        for b in d[key].values():
            assert min(b["B"]) >= b["P"]-1e-9
    for u,B,C in [("0",1,2/3),("15",.27089,1),("50",.25,1)]:
        v=d["exchange_table"][u]["1.5"]
        np.testing.assert_allclose([v["P"],v["B"],v["C"]],[.25,B,C],atol=1e-4)
    for rows,expected in [(d["position"],[.9727,.86055,.39963,.99975]),
                          (d["width_check"]["rows20"],[.71630,.90559,.65565,.96495])]:
        np.testing.assert_allclose([r[k] for r in (rows[0],rows[-1]) for k in ("B","C")],expected,atol=.001)
    for r in d["link"]["rows"]:
        assert abs(r["F"]-r["P"]) < 2e-3 and r["B"] >= r["P"]-1e-3
    print(path, "passed")
U=np.array([[1,1],[1,-1]])/np.sqrt(2)
for P in np.linspace(.01,.99,99):
    x=U@np.array([np.sqrt(P),1j*np.sqrt(1-P)])
    y=U[:,0]
    np.testing.assert_allclose(abs(x)**2,abs(y)**2)
    np.testing.assert_allclose(abs(np.vdot(x,y))**2,P)
    for v in [x,y]:
        np.testing.assert_allclose(abs(np.outer(v,v.conj()))/np.outer(abs(v),abs(v)),1.)
print("Two-mode example passed for 99 transmissions")

for folder in [Path('.'),Path('outputs')]:
    if folder.name=='outputs' and not (folder/'interference.json').exists():
        continue
    read=lambda f:json.loads((folder/(f+'.json')).read_text())
    a=read('interference')
    assert len(a)==384
    for r in a:
        assert abs((r['V']*(1+r['Q']))**2/(4*r['Q'])-r['F'])<1e-11
        assert abs(np.sqrt(r['B'])-np.sqrt(r['F'])-r['modal']-r['phase'])<1e-11
        assert min(r['modal'],r['phase'])>=-1e-11
        if r['plane']=='mask': assert abs(r['B']-r['F'])<1e-11
        if r['mask']=='binary': assert abs(r['V']/(2-r['V'])-r['Q'])<1e-11
    b=read('vortex')
    assert len(b)==12
    for r in b:
        assert abs(r['Fvis']-(1-r['angle']/360))<1e-10
        assert abs(r['modal']+r['phase']-np.sqrt(r['B'])+np.sqrt(r['P']))<1e-10
    for i in [0,1,4,5,8,9]:
        assert b[i]['opposite']>b[i+2]['opposite'] and b[i]['double']<b[i+2]['double']
    c=read('robustness')
    assert len(c)==6
    for r in c:
        for s in r['scores'].values():
            assert len(s['values'])==512
            np.testing.assert_allclose(s['mean'],np.mean(s['values']))
            np.testing.assert_allclose(s['p05'],np.quantile(s['values'],.05))
    for i in (0,1):
        tab=json.loads(Path('results.json').read_text())['link']['rows'][4*i]
        assert abs(c[i]['B']-tab['B'])<.0001
        assert abs(c[i]['scores']['0.001']['first64']-tab['C'])<.0001
    d=read('controls')
    assert d['apertures']==200 and d['violation']<1e-10 and len(d['poisson'])==10
    assert max(r['rmse'] for r in d['poisson'])<.021
    print(folder,'receiver, noise, collection, vortex and reference tests passed')

d=json.loads(Path('limit.json').read_text())
np.testing.assert_allclose([d['predictions'][k] for k in ('four_lobed_half','four_lobed_quarter_open')],[np.sqrt(2/3),2/3],atol=1e-4)
for r in d['sweep']:
    if r['delta']==.1:
        for k in ('opposite','double'):
            for c in r[k].values(): assert abs(c-d['predictions'][f"vortex_{r['angle']}"])<.013
for r in d['finer']:
    q=next(z for z in d['sweep'] if (z['angle'],z['delta'])==(r['angle'],r['delta']))
    for k in ('opposite','double'):
        for t in ('0.001','0.01'): assert abs(r[k][t]-q[k][t])<.005
print('Low-coherence limit tests passed')
