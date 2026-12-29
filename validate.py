"""Regression checks for obstructed-beam-fidelity 1.0.0."""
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
