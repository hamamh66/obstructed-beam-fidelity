# Habib Hamam, MIT License
import matplotlib
matplotlib.use("Agg")
import json, time, os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import eval_laguerre, eval_hermite, j0, jn_zeros, roots_laguerre
from scipy.signal import fftconvolve
from scipy.integrate import quad

OUT = '/content/outputs' if os.path.isdir('/content') else 'outputs'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.grid':False,'savefig.dpi':300,'savefig.bbox':'tight'})
RES = {}; T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f} s]', *a, flush=True)

def bhatt(a, b):  a, b = a/a.sum(), b/b.sum(); return float(np.sqrt(a*b).sum()**2)
def cosine(a, b): return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
def uhlmann(A, C):
    # A, C: columns are weighted modes with unit total power; F = (nuclear norm of A^H C)^2
    return float(np.linalg.svd(np.dot(A.conj().T,C), compute_uv=False).sum()**2)
lam = 632.8e-6; k0 = 2*np.pi/lam; w0 = 0.15; zR = np.pi*w0**2/lam
def grid2(N, L):
    x = (np.arange(N)-N//2)*L/N; X, Y = np.meshgrid(x, x)
    q = 2*np.pi*np.fft.fftfreq(N, L/N); QX, QY = np.meshgrid(q, q)
    return X, Y, QX, QY, QX**2+QY**2
def beams(R): return {'Gaussian': np.exp(-R**2/w0**2),
                      'Laguerre-Gaussian': eval_laguerre(5, 2*R**2/w0**2)*np.exp(-R**2/w0**2),
                      'Bessel-Gaussian': j0(44*R)*np.exp(-R**2/0.5**2)}
def disc(I, R, f):
    lo, hi = 0., 3.
    for _ in range(60):
        m = (lo+hi)/2
        if I[R < m].sum() < f: lo = m
        else: hi = m
    return (R >= lo).astype(float)
def prop(u, z, Q2): return np.fft.ifft2(np.exp(-0.5j*Q2*z/k0)*np.fft.fft2(u))
def intensity(u, z, delta, Q2):
    # exact for a Gaussian Schell-model source: coherent intensity convolved with a Gaussian kernel
    I = abs(prop(u, z, Q2))**2
    if delta is None or z == 0: return I
    s = z/(k0*delta)
    return np.maximum(np.fft.ifft2(np.fft.fft2(I)*np.exp(-Q2*s*s/2)).real, 0)

def study(N, L, zs, delta):
    X, Y, QX, QY, Q2 = grid2(N, L); R = np.hypot(X, Y); out = {}
    for name, u in beams(R).items():
        u = u/np.linalg.norm(u); t = disc(u**2, R, 0.2); P = float((t*u**2).sum())
        B, S = [], []
        for z in zs:
            a, b = intensity(u, z*zR, delta, Q2), intensity(t*u, z*zR, delta, Q2)
            B.append(bhatt(a, b)); S.append(cosine(a, b))
        out[name] = dict(P=P, B=B, S=S)
    return out
zs = np.linspace(0, 2, 41)
coh = study(512, 5., zs, None); gsm = study(512, 5., zs, 0.1); log('distance scan done')
fine = study(768, 7.5, [0.25, 1.0], None); fine2 = study(768, 5., [0.25, 1.0], None)
for n in coh:
    i, j = 5, 20
    log(f'{n:18s} P={coh[n]["P"]:.4f}  B(0)={coh[n]["B"][0]:.4f}  min B={min(coh[n]["B"]):.4f}  S(0.25,1)={coh[n]["S"][i]:.3f},{coh[n]["S"][j]:.3f}  wider/finer grid {fine[n]["S"][0]:.3f},{fine[n]["S"][1]:.3f} / {fine2[n]["S"][0]:.3f},{fine2[n]["S"][1]:.3f}')
    for d in (coh, gsm): assert min(d[n]['B']) >= d[n]['P'] - 1e-9
RES['law_coherent'] = coh; RES['law_gsm'] = gsm; RES['zs'] = zs.tolist()
# Full-field fidelity from explicit propagation of a sampled mode set (17 x 17 tilted modes, delta = 0.1 mm)
N, L, delta = 384, 4., 0.1
X, Y, QX, QY, Q2 = grid2(N, L); R = np.hypot(X, Y)
g = np.linspace(-4, 4, 17)/delta
W = [(a, b, np.exp(-(a*a+b*b)*delta**2/2)) for a in g for b in g]; s = sum(c for *_, c in W)
FF = {}
for name, u in beams(R).items():
    u = np.where(abs(u) > 1e-15, u, 0); u = u/np.linalg.norm(u); t = disc(u**2, R, 0.2); P = float((t*u**2).sum()); FF[name] = {'P': P}
    for z in (0, 0.25, 1.0):
        A = np.empty((N*N, len(W)), np.complex128); C = np.empty_like(A)
        for i, (a, b, c) in enumerate(W):
            e = np.sqrt(c/s)*np.exp(1j*(a*X+b*Y))*u
            A[:, i] = prop(e, z*zR, Q2).ravel(); C[:, i] = prop(t*e, z*zR, Q2).ravel()/np.sqrt(P)
        FF[name][str(z)] = uhlmann(A, C)
        FF[name][f'coherent {z}'] = float(abs(np.vdot(prop(u, z*zR, Q2), prop(t*u, z*zR, Q2)))**2/P)
    log(name, {k: round(v, 5) for k, v in FF[name].items()})
err=max(abs(v-d['P']) for d in FF.values() for v in d.values())
log('maximum absolute fidelity error',err)
assert err < 1e-7
RES['full_field_fidelity'] = FF
# Effect of coherence at one Rayleigh range
X, Y, QX, QY, Q2 = grid2(512, 5.); R = np.hypot(X, Y); ds = np.geomspace(0.03, 3, 25); scan = {}
for name, u in beams(R).items():
    u = u/np.linalg.norm(u); t = disc(u**2, R, 0.2)
    scan[name] = [bhatt(intensity(u, zR, d, Q2), intensity(t*u, zR, d, Q2)) for d in ds]
    assert np.all(np.diff(scan[name]) <= 1e-9), 'B must not decrease when coherence is lowered'
    log(name, 'B at delta = 0.03, 3 mm:', round(scan[name][0], 4), round(scan[name][-1], 4))
RES['coherence_scan'] = dict(delta_mm=ds.tolist(), **scan)
col = {'Gaussian': '#0072B2', 'Laguerre-Gaussian': '#D55E00', 'Bessel-Gaussian': '#009E73'}
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
for n, c in col.items():
    ax[0].plot(zs, coh[n]['B'], c=c, label=n); ax[0].plot(zs, gsm[n]['B'], c=c, ls='--')
    ax[1].semilogx(ds, scan[n], c=c); ax[2].plot(zs, coh[n]['S'], c=c)
ax[0].axhline(0.8, c='k', lw=1.2, ls=':'); ax[0].text(1.95, 0.806, r'$F \simeq 0.80$', ha='right', va='bottom')
ax[1].axhline(0.8, c='k', lw=1.2, ls=':')
ax[0].set(xlabel='$z/z_R$', ylabel='Intensity fidelity $B$', ylim=(0.78, 1.005), title='(a)')
ax[1].set(xlabel=r'Coherence width $\delta$ (mm)', ylabel='Intensity fidelity $B$', ylim=(0.78, 1.005), title='(b)')
ax[2].set(xlabel='$z/z_R$', ylabel='Cosine similarity $S$', title='(c)')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout(); plt.savefig(f'{OUT}/Fig1_floor.pdf'); plt.close()
FT = lambda u: np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u)))
def center(f,g):
    # Even grids have their origin at N//2. Use that index to crop both convolutions.
    h=len(f)//2
    return fftconvolve(f,g,mode='full')[h:h+len(f),h:h+len(f)]
def focal(delta, u, theta, N=1024, L=14., m=4):
    x = (np.arange(N)-N//2)*L/N; X, Y = np.meshgrid(x, x); q = (np.arange(N)-N//2)*2*np.pi/L
    t = {0: np.ones_like(X), 1: (X > 0)*1., 1.5: ((X > 0) & (Y > 0))*1.}[theta]
    a = X**4*Y**4*np.exp(-(X**2+Y**2)); P = float(((t*a)**2).sum()/(a**2).sum())
    F = FT(t*a*np.exp(1j*u*X*Y)); F /= np.linalg.norm(F)
    s = (q*delta)**(2*m)*np.exp(-(q*delta)**2/2); p = np.outer(s, s); p /= p.sum()
    return q, F, p, np.maximum(center(abs(F)**2, p), 0), P
def doc2(F, p, I, i0):
    # |degree of coherence|^2 between every focal point and the reference point i0
    N = len(I); c = N//2; iy = i0[0]-(np.arange(N)-c); ix = i0[1]-(np.arange(N)-c)
    ok = np.outer((iy >= 0) & (iy < N), (ix >= 0) & (ix < N))
    G = np.conj(F[np.clip(iy, 0, N-1)][:, np.clip(ix, 0, N-1)])*ok
    return abs(center(F,p*G))**2/(I*I[i0]+1e-300)
def compare(delta, u, rank=0, **kw):
    R = {th: focal(delta, u, th, **kw) for th in (0, 1, 1.5)}; q, I0 = R[0][0], R[0][3]; I3 = R[1.5][3]
    # reference: brightest point of the 75 %-blocked beam (rank > 0 selects weaker reference points)
    lev = I3.max()*(1-0.2*rank); i0 = np.unravel_index(np.argmin(abs(I3-lev)), I3.shape)
    lit = np.all([R[th][3] > 1e-3*R[th][3].max() for th in R], axis=0)   # points lit in all three cases
    D = {th: doc2(R[th][1], R[th][2], R[th][3], i0) for th in R}
    assert all(abs(x[i0]-1)<1e-8 for x in D.values())
    val = {th: dict(P=R[th][4], B=bhatt(I0, R[th][3]), C=cosine(D[0][lit], D[th][lit])) for th in (1, 1.5)}
    return q, R, D, i0, val
tab = {}
for u in (0, 15, 50):
    *_, v = compare(0.3, u); tab[u] = v; log('u =', u, {k: {a: round(b, 4) for a, b in d.items()} for k, d in v.items()})
log('analytic coherence similarities at u = 0:', np.sqrt(2/3).round(4), round(2/3, 4))
for u in (0, 50):
    log('finer grid, u =', u, {k: {a: round(b, 4) for a, b in d.items()} for k, d in compare(0.3, u, N=1536, L=16.)[-1].items()})
    for rk in (1, 2): log(' other reference point, u =', u, {k: round(d['C'], 4) for k, d in compare(0.3, u, rank=rk)[-1].items()})
RES['exchange_table'] = {str(k): {str(a): b for a, b in v.items()} for k, v in tab.items()}
fig, ax = plt.subplots(3, 6, figsize=(7.4, 4.5)); name = {0: 'clear', 1: '50% blocked', 1.5: '75% blocked'}
for r, (u, wI, wD) in enumerate(((0, 25, 10), (15, 60, 22), (50, 140, 45))):
    q, R, D, i0, v = compare(0.3, u); m = abs(q) < wI; w = int(wD/(q[1]-q[0]))
    sl = tuple(slice(i-w, i+w+1) for i in i0)
    for j, th in enumerate(name):
        ax[r, j].imshow(R[th][3][np.ix_(m, m)], cmap='inferno', origin='lower')
        ax[r, j+3].imshow(np.where(R[th][3] > 1e-6*R[th][3].max(), D[th], 0)[sl], cmap='viridis', vmin=0, vmax=1, origin='lower')
        if th: ax[r, j].set_xlabel(f"$B$ = {v[th]['B']:.2f}", fontsize=8); ax[r, j+3].set_xlabel(f"$C$ = {v[th]['C']:.2f}", fontsize=8)
        if r == 0: ax[r, j].set_title(name[th], fontsize=8); ax[r, j+3].set_title(name[th], fontsize=8)
    ax[r, 0].set_ylabel(f'$u$ = {u} mm$^{{-2}}$', fontsize=8)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(pad=0.4, h_pad=1.1); fig.text(0.27, 1.015, 'Intensity', ha='center'); fig.text(0.76, 1.015, 'Squared modulus of the degree of coherence', ha='center')
plt.savefig(f'{OUT}/Fig2_exchange.pdf'); plt.close()
# Exchange controlled by one number: chi = u * x0 * delta, x0 = sqrt(2) mm is the lobe position
# The coherence similarity is averaged over eight reference points drawn from the light of the 75 %-blocked beam.
x0 = np.sqrt(2); chis = np.array([0, 0.5, 1, 1.5, 2, 2.5, np.sqrt(8), 3.2, 3.6, 4, 5, 6, 8, 10, 12, 14]); sweep = {}
def averaged(delta, u, K=8, seed=0):
    R = {th: focal(delta, u, th) for th in (0, 1.5)}; I0, I3 = R[0][3], R[1.5][3]; rng = np.random.default_rng(seed)
    lit = (I0 > 1e-3*I0.max()) & (I3 > 1e-3*I3.max()); w = np.where(lit, I3, 0).ravel()
    pts = [np.unravel_index(i, I3.shape) for i in rng.choice(w.size, K, p=w/w.sum())]
    c = [cosine(*[doc2(R[th][1], R[th][2], R[th][3], i0)[lit] for th in (0, 1.5)]) for i0 in pts]
    return bhatt(I0, I3), float(np.mean(c)), float(np.min(c)), float(np.max(c))
for d in (0.2, 0.3, 0.45):
    v = np.array([averaged(d, c/(x0*d)) for c in chis]); sweep[d] = dict(B=v[:, 0].tolist(), C=v[:, 1].tolist(), Cmin=v[:, 2].tolist(), Cmax=v[:, 3].tolist())
    log('delta =', d, 'B', np.round(v[:, 0], 3).tolist(), 'C', np.round(v[:, 1], 3).tolist(), 'range', np.round(v[:, 3]-v[:, 2], 3).tolist())
    assert v[:, 0].min() >= 0.25-1e-6
RES['exchange_sweep'] = dict(chi=chis.tolist(), **{str(k): v for k, v in sweep.items()})
N1, L1 = 8192, 100.; x1 = (np.arange(N1)-N1//2+0.5)*L1/N1; q1 = 2*np.pi*np.fft.fftfreq(N1, L1/N1); kk = 2*np.pi/632.8e-6
P1 = lambda A, z: np.fft.ifft(np.exp(-0.5j*q1**2*z/kk)[:, None]*np.fft.fft(A, axis=0), axis=0)
def source(d, m=4, step=0.7):
    s = np.arange(-7.5/d, 7.5/d, step); p = (s*d)**(2*m)*np.exp(-(s*d)**2/2); p /= p.sum(); j = p > 1e-9
    A = np.exp(-x1**2/4)[:, None]*np.exp(1j*x1[:, None]*s[None, j])*np.sqrt(p[j]); return A/np.linalg.norm(A)
def position(d, Ls, D=1500, step=0.7):
    S0 = source(d, step=step); A = P1(S0, D); I = (abs(A)**2).sum(1); out = []
    for Lo in Ls:
        E = P1(S0, Lo); C = (x1 > 0)[:, None]*E; P = np.linalg.norm(C)**2; C = P1(C/np.sqrt(P), D-Lo); J = (abs(C)**2).sum(1)
        i0 = int(np.argmax(J)); a = abs(np.einsum('ij,j->i',A,A[i0].conj()))**2/(I*I[i0]+1e-300); b = abs(np.einsum('ij,j->i',C,C[i0].conj()))**2/(J*J[i0]+1e-300)
        lit = (I > 1e-3*I.max()) & (J > 1e-3*J.max())
        out.append(dict(L=float(Lo), F=float(P**2), B=bhatt(I, J)**2, S2=cosine(I, J)**4, C=cosine(a[lit], b[lit])**2))
    return abs(x1[np.argmax(I)]), out
Ls = np.arange(0, 201, 10); peak, pos = position(0.03, Ls)
log('beamlet position at D = 1500 mm for delta = 0.03 mm:', round(float(peak), 1), 'mm; for delta = 0.2 mm:', round(float(position(0.2, [0])[0]), 1), 'mm')
for r in pos[::2]: log({k: round(v, 3) for k, v in r.items()})
chk = position(0.03, [0, 70, 200], step=0.5)[1]; log('mode-sampling check', [{k: round(v, 3) for k, v in r.items()} for r in chk])
S0 = source(0.03); E = P1(S0, 70); C0 = (x1 > 0)[:, None]*E; C0 /= np.linalg.norm(C0)
log('full-field fidelity (2D) at the obstacle and at the receiver:', uhlmann(E, C0)**2, uhlmann(P1(E, 1430), P1(C0, 1430))**2)
RES['position'] = pos
peak20, rows20 = position(0.2, [0,70,200])
RES['width_check'] = dict(peak03=float(peak), peak20=float(peak20), rows20=rows20)
log('width check',RES['width_check'])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8)); mk = {0.2: 'o', 0.3: 's', 0.45: '^'}
for d in sweep:
    ax[0].plot(chis, sweep[d]['B'], c='#D55E00', marker=mk[d], ms=4, label=rf'$B$, $\delta$ = {d} mm'); ax[0].plot(chis, sweep[d]['C'], c='#0072B2', marker=mk[d], ms=4, ls='--', label=rf'$C$, $\delta$ = {d} mm')
ax[0].axhline(0.25, c='k', ls=':', lw=1.2); ax[0].text(0.1, 0.265, '$F=P$'); ax[0].set(xlabel=r'$\chi=u\,x_0\,\delta$', ylabel='Similarity to the clear beam', ylim=(0.2, 1.03), title='(a)'); ax[0].legend(fontsize=6.5, frameon=False, loc='center right')
g = lambda k: [r[k] for r in pos]
ax[1].plot(Ls, g('B'), c='#D55E00', label='Intensity, $B$'); ax[1].plot(Ls, g('S2'), c='#D55E00', ls='-.', label='Intensity, $S^2$'); ax[1].plot(Ls, g('C'), c='#0072B2', ls='--', label='Coherence, $C$'); ax[1].plot(Ls, g('F'), 'k:', label='Full field, $F$')
ax[1].set(xlabel='Obstacle distance $L$ (mm)', ylabel='Similarity to the clear beam', ylim=(0.2, 1.03), title='(b)'); ax[1].legend(fontsize=6.5, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 0.06))
plt.tight_layout(); plt.savefig(f'{OUT}/Fig3_control.pdf'); plt.close()
import scipy.fft as sfft
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
# Partially coherent image link: Gaussian source, letter-shaped coherence spectrum (coherence area 0.52 mm^2),
# half-plane obstacle at distance eta*f from a lens, observation in its focal plane, with and without cross-phase.
def letter(QX,QY,area,ch='S'):
    # binary letter of the given area in wave-vector space, centred on its centroid
    p=TextPath((0,0),ch,size=1,prop=FontProperties(family='DejaVu Sans',weight='bold')); bb=p.get_extents()
    g=np.linspace(-1,1,801); X,Y=np.meshgrid(g,g); c=np.array([(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2])
    m=p.contains_points(np.c_[X.ravel()+c[0],Y.ravel()+c[1]]).reshape(X.shape); s=np.sqrt(area/(m.sum()*(g[1]-g[0])**2))
    return p.contains_points(np.c_[QX.ravel()/s+c[0],QY.ravel()/s+c[1]]).reshape(QX.shape)
def link(etas,us,L=10.,N=1600,f=250.,lam=532e-6,area=0.52,seed=0,K=64):
    k=2*np.pi/lam; x=(np.arange(N)-N//2+0.5)*L/N; X,Y=np.meshgrid(x,x); q=(np.arange(N)-N//2)*2*np.pi/L; dq=2*np.pi/L; j=np.arange(-40,41)*dq; JX,JY=np.meshgrid(j,j); S=letter(JX,JY,(2*np.pi)**2/area)
    K_=np.c_[JX[S],JY[S]]; a=np.exp(-(X**2+Y**2)/4); a/=np.linalg.norm(a)
    F=lambda u: sfft.fftshift(sfft.fft2(u,norm='ortho',workers=-1)); Fi=lambda u: sfft.ifft2(sfft.ifftshift(u),norm='ortho',workers=-1)
    out=[]
    for u in us:
        crop=(abs(q)<40) if u==0 else (abs(q)<300); st=1 if u==0 else 3; idx=np.where(crop)[0][::st]; ix=np.ix_(idx,idx)
        def modes(eta):
            M=np.empty((len(K_),len(idx)**2),np.complex64); P=0; tot=np.zeros(len(idx)**2)
            c=None if eta in (None,0) else np.exp(0.5j*k*(1/(eta*f)-1/f)*(X**2+Y**2))
            for n,(kx,ky) in enumerate(K_):
                e=a*np.exp(1j*(kx*X+ky*Y+u*X*Y))
                if eta==0: e=e*(Y>=0)
                elif eta is not None: G=F(c*e); G=G*(q>=0)[:,None]; e=Fi(G)*c.conj()
                P+=np.linalg.norm(e)**2/len(K_); M[n]=(F(e)[ix]/np.sqrt(len(K_))).ravel()
            return M/np.sqrt(P),P
        A,_=modes(None); I=(abs(A)**2).sum(0)
        for eta in etas:
            C,P=modes(eta); J=(abs(C)**2).sum(0); lit=(I>1e-3*I.max())&(J>1e-3*J.max()); rng=np.random.default_rng(seed)
            w=np.where(lit,J,0); cs=[]
            for i0 in rng.choice(w.size,K,p=w/w.sum()):
                d=[abs(M[:,lit].T@M[:,i0].conj())**2/(H[lit]*H[i0]) for M,H in ((A,I),(C,J))]; cs.append(cosine(*d))
            # full-field fidelity from the stored modes (only if the crop keeps all of the light)
            F_=float(np.linalg.svd(A.conj()@C.T,compute_uv=False).sum()**2)
            out.append(dict(u=u,eta=eta,P=float(P),F=F_*st**4,B=bhatt(I,J),C=float(np.mean(cs)),Cmin=min(cs),Cmax=max(cs),kept=float(J.sum()*st**2)))
            log('link',{a:round(b,4) for a,b in out[-1].items()})
    return len(K_),out
for _v in ('A', 'C', 'E', 'S0', 'C0', 'R', 'D'): globals().pop(_v, None)   # free memory
n_modes, rows = link((0, .5, .8, .98), (0, 60.)); _, wide = link((0, .5), (60.,), L=12., N=1920)
for r in rows + wide: assert abs(r['F']-r['P']) < 2e-3 and r['B'] >= r['P']-1e-3
RES['link'] = dict(modes=n_modes, rows=rows, wider_window=wide)
f = lambda s: eval_laguerre(5, s)**2*np.exp(-s); PL = [quad(f, a, 120, limit=400)[0] for a in roots_laguerre(5)[0]]
h = lambda r: j0(44*r)**2*np.exp(-2*r*r/0.25)*r; tot = quad(h, 0, 3, limit=800)[0]; PB = [quad(h, a, 3, limit=800)[0]/tot for a in jn_zeros(0, 5)/44]
log('LG', np.round(PL, 3)); log('BG', np.round(PB, 3)); RES['zeros'] = dict(LG=PL, BG=PB)
# phase obstacle: lower bound only
xg = (np.arange(1024)-512)*40/1024; G = np.exp(-(xg[:, None]-xg[None])**2/2); wv, V = np.linalg.eigh(G); ok = wv > 1e-12*wv.max()
A = np.exp(-xg**2/4)[:, None]*V[:, ok]*np.sqrt(wv[ok]); A = A/np.linalg.norm(A); t = np.exp(1j*np.pi*(abs(xg-0.3) < 0.25))
RES['phase'] = dict(F=uhlmann(A.astype(complex), t[:, None]*A), bound=float(abs(((abs(A)**2).sum(1)*t).sum())**2)); log('pi-phase obstacle', RES['phase'])
json.dump(RES, open(f'{OUT}/results.json', 'w'), indent=1); log('all results saved in', OUT)
