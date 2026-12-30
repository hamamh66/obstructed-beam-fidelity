"""Low-coherence limit of coherence similarity, and coherence-width sweep of the obstructed vortex.
Habib Hamam. MIT license."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates, spline_filter
from scipy.signal import fftconvolve

THRESHOLDS = (1e-4, 1e-3, 1e-2, 1e-1)
cosine = lambda a, b: float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
def autocorrelation(I):
    return fftconvolve(I, I[tuple([slice(None, None, -1)]*I.ndim)])
def limit_score(I, mask):
    """Cosine similarity of the autocorrelations of the clear and transmitted source intensities."""
    return cosine(autocorrelation(I), autocorrelation(I*mask))

def predictions():
    x = (np.arange(4000)-2000+.5)*.005; out = {}
    c = limit_score(x**8*np.exp(-2*x*x), x > 0); out['four_lobed_half'] = c; out['four_lobed_quarter_open'] = c*c
    c = limit_score(np.exp(-x*x/2), x > 0); out['gaussian_half'] = c; out['gaussian_quarter_open'] = c*c
    n = (np.arange(640)-320+.5)*.0125; X, Y = np.meshgrid(n, n); r = (X*X+Y*Y)/.68**2
    I = r*(2-2*r)**2*np.exp(-2*r)
    out['vortex_90'] = limit_score(I, X < abs(Y)); out['vortex_180'] = limit_score(I, X < 0)
    return out

class Vortex:
    """Focal-plane cross-spectral density of a sector-blocked LG(p=1, l=1) Schell-model beam, waist 0.68 mm.
    W(q1, q2) = int p(q1-s) u(s) u*(s+q2-q1) d2s, with u interpolated from a zero-padded transform."""
    def __init__(self, N=1024, L=40., step=.6, reach=24.):
        x = (np.arange(N)-N//2+.5)*L/N; X, Y = np.meshgrid(x, x); r = (X*X+Y*Y)/.68**2
        a = (X-1j*Y)*(2-2*r)*np.exp(-r); a /= np.linalg.norm(a)
        self.N, self.dq = N, 2*np.pi/L; q = (np.arange(N)-N//2)*self.dq; ph = np.exp(-.5j*q*L/N)
        g = np.arange(-reach, reach+.01, step); self.s = [v.ravel() for v in np.meshgrid(g, g)]
        self.S, self.u, self.P = {}, {}, {}
        for angle, m in ((0, 1.), (90, X < abs(Y)), (180, X < 0)):
            h = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a*m), norm='ortho'))*ph[:, None]*ph
            self.S[angle] = spline_filter(h.real), spline_filter(h.imag); self.P[angle] = float((abs(a*m)**2).sum())
            self.u[angle] = self.spectrum(angle, *self.s)
    def spectrum(self, angle, qx, qy):
        c = [qy/self.dq+self.N//2, qx/self.dq+self.N//2]; f = lambda z: map_coordinates(z, c, order=3, prefilter=False)
        return f(self.S[angle][0])+1j*f(self.S[angle][1])
    def intensity(self, angle, Q, delta):
        I = abs(self.u[angle])**2; e = lambda i, s: np.exp(-.5*delta**2*(Q[:, i:i+1]-s)**2)
        g, k = np.unique(self.s[0], return_inverse=True); I = I.reshape(len(g), len(g))
        return np.einsum('ni,ij,nj->n', np.exp(-.5*delta**2*(Q[:, 1:]-g)**2), I, np.exp(-.5*delta**2*(Q[:, :1]-g)**2), optimize=True)
    def density(self, angle, q1, q2, delta):
        out = np.empty(len(q1), complex); sx, sy = self.s
        for i in range(0, len(q1), 200):
            A = q1[i:i+200]; D = q2[i:i+200]-A
            p = np.exp(-.5*delta**2*((A[:, :1]-sx)**2+(A[:, 1:]-sy)**2))
            out[i:i+200] = (p*self.u[angle]*self.spectrum(angle, sx+D[:, :1], sy+D[:, 1:]).conj()).sum(1)
        return out
    def score(self, angle, delta, factor, h=.25, R=14.):
        """Similarity of |mu(q, factor*q)|^2 for clear and blocked beams at several relative intensity thresholds."""
        n = np.arange(-R, R+1e-9, h); X, Y = np.meshgrid(n, n); Q = np.c_[X.ravel(), Y.ravel()]
        J = {k: (self.intensity(k, Q, delta), self.intensity(k, factor*Q, delta)) for k in (0, angle)}
        lit = {t: np.logical_and.reduce([v > t*J[k][0].max() for k in J for v in J[k]]) for t in THRESHOLDS}
        big = lit[min(THRESHOLDS)]; mu = {}
        for k in J:
            mu[k] = np.zeros(len(Q)); mu[k][big] = abs(self.density(k, Q[big], factor*Q[big], delta))**2/(J[k][0]*J[k][1])[big]
        return {str(t): cosine(mu[0][m], mu[angle][m]) for t, m in lit.items()}

def run(out='outputs'):
    out = Path(out); out.mkdir(exist_ok=True); pred = predictions(); print({k: round(v, 4) for k, v in pred.items()}, flush=True)
    v = Vortex(); rows = []
    for angle in (90, 180):
        for delta in (.1, .15, .2, .25, .3, .4, .5, .55, .68, .8, 1.):
            rows.append(dict(angle=angle, delta=delta, P=v.P[angle], opposite=v.score(angle, delta, -1), double=v.score(angle, delta, 2)))
            print(angle, delta, [round(z, 3) for k in ('opposite', 'double') for z in rows[-1][k].values()], flush=True)
    w = Vortex(N=1536, L=60., step=.5); fine = []
    for angle in (90, 180):
        for delta in (.55, .68):
            fine.append(dict(angle=angle, delta=delta, opposite=w.score(angle, delta, -1, h=.15), double=w.score(angle, delta, 2, h=.15)))
            print('finer', angle, delta, [round(z, 3) for k in ('opposite', 'double') for z in fine[-1][k].values()], flush=True)
    (out/'limit.json').write_text(json.dumps(dict(predictions=pred, sweep=rows, finer=fine), indent=1))
    return plot(out, pred, rows)

def plot(out, pred, rows):
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for a, angle, t in zip(ax, (90, 180), ('(a)', '(b)')):
        r = [z for z in rows if z['angle'] == angle]; d = [z['delta'] for z in r]
        for key, c, m, lab in (('opposite', '#D55E00', 'o', r'$C_-$'), ('double', '#0072B2', 's', r'$C_2$')):
            a.plot(d, [z[key]['0.01'] for z in r], c=c, marker=m, ms=3.5, lw=1.3, label=lab+r', threshold $10^{-2}$')
            a.plot(d, [z[key]['0.001'] for z in r], c=c, marker=m, ms=3.5, mfc='w', lw=1, ls='--', label=lab+r', threshold $10^{-3}$')
        a.axhline(pred[f'vortex_{angle}'], c='k', ls=':', lw=1.2, label=r'Limit $C_0$')
        for x in (.55, .68): a.axvline(x, c='.85', lw=1, zorder=0)
        a.set_title(f'{t}  {angle}° sector blocked', fontsize=9); a.set_xlabel(r'Coherence width $\delta$ (mm)', fontsize=9); a.tick_params(labelsize=8); a.set_xlim(.07, 1.03)
    ax[0].set_ylabel('Coherence similarity', fontsize=9); ax[0].set_ylim(.5, 1.0)
    fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(.5, -.07)); fig.tight_layout()
    fig.savefig(Path(out)/'Fig5_limit.pdf', bbox_inches='tight'); return fig

if __name__ == '__main__':
    run()
