"""Receiver tests for v1.2.0. Habib Hamam. MIT license."""
from pathlib import Path
import json
import numpy as np
from scipy.fft import fft2,fftshift
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
def letter(QX,QY,area,ch='S'):
    # binary letter of the given area in wave-vector space, centred on the glyph bounding box
    p=TextPath((0,0),ch,size=1,prop=FontProperties(family='DejaVu Sans',weight='bold')); bb=p.get_extents()
    g=np.linspace(-1,1,801); X,Y=np.meshgrid(g,g); c=np.array([(bb.x0+bb.x1)/2,(bb.y0+bb.y1)/2])
    m=p.contains_points(np.c_[X.ravel()+c[0],Y.ravel()+c[1]]).reshape(X.shape); s=np.sqrt(area/(m.sum()*(g[1]-g[0])**2))
    return p.contains_points(np.c_[QX.ravel()/s+c[0],QY.ravel()/s+c[1]]).reshape(QX.shape)

def lens(L,u,vertical=False):
    # Fourier shift theorem for a mask at the lens. Half-pixel origin
    # contributes a per-mode phase which cancels in each marginal CSD.
    N=round(160*L); dq=2*np.pi/L
    x=(np.arange(N)-N//2+.5)*L/N; X,Y=np.meshgrid(x,x)
    j=np.arange(-40,41); jx,jy=np.meshgrid(j,j)
    sel=letter(jx*dq,jy*dq,(2*np.pi)**2/.52)
    field=np.exp(-(X**2+Y**2)/4+1j*u*X*Y)
    stop=(X>=0) if vertical else (Y>=0)
    q=(np.arange(N)-N//2)*dq
    idx=np.where(abs(q)<(300 if u else 40))[0][::3 if u else 1]
    def modes(e):
        h=fftshift(fft2(e,norm='ortho'))
        return np.stack([h[np.ix_(idx-b,idx-a)].ravel() for a,b in zip(jx[sel],jy[sel])],1).astype('complex64')
    A=modes(field); D=modes(field*stop)
    I,J=[np.sum(abs(M)**2,1,dtype='float64') for M in (A,D)]
    B=float(np.sqrt(I*J).sum()**2/(I.sum()*J.sum()))
    r=dict(L=L,u=u,edge='vertical' if vertical else 'horizontal',B=B,modes=int(sel.sum()),scores={})
    for t in ([.001] if vertical else [.0001,.001,.01]):
        lit=(I>t*I.max())&(J>t*J.max())
        w=J*lit
        refs=np.random.default_rng(0).choice(len(I),512,p=w/w.sum())
        ids,inv=np.unique(refs,return_inverse=True)
        curves=[]
        for M,H in [(A,I),(D,J)]:
            Y0=np.ascontiguousarray(M[lit]/np.sqrt(H[lit,None]),dtype=np.complex64)
            stats=[]
            for ii in range(0,len(ids),32):
                b=ids[ii:ii+32]
                def sample(V):
                    return np.abs(V@np.ascontiguousarray((M[b]/np.sqrt(H[b,None])).conj().T,dtype=np.complex64))**2
                Z=sample(Y0)
                if M is A: curves.append(Z)
                else:
                    R=curves[ii//32]
                    dot=lambda a,b: np.sum(a*b,axis=0,dtype='float64')
                    stats.extend(dot(R,Z)/np.sqrt(dot(R,R)*dot(Z,Z)))
        c=np.array(stats)[inv]
        assert np.all((c>=0)&(c<1.00001))
        r['scores'][str(t)]=dict(mean=float(c.mean()),first64=float(c[:64].mean()),p05=float(np.quantile(c,.05)),median=float(np.median(c)),low=float(c.min()),below90=float(np.mean(c<.9)),values=c.tolist())
    return r

def robustness():
    rows=[]
    for L,u,v in [(10,0,False),(10,60,False),(12,60,False),(10,0,True),(10,60,True),(12,0,False)]:
        r=lens(L,u,v); rows.append(r)
        print(L,u,v,r['B'],[{k:round(v,5) for k,v in s.items() if k!='values'} for s in r['scores'].values()],flush=True)
    return rows

def four(A,D):
    # Intensities at one balanced output for phase steps on the second path
    frames=np.array([np.sum(abs(A+s*D)**2,axis=-1)/2 for s in [1,1j,-1,-1j]])
    return (frames[0]-frames[2]+1j*(frames[3]-frames[1]))/2,frames

def tests():
    rng=np.random.default_rng(4982786); rows=[]
    for rank in [1,4,16,32]:
        for typ in ['binary','gray']:
            for trial in range(24):
                A=rng.standard_normal((32,rank))+1j*rng.standard_normal((32,rank))
                A/=np.linalg.norm(A)
                t=rng.random(32) if typ=='gray' else (rng.permutation(32)<(trial+3))
                D=t[:,None]*A; Q=float(np.linalg.norm(D)**2)
                for plane in ['mask','mixed']:
                    if plane=='mixed':
                        U=np.linalg.qr(rng.standard_normal((32,32))+1j*rng.standard_normal((32,32)))[0]
                        A=U@A; D=U@D
                    g,frames=four(A,D)
                    F=float(np.linalg.svd(A.conj().T@D,compute_uv=False).sum()**2/Q)
                    V=float(abs(g.sum())/frames.sum(1).mean())
                    visF=V*(1+Q)/2
                    h=np.linalg.norm(A,axis=1)*np.linalg.norm(D,axis=1)/np.sqrt(Q)
                    B=h.sum()**2
                    g/=np.sqrt(Q)
                    p1=h.sum()-abs(g).sum(); p2=abs(g).sum()-g.sum().real
                    assert min(p1,p2)>-1e-11 and B>=F-1e-11
                    if plane=='mask': assert abs(B-F)<1e-11
                    if rank==1: assert abs(p1)<1e-11
                    if typ=='binary':assert abs(V/(2-V)-F)<1e-11
                    rows.append(dict(rank=rank,mask=typ,trial=trial,plane=plane,Q=Q,F=F,B=float(B),V=V,
                              modal=float(p1),phase=float(p2),error=abs(visF**2/Q-F),gap_error=float(abs(np.sqrt(B)-np.sqrt(F)-p1-p2))))
    assert max(r['error'] for r in rows)<1e-11
    return rows

def vortex(N,L,delta,angle):
    # Eq. 3 of X. Liu et al. (2017), with a centred sector and symmetric edge sampling
    x=(np.arange(N)-N//2)*L/N; X,Y=np.meshgrid(x,x); w=.68; r=(X*X+Y*Y)/w**2
    a=(X-1j*Y)*(2-2*r)*np.exp(-r); a/=np.linalg.norm(a)
    if angle==90: mask=(X<abs(Y))|((X==abs(Y))&(Y>0))
    else: mask=(X<0)|((X==0)&(Y>0))
    Q=float(np.sum(abs(a*mask)**2))
    transform=lambda b: fftshift(fft2(np.fft.ifftshift(b),norm='ortho'))
    H,K=transform(a),transform(a*mask)
    q=2*np.pi*(np.arange(N)-N//2)/L
    b=np.exp(-.5*(q*delta)**2); b[abs(q*delta)>5]=0; b/=b.sum()
    # Circular convolution on the sampled focal grid for diagonal and inter-arm terms
    p=np.fft.ifftshift(np.outer(b,b))
    conv=lambda z:np.fft.ifft2(fft2(z)*fft2(p))
    I,J=[np.maximum(conv(abs(z)**2).real,0) for z in (H,K)]
    frames=np.array([conv(abs(H+s*K)**2/2).real for s in [1,1j,-1,-1j]])
    g=(frames[0]-frames[2]+1j*(frames[3]-frames[1]))/2
    V=abs(g.sum())/frames.sum((1,2)).mean()
    h=np.sqrt(I*J/Q)
    m1=h.sum()-abs(g).sum()/np.sqrt(Q); m2=(abs(g).sum()-g.sum().real)/np.sqrt(Q)
    assert abs(V/(2-V)-Q)<1e-11
    assert abs(m1+m2-h.sum()+np.sqrt(Q))<1e-11
    # Moving pairs in a central field, no wrapping of the second coordinate
    j=np.arange(-N//4+1,N//4); yy,xx=np.meshgrid(j,j,indexing='ij')
    C=[]
    for factor in (-1,2):
        ix=(yy+N//2,xx+N//2); iy=(factor*yy+N//2,factor*xx+N//2)
        lit=np.logical_and.reduce([Z[i]>1e-3*Z.max() for Z in (I,J) for i in (ix,iy)])
        idx=np.nonzero(b)[0]-N//2
        s,t=np.meshgrid(idx,idx)
        wt=b[s+N//2]*b[t+N//2]
        def doc(T,R):
            def vals(m):
                return T[(m*yy[lit,None]-s.ravel()+N//2)%N,(m*xx[lit,None]-t.ravel()+N//2)%N]
            return abs(np.sum(vals(1)*vals(factor).conj()*wt.ravel(),axis=1))**2/(R[ix][lit]*R[iy][lit])
        v,z=doc(H,I),doc(K,J)
        C.append(float(v@z/np.linalg.norm(v)/np.linalg.norm(z)))
    return dict(N=N,L=L,delta=delta,angle=angle,P=Q,V=float(V),Fvis=float(V/(2-V)),B=float(h.sum()**2),modal=float(m1),phase=float(m2),opposite=C[0],double=C[1])

def optical():
    return [vortex(N,L,d,a) for N,L in [(256,12),(512,12),(512,18)] for d in [.68,.55] for a in [90,180]]

def controls():
    rng=np.random.default_rng(25760111)
    data=[]
    for P in [.1,.25,.5,.75,.9]:
        A=np.array([[np.sqrt(P)],[np.sqrt(1-P)]])
        D=A*np.array([[1],[0]])
        _,frames=four(A,D)
        prob=frames.sum(1)/frames.sum()
        for n in [10000,100000]:
            f=rng.poisson(prob*n,(5000,4))
            vis=2*np.hypot(f[:,0]-f[:,2],f[:,3]-f[:,1])/f.sum(1)
            est=vis/(2-vis)
            data.append(dict(P=P,counts=n,bias=float(est.mean()-P),rmse=float(np.sqrt(np.mean((est-P)**2)))))
    # A maximally mixed input and a sign flip: identical marginals, zero integrated fringes.
    A=np.eye(2)/np.sqrt(2);D=np.diag([1,-1])@A
    assert abs(four(A,D)[0].sum())<1e-12
    assert abs(np.linalg.svd(A.T@D,compute_uv=False).sum()**2-1)<1e-12
    # Single pixel of a binary mask, discarding its shadow, gives unit visibility.
    D=np.diag([1,0])@A
    g,h=four(A,D)
    assert np.isclose(abs(g[0])/h[:,0].mean(),1)
    # The missing-power interval must enclose root fidelity.
    errors=[]
    for trial in range(200):
        A=rng.standard_normal((32,6))+1j*rng.standard_normal((32,6)); A/=np.linalg.norm(A)
        D=A*rng.random((32,1));q=np.linalg.norm(D)**2
        U=np.linalg.qr(rng.standard_normal((32,32))+1j*rng.standard_normal((32,32)))[0]
        a=(U@A)[:28]; d=(U@D)[:28]/np.sqrt(q)
        h=abs(four(a,d)[0].sum()); missing=np.sqrt((1-np.linalg.norm(a)**2)*(1-np.linalg.norm(d)**2))
        root=np.linalg.svd(A.conj().T@D,compute_uv=False).sum()/np.sqrt(q)
        errors.append(max(0.,abs(root-h)-missing))
    assert max(errors)<1e-12
    return dict(poisson=data,apertures=len(errors),violation=float(max(errors)))

def plot(out,rows,vortex_rows,rob):
    fig,axs=plt.subplots(1,3,figsize=(9,3.15),layout='constrained')
    colors=['#14668c','#b94716']
    ax=axs[0]
    for i,kind in enumerate(['binary','gray']):
        a=[r for r in rows if r['plane']=='mixed' and r['mask']==kind]
        ax.scatter([r['F'] for r in a],[(r['V']*(1+r['Q']))**2/(4*r['Q']) for r in a],s=11,facecolor='none',edgecolor=colors[i],label=['Binary','Graded'][i])
    ax.plot([0,1],[0,1],lw=.7,c='.3');ax.legend(frameon=False,loc='upper left',fontsize=8)
    ax.set(xlabel='Mode overlap fidelity',ylabel='Four-step estimate',title='(a)  Matched arms')
    ax=axs[1];v=vortex_rows[-4:];j=np.arange(4)
    ax.bar(j,[r['modal'] for r in v],color=colors[0],label='Local mismatch')
    ax.bar(j,[r['phase'] for r in v],bottom=[r['modal'] for r in v],color=colors[1],label='Phase')
    ax.set_xticks(j,[str(r['angle'])+'°\n'+str(r['delta']) for r in v])
    ax.set(ylabel=r'$\sqrt{B}-\sqrt{F}$',xlabel='Sector and width (mm)',title='(b)  Vortex beam',ylim=(0,.37))
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    ax=axs[2]
    for i,r in enumerate(rob[:2]):
        c=np.sort(r['scores']['0.001']['values'])
        ax.step(c,np.arange(1,len(c)+1)/len(c),where='post',color=colors[i],label=['No cross-phase','Cross-phase'][i])
    ax.axvline(.9,ls=':',c='0.45')
    ax.set(xlabel='Coherence score C',ylabel='Cumulative fraction',title='(c)  Image link',xlim=(.2,1.015),ylim=(-.02,1.03))
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    for ax in axs:
        ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8);ax.title.set_fontsize(10)
    fig.savefig(out/'Fig4_receiver.pdf',bbox_inches='tight')
    return fig

def run(out='outputs'):
    out=Path(out);out.mkdir(exist_ok=True)
    a=tests();b=optical();c=robustness();d=controls()
    for name,records in [('interference',a),('vortex',b),('robustness',c),('controls',d)]:
        (out/(name+'.json')).write_text(json.dumps(records,indent=1))
    print('Maximum fidelity error:',max(r['error'] for r in a))
    print('Maximum gap error:',max(r['gap_error'] for r in a))
    print('Detector controls:',d)
    return plot(out,a,b,c)

if __name__=='__main__':
    run()
