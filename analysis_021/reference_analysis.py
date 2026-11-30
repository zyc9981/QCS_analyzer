"""Quantify integer reference differences and window sensitivity."""
from analyze_021 import *
def spectral(t,y,fmin=None,fmax=5):
    if fmin is None:fmin=1/(t[-1]-t[0])
    _,_,r=stats(t,y)
    dt=np.median(np.diff(t)); nfft=max(16384,2**int(np.ceil(np.log2(len(t)*8))))
    f,p=signal.periodogram(r,fs=1/dt,window='hann',nfft=nfft)
    use=(f>=fmin)&(f<=min(fmax,.49/dt))
    candidates=signal.find_peaks(p)[0]
    candidates=candidates[use[candidates]]
    top=candidates[np.argsort(p[candidates])[-5:][::-1]]
    if not len(top):return {}
    best=top[0]; f0=f[best]
    def solve(freq):
        x=t-t.mean()
        design=np.c_[np.ones(len(t)),x,np.cos(2*np.pi*freq*x),np.sin(2*np.pi*freq*x)]
        coeff=np.linalg.lstsq(design,y,rcond=None)[0]
        residual=y-design@coeff
        return residual@residual,coeff
    opt=minimize_scalar(lambda f:solve(f)[0],bounds=(max(fmin,f0-1/(t[-1]-t[0])),min(fmax,f0+1/(t[-1]-t[0]))),method='bounded',options={'xatol':1e-10})
    ss,c=solve(opt.x)
    return {'frequency_hz':opt.x,'period_s':1/opt.x,'sinusoid_semiamplitude_ps':np.hypot(c[2],c[3]),'line_plus_sine_residual_std_ps':np.sqrt(ss/len(t)),'top_periods_s':(1/f[top]).tolist(),'top_powers':p[top].tolist()}
if __name__=='__main__':
    raw=np.load(CACHE);a,b=raw['a'],raw['b']
    audit={}
    variations={}
    for width,step,offset in ((.05,.05,0),(.1,.1,0),(.5,.5,0),(1,1,0),(2,2,0),(2,1,0),(2,2,.5),(2,2,1),(5,5,0)):
        label=f'w{width}_step{step}_offset{offset}'
        q=window_refs(a,b,width,step,offset)
        np.savez(OUT/(label+'.npz'),trace=q)
        st,line,r=stats(q[:,0],q[:,1]); spec=spectral(q[:,0],q[:,1])
        audit[label]={'statistics':st,'spectrum':spec}
        print(label,audit[label],flush=True)
        variations[label]=q
    # Median estimates avoid linear fitting entirely.
    q=window_refs(a,b,2,estimator='median')
    np.savez(OUT/'median_2s.npz',trace=q)
    audit['median_2s']={'statistics':stats(q[:,0],q[:,1])[0],'spectrum':spectral(q[:,0],q[:,1])}
    fine=variations['w0.05_step0.05_offset0']
    for i,(lo,hi) in enumerate(((0,100),(100,200),(200,300))):
        m=(fine[:,0]>=lo)&(fine[:,0]<hi)
        audit[f'segment_{i}']= {'statistics':stats(fine[m,0],fine[m,1])[0],'spectrum':spectral(fine[m,0],fine[m,1])}
    # Individual trigger residuals versus an affine ideal pulse grid.
    n=min(len(a),len(b))
    picks=np.arange(0,n,100,dtype=np.int64)
    index=np.arange(n,dtype=np.int64)
    # Save a bounded subsample for inspection at 1 ms cadence.
    trace=np.c_[a[picks]*1e-12,(b[picks]-a[picks])]
    np.savez(OUT/'individual_pairs_1ms.npz',trace=trace)
    dump('reference_summary.json',audit)
    fig,ax=plt.subplots(3,1,figsize=(11,9),layout='constrained')
    q=variations['w2_step2_offset0'];st,line,r=stats(q[:,0],q[:,1])
    ax[0].plot(q[:,0],q[:,1],'.-',label='2 s electrical estimate')
    ax[0].plot(q[:,0],line,label='One linear fit for full record')
    ax[0].set_ylabel('Node − server (ps)');ax[0].legend()
    ax[1].plot(fine[:,0],stats(fine[:,0],fine[:,1])[2],lw=.6,alpha=.6,label='50 ms windows')
    ax[1].plot(q[:,0],r,'o-',ms=3,label='2 s windows')
    ax[1].set_ylabel('Line-removed offset (ps)');ax[1].legend()
    ax[2].plot(trace[:,0],stats(trace[:,0],trace[:,1])[2],'.',ms=1,alpha=.5,label='Individual pairs, sampled every 100th pulse')
    ax[2].set_xlim(30,40);ax[2].set_ylabel('Pair residual (ps)');ax[2].legend()
    for one in ax:one.set_xlabel('Time after matched first trigger (s)');one.grid(alpha=.2)
    fig.savefig(OUT/'reference_reconstruction.png',dpi=170)
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for label in ('w0.05_step0.05_offset0','w0.5_step0.5_offset0','w2_step2_offset0','w2_step1_offset0','w2_step2_offset0.5','w5_step5_offset0'):
        q=variations[label];rr=stats(q[:,0],q[:,1])[2]
        axes[0].plot(q[:,0],rr,label=label,alpha=.75,lw=.8)
        f,p=signal.periodogram(rr,fs=1/np.median(np.diff(q[:,0])),window='hann',nfft=16384)
        axes[1].plot(f,p,label=label)
    axes[0].set_xlim(20,60);axes[0].set_ylabel('Residual (ps)');axes[0].legend(fontsize=8)
    axes[1].set_xlim(1/300,5);axes[1].set_xscale('log');axes[1].set_yscale('log');axes[1].set_xlabel('Frequency (Hz)');axes[1].set_ylabel('Hann PSD (ps²/Hz)')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(OUT/'window_and_spectrum.png',dpi=170)
