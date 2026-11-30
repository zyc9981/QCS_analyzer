"""Read-only reconstruction of recording 021. Run from the repository root."""
from pathlib import Path
import sys,json,gc
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import minimize_scalar
from qcs_analyzer import timetag_correction_sep_short
from qcs_analyzer.qcs_kernal import qcs_kernal_sep_readonly

SOURCE=Path('/home/zyc/QCS/20261125_QCS_2Node_LinkVerification/021_100MHz_Qfree_sep.h5')
OUT=Path(__file__).resolve().parent
CACHE=Path('/tmp/qcs_021_integer_refs.npz')
def plain(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
def dump(name,data):
    (OUT/name).write_text(json.dumps(data,default=plain,indent=2))
def stats(t,y):
    p=np.polyfit(t-t.mean(),y,1)
    trend=np.polyval(p,t-t.mean());r=y-trend
    return {'n':len(t),'slope_ps_per_s':p[0],'raw_std_ps':y.std(),'detrended_std_ps':r.std(),'raw_ptp_ps':np.ptp(y),'detrended_ptp_ps':np.ptp(r)},trend,r
def window_refs(a,b,width,step=None,offset=0,estimator='line'):
    step=width if step is None else step
    duration=min(a[-1],b[-1])*1e-12
    rows=[]
    for start in np.arange(offset,duration-width+1e-9,step):
        l,r=np.searchsorted(a,[round(start*1e12),round((start+width)*1e12)],side='left')
        r=np.searchsorted(a,round((start+width)*1e12),'right')
        if r-l<2:continue
        x=(a[l:r]-round((start+width/2)*1e12))*1e-12
        y=b[l:r]-a[l:r]
        if estimator=='line':
            # Explicit centered least squares, independent of polyfit.
            dx=x-x.mean()
            slope=np.dot(dx,y-y.mean())/np.dot(dx,dx)
            value=y.mean()-slope*x.mean()
        elif estimator=='median':value=np.median(y)
        else:value=y.mean()
        rows.append([start+width/2,value,len(y),y.std(),y.min(),y.max()])
    return np.array(rows)

def extract_and_pipeline():
    with h5py.File(SOURCE) as f:
        inputs=[f[k][:] for k in ('t1_ps','ch1','t2_ps','ch2')]
        meta={'source':str(SOURCE),'attrs':dict(f.attrs),'arrays':{k:{'shape':list(f[k].shape),'dtype':str(f[k].dtype)} for k in f}}
    t1,c1,t2,c2=inputs
    metadata=[]
    refs=[]
    for t,c,ch in ((t1,c1,3),(t2,c2,7)):
        rr=t[c==ch]
        d=np.diff(rr)
        bad=np.flatnonzero((d<5_000_000)|(d>15_000_000))
        # Check full acquisition ordering in bounded blocks, including boundaries.
        reversed_count=0
        for i in range(0,len(t),1_000_000):
            q=t[max(0,i-1):i+1_000_000]
            reversed_count+=int(np.count_nonzero(q[1:]<q[:-1]))
        metadata.append({'reference_count':len(rr),'first_ps':int(rr[0]),'last_ps':int(rr[-1]),'interval_min_ps':d.min(),'interval_max_ps':d.max(),'interval_median_ps':np.median(d),'duplicates':int(np.sum(d==0)),'nonmonotonic_ref':int(np.sum(d<0)),'nonmonotonic_full_stream':reversed_count,'irregular_intervals':len(bad),'first_irregular':[(int(rr[i]-rr[0]),int(d[i])) for i in bad[:20]],'channel_counts':{int(k):int(np.count_nonzero(c==k)) for k in np.unique(c)}})
        refs.append(rr)
    a,b=refs
    cutoff=int(t1.min())+10**12
    a=a[a>=cutoff]
    b=b[-len(a):]
    assert len(b)==len(a)
    origin1,origin2=int(a[0]),int(b[0])
    a=a-origin1;b=b-origin2
    np.savez(CACHE,a=a,b=b,origin1=origin1,origin2=origin2)
    meta.update({'streams':metadata,'aligned_reference_count':len(a),'origin1_ps':origin1,'origin2_ps':origin2})
    dump('input_audit.json',meta)
    print('REFERENCE AUDIT',json.dumps(meta,default=plain),flush=True)
    del refs,a,b
    corrected=timetag_correction_sep_short(*inputs,time_start_s=1,return_parameters=True)
    del inputs,t1,c1,t2,c2;gc.collect()
    dump('correction.json',corrected[-1])
    plt.show=lambda *args,**kwargs:None
    trace=qcs_kernal_sep_readonly(*corrected[:4],Ta_s_init=2,Ta_s_max=2,Ta_rt_s_max=2,Ta_ref_s=2,
        fit_curve='g2calib_2',time_bin_ps_init=10,tau_span_ps_init=1_000_000,Freq=50e6)
    fields={k:v for k,v in trace.items() if not k.startswith('figure')}
    np.savez(OUT/'pipeline_trace.npz',**fields)
    for k in ('tau','tau_ref','tau_rt','epsilon','tau_diff'):
        st,_,_=stats(trace['center']*1e-12,trace[k])
        print('PIPELINE',k,st,flush=True)
    plt.close('all')
    print('Pipeline complete',flush=True)

if __name__=='__main__':
    extract_and_pipeline()
