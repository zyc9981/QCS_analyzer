"""Independent integer-timestamp Gaussian fits in representative 2 s windows."""
from analyze_021 import *
from scipy.optimize import curve_fit
from qcs_analyzer.qcs_kernal import g2_histogram_numba
trace=np.load(OUT/'pipeline_trace.npz')
meta=json.loads((OUT/'input_audit.json').read_text())
origin1,origin2=meta['origin1_ps'],meta['origin2_ps']
rows=[]
def lookup(ds,target):
    l,r=0,len(ds)
    while l<r:
        m=(l+r)//2
        if ds[m]<target:l=m+1
        else:r=m
    return l
def gaussian(x,amp,mu,sigma,bg):
    return amp*np.exp(-.5*((x-mu)/sigma)**2)+bg
with h5py.File(SOURCE,'r',rdcc_nbytes=64_000_000) as f:
    for idx in np.linspace(0,len(trace['center'])-1,12,dtype=int):
        mid=trace['center'][idx]
        datasets=[]
        for i,origin in ((1,origin1),(2,origin2)):
            ds=f[f't{i}_ps'];cc=f[f'ch{i}']
            l,r=lookup(ds,origin+round(mid-1e12)),lookup(ds,origin+round(mid+1e12))
            datasets.append((ds[l:r]-origin,cc[l:r]))
        a=datasets[0][0][datasets[0][1]==1]
        b=datasets[1][0][datasets[1][1]==6]
        rt=datasets[0][0][datasets[0][1]==2]
        fits=[]
        for vals,key in ((b,'tau'),(rt,'tau_rt')):
            center=int(round(trace[key][idx]))
            edges=np.arange(center-2000,center+2001,10)
            hist=g2_histogram_numba(a,vals,edges,Ta_s=2,chA=1,chB=6,time_bin_ps_init=10)
            x=hist['centers']-center;y=hist['histogram_raw']
            use=abs(x)<600
            p,cov=curve_fit(gaussian,x[use],y[use],p0=[y.max(),0,100,np.median(y)],sigma=np.sqrt(y[use]+1),absolute_sigma=True,maxfev=10000)
            fits.extend([center+p[1],np.sqrt(cov[1,1])])
        rows.append([idx,mid*1e-12,*fits,trace['tau'][idx],trace['tau_rt'][idx],trace['tau_ref'][idx]])
        print(np.round(rows[-1],4),flush=True)
np.savetxt(OUT/'independent_optical_checks.csv',rows,delimiter=',',header='index,time_s,tau_gaussian_ps,tau_gaussian_se_ps,rt_gaussian_ps,rt_gaussian_se_ps,tau_pipeline_ps,rt_pipeline_ps,reference_ps',comments='')
