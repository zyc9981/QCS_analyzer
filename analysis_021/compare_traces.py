from reference_analysis import *
z=np.load(OUT/'pipeline_trace.npz')
t=z['center']*1e-12
raw=np.load(CACHE);a,b=raw['a'],raw['b']
reconstructed=[]
for mid in z['center']:
    lo,hi=np.searchsorted(a,[mid-1e12,mid+1e12],side='left')
    hi=np.searchsorted(a,mid+1e12,'right')
    x=(a[lo:hi]-round(mid))*1e-12
    y=b[lo:hi]-a[lo:hi]
    dx=x-x.mean();slope=np.dot(dx,y-y.mean())/np.dot(dx,dx)
    reconstructed.append(y.mean()-slope*x.mean())
reconstructed=np.asarray(reconstructed)
metrics={}
series={k:z[k] for k in ('tau','tau_ref','tau_rt','epsilon')}
series['tau_minus_ref']=z['tau']-z['tau_ref']
series['epsilon_minus_ref']=z['epsilon']-z['tau_ref']
residuals={}
for name,y in series.items():
    st,line,r=stats(t,y)
    metrics[name]=st;residuals[name]=r
metrics['reference_reconstruction_max_abs_difference_ps']=float(np.max(np.abs(reconstructed-z['tau_ref'])))
for key in ('tau','tau_rt','epsilon'):
    x,y=residuals['tau_ref'],residuals[key]
    metrics[key]['correlation_with_reference']=float(np.corrcoef(x,y)[0,1])
    metrics[key]['gain_vs_reference']=float(np.dot(x,y)/np.dot(x,x))
    lags=np.arange(-10,11)
    correlations=[]
    for lag in lags:
        aa=x[max(0,lag):len(x)+min(0,lag)]
        bb=y[max(0,-lag):len(y)-max(0,lag)]
        correlations.append(np.corrcoef(aa,bb)[0,1])
    best=int(np.argmax(np.abs(correlations)))
    metrics[key]['max_abs_correlation_lag_s']=int(lags[best]*2)
    metrics[key]['broad_sinusoid']=spectral(t,series[key],fmin=1/(t[-1]-t[0]),fmax=.03)
metrics['reference_broad_sinusoid']=spectral(t,z['tau_ref'],fmin=1/(t[-1]-t[0]),fmax=.03)
dump('matched_trace_summary.json',metrics)
np.savetxt(OUT/'matched_traces.csv',np.c_[t,reconstructed,*series.values(),*residuals.values()],delimiter=',',header=','.join(['time_s','reference_reconstructed_ps',*series.keys(),*[k+'_residual_ps' for k in series]]),comments='')
fig,ax=plt.subplots(3,1,figsize=(11,9),layout='constrained',sharex=True)
for key,color in (('tau','tab:blue'),('tau_ref','tab:orange'),('tau_rt','tab:green')):
    ax[0].plot(t,residuals[key],'.-',ms=3,lw=1,label=key,color=color)
ax[0].set_ylabel('Full-record line removed (ps)');ax[0].legend()
for key,color in (('tau_minus_ref','tab:purple'),('epsilon_minus_ref','tab:red'),('tau_rt','tab:green')):
    ax[1].plot(t,residuals[key],'.-',ms=3,lw=1,label=key,color=color)
ax[1].set_ylabel('Residual after cancellation (ps)');ax[1].legend()
ax[2].scatter(residuals['tau_ref'],residuals['tau'],s=13,label='tau vs reference')
ax[2].set_xlabel('Reference residual (ps)');ax[2].set_ylabel('Forward photon residual (ps)')
# Override shared-x for scatter by replacing the final panel in a separate figure.
fig.delaxes(ax[2])
ax2=fig.add_subplot(3,1,3)
ax2.scatter(residuals['tau_ref'],residuals['tau'],s=13)
xx=np.array([-100,100]);ax2.plot(xx,xx,color='.4',ls='--')
ax2.set_xlabel('Reference residual (ps)');ax2.set_ylabel('Forward photon residual (ps)');ax2.grid(alpha=.2)
ax[1].set_xlabel('Time after matched first trigger (s)')
for one in ax[:2]:one.grid(alpha=.2)
fig.savefig(OUT/'optical_cancellation.png',dpi=170)
print(json.dumps(metrics,default=plain,indent=2),flush=True)
