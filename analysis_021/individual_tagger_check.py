from analyze_021 import *
raw=np.load(CACHE);a,b=raw['a'],raw['b']
take=np.arange(0,len(a),10)
t=a[take]*1e-12
grid=take*1e-5
res=[];st={}
for label,v in (('TTX',a),('HH',b)):
    y=v[take].astype(float)
    info,line,r=stats(grid,y)
    # Average samples over actual server-time bins.
    ix=np.floor(t/.05).astype(int)
    count=np.bincount(ix)
    value=np.bincount(ix,weights=r)/np.maximum(count,1)
    mid=np.bincount(ix,weights=t)/np.maximum(count,1)
    valid=count>0
    q=np.c_[mid[valid],value[valid]]
    res.append(q)
    st[label]={'period_ps':info['slope_ps_per_s']*1e-5,'individual_residual_std_ps':r.std(),'50ms_mean_std_ps':value[valid].std(),'50ms_mean_ptp_ps':np.ptp(value[valid])}
dump('individual_tagger_summary.json',st)
np.savez(OUT/'individual_tagger_phases.npz',ttx=res[0],hh=res[1])
print(st)
fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True,sharey=True,layout='constrained')
for one,q,label,color in zip(ax,res,('TTX ch3','HH ch7'),('tab:blue','tab:orange')):
    one.plot(q[:,0],q[:,1],lw=.6,color=color)
    one.set_ylabel(label+' residual (ps)')
    one.grid(alpha=.2)
ax[1].set_xlabel('Time after matched first trigger (s)')
fig.suptitle('Each tagger relative to its own best affine trigger grid · 50 ms averages')
fig.savefig(OUT/'individual_tagger_phases.png',dpi=170)
