"""Build the executed-research artifact for the joystick ECoG dataset."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)}


def code(text, hidden=False):
    metadata = {"jupyter": {"source_hidden": True}} if hidden else {}
    return {"cell_type": "code", "execution_count": None, "metadata": metadata,
            "outputs": [], "source": dedent(text).strip().splitlines(True)}


cells = [
md(r"""
# Error is not one thing
## A mechanism-oriented research notebook for continuous joystick ECoG

**Headline question**

> How are local theta and beta power associated with tracking-error magnitude and the transition from error growth to error reduction, and do these associations change over time-on-task?

This notebook is a second-stage research artifact. It begins by auditing assumptions made in the preliminary notebook, then follows a short chain of questions rather than producing a gallery of plots.

### Questions

1. What temporal and block structure is hidden in the stored arrays?
2. Is cursor–target distance mostly an unexpected mistake, or predictable pursuit lag and path geometry?
3. What do theta and beta do around high-error transitions into successful correction?
4. At the **same error magnitude**, does activity differ while error is growing versus shrinking?
5. Can strictly past theta/beta features improve blocked prediction of an upcoming correction?

The analysis is exploratory and subject-specific. Four clinical recordings with different coverage do not support population-level localization claims.
"""),
md(r"""
## What the cited papers do—and do not—predict

| Source | Result relevant here | Consequence for this notebook |
|---|---|---|
| [Arrighi et al., 2016](https://doi.org/10.1371/journal.pone.0150265) | Frontal-midline 5–7 Hz activity followed visual error feedback and preceded discrete-reach correction; the relation was partly threshold-like. | Examine nonlinear error–theta curves and correction-locked timing. Late-task attenuation is a new hypothesis, not a replication. |
| [Mutha et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3235559/) | Right-frontal lesions impaired online correction to unexpected rotations while sparing across-trial learning. | RH motivates a **lateral right-frontal case study**, not a theta-specific or group localization test. |
| [Chung et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5183516/) | Higher visual gain co-occurred with lower error and stronger sensorimotor beta desynchronization during correction. | This does not imply “larger error → more beta ERD.” Separate beta suppression during correction from later rebound. |
| [Tan et al., 2014](https://pubmed.ncbi.nlm.nih.gov/24741058/) | Larger reach errors predicted a smaller **post-movement beta rebound**. | Continuous tracking has no clean movement end, so look separately at the correction period and post-correction beta. |
| [Wilken et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10275727/) | “Initial tracking” meant the first 500 ms of each trial and contrasted predictable with random trajectories. | It does not predict high alpha/beta in the first recording block. |
| [Schalk et al., 2007](https://www.schalklab.org/sites/default/files/misc/Decoding%20two-dimensional%20movement%20trajectories%20using%20electrocorticographic%20signals%20in%20humans.pdf) | The source study decoded cursor kinematics; it did not test theta/error processing. | Error correction is a novel re-analysis. Kinematics, circular phase, lag, and channel quality are essential controls. |

Terminology matters: continuous beta power is called **higher/lower beta power**. “Desynchronization” and “rebound” are used only for event-baselined changes.
"""),
code(r"""
from pathlib import Path
import warnings
import numpy as np
from scipy.io import loadmat
from scipy import signal, stats
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=RuntimeWarning)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.figsize': (11,4), 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

FS_ECOG = 1000
FS_NEURAL = 250
FS_BEHAVIOR = 25
TARGET_RADIUS_APPROX = 14000
PROJECT_ROOT = next(
    (candidate for candidate in (Path.cwd(), *Path.cwd().parents)
     if (candidate / 'pyproject.toml').is_file()),
    Path.cwd(),
)
DATA_DIR = PROJECT_ROOT / 'data' / 'raw' / 'joystick_track'
FILES = sorted(DATA_DIR.glob('*_joystick.mat'))
RNG = np.random.default_rng(7)
assert len(FILES) == 4, f'Expected four recordings, found {len(FILES)}'
"""),
md(r"""
### Reusable analysis helpers

This cell is deliberately packaged like a small API. The notebook below uses named operations (`detect_blocks`, `preprocess`, `correction_events`) so the scientific argument stays visible. Expand it when you want implementation details.
"""),
code(r"""
def robust_z(x, axis=0):
    x = np.asarray(x)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    mad = 1.4826*np.nanmedian(np.abs(x-med), axis=axis, keepdims=True)
    return (x-med)/np.maximum(mad, 1e-8)

def contiguous_runs(mask):
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(np.diff(padded.astype(int)) == 1)
    ends = np.flatnonzero(np.diff(padded.astype(int)) == -1)
    return list(zip(starts, ends))

def detect_blocks(tx, ty, fs=FS_BEHAVIOR):
    step = np.hypot(np.diff(tx), np.diff(ty))
    normal_motion = (step > 100) & (step < 2000)
    return [np.arange(a, b+1) for a,b in contiguous_runs(normal_motion)
            if (b-a)/fs >= 50]

def fill_nonfinite(V):
    for ch in range(V.shape[1]):
        bad = ~np.isfinite(V[:,ch])
        if bad.any():
            good = ~bad
            V[bad,ch] = np.interp(np.flatnonzero(bad), np.flatnonzero(good), V[good,ch])
    return V

def band_logpower(V, band):
    sos = signal.butter(4, band, btype='bandpass', fs=FS_NEURAL, output='sos')
    x = signal.sosfiltfilt(sos, V, axis=0)
    return np.log(np.abs(signal.hilbert(x, axis=0))**2 + 1e-20).astype(np.float32)

def block_derivatives(d):
    n = len(d['error']); d['error_smooth'] = np.full(n, np.nan)
    d['derror'] = np.full(n, np.nan); d['speed'] = np.full(n, np.nan)
    for ix in d['blocks']:
        d['error_smooth'][ix] = signal.savgol_filter(d['error'][ix], 11, 2)
        d['derror'][ix] = signal.savgol_filter(
            d['error'][ix], 11, 2, deriv=1, delta=1/FS_BEHAVIOR)
        vx = signal.savgol_filter(d['cx'][ix]/d['radius'], 11, 2, deriv=1, delta=1/FS_BEHAVIOR)
        vy = signal.savgol_filter(d['cy'][ix]/d['radius'], 11, 2, deriv=1, delta=1/FS_BEHAVIOR)
        d['speed'][ix] = np.hypot(vx, vy)

def lag_adjust(d, max_lag_s=1.8):
    d['lag_error'] = np.full(len(d['error']), np.nan)
    lags=[]
    for ix in d['blocks']:
        best=(0, np.inf)
        for lag in np.arange(0, max_lag_s+1/FS_BEHAVIOR, 1/FS_BEHAVIOR):
            k=int(round(lag*FS_BEHAVIOR)); now=ix[k:]; past=ix[:-k] if k else ix
            use=~d['edge'][now]
            score=np.nanmedian(np.hypot(d['cx'][now][use]-d['tx'][past][use],
                                        d['cy'][now][use]-d['ty'][past][use])/d['radius'])
            if score < best[1]: best=(k,score)
        k=best[0]; now=ix[k:]; past=ix[:-k] if k else ix
        d['lag_error'][now]=np.hypot(d['cx'][now]-d['tx'][past],d['cy'][now]-d['ty'][past])/d['radius']
        lags.append(k/FS_BEHAVIOR)
    d['block_lags']=np.asarray(lags)

def preprocess(path):
    names=['subject','TargetPosX','TargetPosY','CursorPosX','CursorPosY','electrodes','data']
    m=loadmat(path, variable_names=names, squeeze_me=True)
    sid=str(m['subject']).upper()

    # Behavior is sample-and-hold: one new frame every 40 stored samples.
    tx0,ty0,cx0,cy0=[np.asarray(m[k],float).ravel() for k in
                     ('TargetPosX','TargetPosY','CursorPosX','CursorPosY')]
    tx,ty,cx,cy=[x[::40] for x in (tx0,ty0,cx0,cy0)]
    blocks=detect_blocks(tx,ty); valid=np.concatenate(blocks)
    block_id=np.full(len(tx),-1,int)
    for b,ix in enumerate(blocks): block_id[ix]=b
    center=np.array([np.median(tx[valid]),np.median(ty[valid])])
    radius=np.median(np.hypot(tx[valid]-center[0],ty[valid]-center[1]))

    # Screen channels before CAR. A decimated robust scale is enough for gross faults.
    V=fill_nonfinite(np.asarray(m['data'],np.float32))
    audit=V[::10]; med=np.median(audit,axis=0)
    scale=np.median(np.abs(audit-med),axis=0)*1.4826
    ratio=scale/np.median(scale); good=(ratio>=.2)&(ratio<=5)&np.isfinite(ratio)
    V=V[:,good]; V-=V.mean(axis=1,keepdims=True)
    V=signal.resample_poly(V,FS_NEURAL,FS_ECOG,axis=0).astype(np.float32)

    theta=robust_z(band_logpower(V,(4,8)),axis=0).astype(np.float32)
    beta=robust_z(band_logpower(V,(13,30)),axis=0).astype(np.float32)

    # Strictly-past 1-s spectral features for the later prediction analysis.
    f,t,S=signal.spectrogram(V,fs=FS_NEURAL,nperseg=FS_NEURAL,
                             noverlap=200,axis=0,mode='psd')
    past=[]
    for lo,hi in ((4,8),(13,30)):
        lp=np.log(np.mean(S[(f>=lo)&(f<=hi)],axis=0)+1e-20)  # channels × windows
        past.append(np.median(robust_z(lp,axis=1),axis=0))
    spec_index=np.rint((t+.5)*FS_BEHAVIOR).astype(int)  # spectrogram time is window center
    del S,V,audit

    n=min(len(tx),len(theta[::10])); keep_spec=spec_index<n
    d=dict(subject=sid,tx=tx[:n],ty=ty[:n],cx=cx[:n],cy=cy[:n],
           blocks=[ix[ix<n] for ix in blocks],block_id=block_id[:n],center=center,radius=radius,
           locs=np.asarray(m['electrodes'],float)[good],good_channels=np.flatnonzero(good),
           scale_ratio=ratio,theta_ch=theta[::10][:n],beta_ch=beta[::10][:n],
           spec_index=spec_index[keep_spec],past_theta=past[0][keep_spec],past_beta=past[1][keep_spec])
    d['theta']=np.median(d['theta_ch'],axis=1); d['beta']=np.median(d['beta_ch'],axis=1)
    d['edge']=(d['cx']==0)|(d['cx']>=32766)|(d['cy']==0)|(d['cy']>=32766)
    delta=np.c_[d['cx']-d['tx'],d['cy']-d['ty']]
    radial=np.c_[d['tx']-center[0],d['ty']-center[1]]
    radial/=np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-8)
    tangent=np.c_[-radial[:,1],radial[:,0]]
    d['radial_error']=np.sum(delta*radial,axis=1)/radius
    d['tangential_error']=np.sum(delta*tangent,axis=1)/radius
    d['error']=np.hypot(delta[:,0],delta[:,1])/radius
    d['phase']=np.mod(np.arctan2(d['ty']-center[1],d['tx']-center[0]),2*np.pi)
    block_derivatives(d); lag_adjust(d)
    return d

def correction_events(d, prominence=.10):
    usable=(d['block_id']>=0)&(~d['edge'])
    height=np.nanpercentile(d['error_smooth'][usable],60); events=[]
    for b,ix in enumerate(d['blocks']):
        peaks,_=signal.find_peaks(d['error_smooth'][ix],height=height,prominence=prominence,
                                  distance=FS_BEHAVIOR)
        for q in peaks:
            k=ix[q]
            if q<FS_BEHAVIOR or q>=len(ix)-FS_BEHAVIOR: continue
            pre=np.mean(d['derror'][k-10:k-2]); post=np.mean(d['derror'][k+2:k+15])
            edge_free=not d['edge'][k-FS_BEHAVIOR:k+FS_BEHAVIOR+1].any()
            if pre>.05 and post<-.05 and edge_free: events.append(k)
    return np.asarray(events,int)
""", hidden=True),
md(r"""
# 1. Data reality check

The ECoG is genuinely 1,000 Hz, but target and cursor coordinates are **sample-and-held for 40 ECoG samples**. Their native temporal resolution is therefore 25 Hz. Differentiating a 250-Hz interpolation of those steps would manufacture ringing and false velocity structure.

Normal target movement also reveals data-derived ~60-second tracking epochs. Short RH/RR fragments, pauses, and reset jumps are excluded from ordinary tracking analyses.
"""),
code(r"""
recordings={}
for p in FILES:
    print('Preprocessing',p.name,'...')
    d=preprocess(p); recordings[d['subject']]=d
print('Done.\n')

print(f"{'ID':<3} {'full epochs':>11} {'usable min':>11} {'channels kept':>15} {'flagged':>12} {'edge %':>9}")
for sid,d in recordings.items():
    valid=d['block_id']>=0; flagged=np.setdiff1d(np.arange(len(d['scale_ratio'])),d['good_channels'])
    print(f"{sid:<3} {len(d['blocks']):11d} {valid.sum()/FS_BEHAVIOR/60:11.2f} "
          f"{len(d['good_channels']):7d}/{len(d['scale_ratio']):<7d} {str(flagged.tolist()):>12} "
          f"{100*d['edge'][valid].mean():9.1f}")
"""),
code(r"""
fig,axes=plt.subplots(len(recordings),1,figsize=(13,7),sharex=False)
for ax,(sid,d) in zip(axes,recordings.items()):
    t=np.arange(len(d['tx']))/FS_BEHAVIOR
    ax.fill_between(t,0,1,where=d['block_id']>=0,color='tab:green',alpha=.25,label='complete tracking epoch')
    ax.fill_between(t,0,1,where=d['edge'],color='tab:red',alpha=.55,label='cursor at edge/saturation')
    ax.set(yticks=[],ylabel=sid,xlim=(0,t[-1]))
axes[-1].set_xlabel('recording time (s)')
axes[0].legend(loc='upper right',ncol=2,frameon=False)
plt.suptitle('Recovered tracking epochs and cursor edge/saturation periods',y=.99)
plt.tight_layout()
"""),
md(r"""
### Why the red periods matter

At a screen/joystick boundary, the cursor cannot express the same movement in every direction. Error peaks there may reflect mechanical saturation rather than neural error monitoring. Primary correction events require an edge-free ±1-second neighborhood. The README specifically documents clipping for GF; for other subjects we conservatively call these **edge/saturation samples**.
"""),
code(r"""
fig,axes=plt.subplots(1,len(recordings),figsize=(4*len(recordings),3.5),sharey=True)
for ax,(sid,d) in zip(axes,recordings.items()):
    x=np.arange(len(d['scale_ratio']))
    ax.scatter(x,d['scale_ratio'],s=22,c=np.where(np.isin(x,d['good_channels']),'0.25','tab:red'))
    ax.axhspan(.2,5,color='tab:green',alpha=.1); ax.axhline(1,color='.5',lw=.7)
    ax.set(title=sid,xlabel='original channel index',yscale='log')
axes[0].set_ylabel('robust channel scale / subject median')
plt.suptitle('Channel QC before common-average reference (red = excluded)',y=1.02)
plt.tight_layout()
"""),
md(r"""
# 2. Is distance mostly an unexpected mistake?

The target traces an almost perfect circle of radius ~14,000 units at ~1 radian/s: one revolution every ~6.28 seconds. We normalize distance by target radius, so `error = 0.5` means half a radius.

Distance mixes at least three phenomena:

- **tangential error:** behind versus ahead of the moving target;
- **radial error:** cutting inside versus overshooting outside the circle;
- deviations remaining after aligning the target to the subject's typical pursuit lag.
"""),
code(r"""
print(f"{'ID':<3} {'radius':>8} {'behind %':>10} {'inside %':>10} {'median radial':>15} {'median tangent':>16}")
for sid,d in recordings.items():
    use=(d['block_id']>=0)&(~d['edge'])
    print(f"{sid:<3} {d['radius']:8.0f} {100*np.mean(d['tangential_error'][use]<0):10.1f} "
          f"{100*np.mean(d['radial_error'][use]<0):10.1f} {np.median(d['radial_error'][use]):15.3f} "
          f"{np.median(d['tangential_error'][use]):16.3f}")
"""),
code(r"""
fig,axes=plt.subplots(2,len(recordings),figsize=(4*len(recordings),7))
phase_edges=np.linspace(0,2*np.pi,9); phase_centers=np.rad2deg((phase_edges[:-1]+phase_edges[1:])/2)
for col,(sid,d) in enumerate(recordings.items()):
    use=(d['block_id']>=0)&(~d['edge']); take=np.flatnonzero(use)[::max(1,use.sum()//8000)]
    axes[0,col].hexbin(d['radial_error'][take],d['tangential_error'][take],gridsize=40,
                       bins='log',mincnt=1,cmap='viridis')
    axes[0,col].axhline(0,color='w',lw=.6); axes[0,col].axvline(0,color='w',lw=.6)
    axes[0,col].set(title=sid,xlabel='radial (+ outside)',ylabel='tangential (+ ahead)')
    b=np.digitize(d['phase'],phase_edges)-1
    med=[np.median(d['error'][use&(b==k)]) for k in range(8)]
    axes[1,col].plot(phase_centers,med,marker='o')
    axes[1,col].set(xticks=[0,90,180,270,360],xlabel='target phase (degrees)',ylabel='median error / radius')
plt.suptitle('Error has direction and depends on position around the circle',y=1.01)
plt.tight_layout()
"""),
md(r"""
### A descriptive lag alignment

For every complete epoch, choose the delay from 0–1.8 s that minimizes median distance between the current cursor and an earlier target position. This is fitted and evaluated on the same epoch, so it is a descriptive decomposition—not a performance score or a causal correction.
"""),
code(r"""
fig,axes=plt.subplots(1,2,figsize=(12,4))
for sid,d in recordings.items():
    raw=[]; residual=[]
    for ix in d['blocks']:
        use=~d['edge'][ix]
        raw.append(np.nanmedian(d['error'][ix][use])); residual.append(np.nanmedian(d['lag_error'][ix][use]))
    x=np.arange(1,len(raw)+1)
    axes[0].plot(x,d['block_lags'],marker='o',label=sid)
    axes[1].plot(x,raw,marker='o',label=f'{sid} raw')
    axes[1].plot(x,residual,marker='x',ls='--',label=f'{sid} lag-aligned')
axes[0].set(xlabel='tracking epoch',ylabel='best descriptive lag (s)',title='Pursuit lag varies across epochs')
axes[1].set(xlabel='tracking epoch',ylabel='median error / radius',title='How much distance is explained by lag?')
axes[0].legend(frameon=False); axes[1].legend(ncol=2,fontsize=8,frameon=False)
plt.tight_layout()
"""),
code(r"""
print('First → last complete epoch (edge-free medians)')
for sid,d in recordings.items():
    vals=[]
    for ix in (d['blocks'][0],d['blocks'][-1]):
        use=~d['edge'][ix]; vals.append(np.nanmedian(d['error'][ix][use]))
    print(f'{sid}: {vals[0]:.3f} → {vals[1]:.3f} radius units ({100*(vals[1]/vals[0]-1):+.1f}%)')
"""),
md(r"""
The correct temporal language is now **first/last complete tracking epoch**, not recording quartiles. A performance change can still reflect practice, fatigue, strategy, discomfort, or edge interactions; “learning” requires more evidence.
"""),
md(r"""
# 3. Does theta scale with error, and does that relationship attenuate?

We summarize non-overlapping 0.4-second, edge-free windows. Within each epoch we estimate a standardized error coefficient from:

\[
P_{band} \sim error + speed + \sin(phase)+\cos(phase)+within\text{-}epoch\ time.
\]

This is a descriptive partial association. One coefficient per epoch makes the replication unit visible and separates repeated task epochs from a single early/late cut.
"""),
code(r"""
def window_rows(d,width=10,trim_s=1):
    rows=[]
    for b,ix in enumerate(d['blocks']):
        for start in range(ix[0]+trim_s*FS_BEHAVIOR,ix[-1]-trim_s*FS_BEHAVIOR-width+2,width):
            q=np.arange(start,start+width)
            if d['edge'][q].any(): continue
            rows.append(dict(block=b,index=int(q[len(q)//2]),
                error=np.mean(d['error_smooth'][q]),lag_error=np.nanmean(d['lag_error'][q]),
                derror=np.mean(d['derror'][q]),speed=np.mean(d['speed'][q]),
                phase=np.angle(np.mean(np.exp(1j*d['phase'][q]))),
                progress=(q.mean()-ix[0])/(ix[-1]-ix[0]),
                theta=np.mean(d['theta'][q]),beta=np.mean(d['beta'][q])))
    return rows

windows={sid:window_rows(d) for sid,d in recordings.items()}

def epoch_error_slopes(rows,band):
    result=[]
    for b in sorted(set(r['block'] for r in rows)):
        z=[r for r in rows if r['block']==b]
        y=robust_z(np.array([r[band] for r in z]),axis=0)
        X=np.c_[[r['error'] for r in z],[r['speed'] for r in z],
                np.sin([r['phase'] for r in z]),np.cos([r['phase'] for r in z]),
                [r['progress'] for r in z]]
        X=robust_z(X,axis=0); X=np.c_[np.ones(len(X)),X]
        result.append(np.linalg.lstsq(X,y,rcond=None)[0][1])
    return np.asarray(result)

fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
all_slopes={}
for ax,band in zip(axes,('theta','beta')):
    for sid,rows in windows.items():
        slopes=epoch_error_slopes(rows,band); all_slopes[(sid,band)]=slopes
        ax.plot(np.arange(1,len(slopes)+1),slopes,marker='o',label=sid)
    ax.axhline(0,color='.5',lw=.7); ax.set(title=band,xlabel='complete tracking epoch',ylabel='partial standardized error coefficient')
axes[0].legend(frameon=False); plt.suptitle('Does the error–power relationship change across task epochs?',y=1.02)
plt.tight_layout()

for sid in recordings:
    print(f"{sid}: theta first→last {all_slopes[(sid,'theta')][0]:+.2f}→{all_slopes[(sid,'theta')][-1]:+.2f}; "
          f"beta {all_slopes[(sid,'beta')][0]:+.2f}→{all_slopes[(sid,'beta')][-1]:+.2f}")
"""),
code(r"""
# Shape check: a threshold can be missed by a single linear coefficient.
fig,axes=plt.subplots(2,len(recordings),figsize=(4*len(recordings),7),sharey='row')
for col,(sid,rows) in enumerate(windows.items()):
    e=np.array([r['error'] for r in rows]); edges=np.quantile(e,np.linspace(0,1,9))
    bins=np.clip(np.digitize(e,edges[1:-1]),0,7)
    for row,band in enumerate(('theta','beta')):
        y=np.array([r[band] for r in rows])
        axes[row,col].plot([np.mean(e[bins==k]) for k in range(8)],
                           [np.mean(y[bins==k]) for k in range(8)],marker='o')
        axes[row,col].set(title=f'{sid}: {band}',xlabel='error / radius',ylabel='global robust-z log power')
plt.suptitle('Is the band-power relationship linear, thresholded, or non-monotonic?',y=1.01)
plt.tight_layout()
"""),
md(r"""
# 4. High-error transitions into successful correction

A neural “correction onset” cannot be observed directly. We therefore define a reproducible behavioral landmark:

1. error is above the subject's 60th percentile;
2. a local error peak has prominence ≥0.10 target radii;
3. error was growing before the peak and shrinks afterward;
4. events are ≥1 s apart, ≥1 s inside a complete epoch, and edge-free for ±1 s.

Time zero is an **error peak / transition into successful correction**, not necessarily the time of the motor command. Neural activity before zero is particularly interesting.
"""),
code(r"""
events={sid:correction_events(d,.10) for sid,d in recordings.items()}
sensitivity={sid:correction_events(d,.05) for sid,d in recordings.items()}
print(f"{'ID':<3} {'primary n':>10} {'per epoch':>24} {'n at .05R':>12}")
for sid,d in recordings.items():
    counts=[int(np.sum(d['block_id'][events[sid]]==b)) for b in range(len(d['blocks']))]
    print(f'{sid:<3} {len(events[sid]):10d} {str(counts):>24} {len(sensitivity[sid]):12d}')
"""),
code(r"""
# One transparent example: the first 20 usable seconds of FP epoch 1.
d=recordings['FP']; ix=d['blocks'][0]; show=ix[(ix>=ix[0]+FS_BEHAVIOR)&(ix<ix[0]+21*FS_BEHAVIOR)]
ev=events['FP'][np.isin(events['FP'],show)]
t=(show-show[0])/FS_BEHAVIOR
fig,axes=plt.subplots(2,1,figsize=(12,5),sharex=True)
axes[0].plot(t,d['error_smooth'][show]); axes[0].scatter((ev-show[0])/FS_BEHAVIOR,d['error_smooth'][ev],c='tab:red',zorder=3,label='selected transition')
axes[0].set(ylabel='error / radius',title='How correction landmarks are selected'); axes[0].legend(frameon=False)
axes[1].plot(t,d['derror'][show]); axes[1].axhline(0,color='.5',lw=.7)
axes[1].set(xlabel='seconds in excerpt',ylabel='error slope\n(radius/s)')
plt.tight_layout()
"""),
code(r"""
epoch_t=np.arange(-FS_BEHAVIOR,FS_BEHAVIOR+1)/FS_BEHAVIOR
fig,axes=plt.subplots(3,len(recordings),figsize=(4*len(recordings),9),sharex=True,sharey='row')
event_stats={}
for col,(sid,d) in enumerate(recordings.items()):
    ev=events[sid]; by_block=[]
    for b in range(len(d['blocks'])):
        eb=ev[d['block_id'][ev]==b]
        if len(eb):
            by_block.append({k:np.mean(np.stack([d[k][p-FS_BEHAVIOR:p+FS_BEHAVIOR+1] for p in eb]),axis=0)
                             for k in ('error_smooth','theta','beta')})
    for row,key in enumerate(('error_smooth','theta','beta')):
        curves=np.stack([x[key] for x in by_block])
        if key!='error_smooth':
            base=(epoch_t>=-1)&(epoch_t<-.6); curves=curves-curves[:,base].mean(1,keepdims=True)
        mean=curves.mean(0); axes[row,col].plot(epoch_t,mean)
        if len(curves)>1:
            sem=curves.std(0,ddof=1)/np.sqrt(len(curves)); axes[row,col].fill_between(epoch_t,mean-sem,mean+sem,alpha=.2)
        axes[row,col].axvline(0,color='tab:red',ls='--',lw=.8); axes[row,col].set_title(f'{sid}: {key}')
        if col==0: axes[row,col].set_ylabel('error / R' if row==0 else 'change from pre-event baseline')
    base=(epoch_t>=-1)&(epoch_t<-.6); pre=(epoch_t>=-.4)&(epoch_t<0)
    during=(epoch_t>=-.2)&(epoch_t<.2); after=(epoch_t>=.4)&(epoch_t<.8)
    th=np.stack([x['theta'] for x in by_block]); be=np.stack([x['beta'] for x in by_block])
    event_stats[sid]=dict(theta_pre=np.mean(th[:,pre],1)-np.mean(th[:,base],1),
        beta_during=np.mean(be[:,during],1)-np.mean(be[:,base],1),
        beta_rebound=np.mean(be[:,after],1)-np.mean(be[:,during],1))
for ax in axes[-1]: ax.set_xlabel('seconds from error peak / correction transition')
plt.suptitle('Event-locked behavior and global band power (uncertainty is across tracking epochs)',y=1.01)
plt.tight_layout()

print(f"{'ID':<3} {'theta pre':>11} {'beta during':>13} {'beta after−during':>19}")
for sid,s in event_stats.items():
    print(f"{sid:<3} {np.mean(s['theta_pre']):11.3f} {np.mean(s['beta_during']):13.3f} {np.mean(s['beta_rebound']):19.3f}")
"""),
md(r"""
The shaded uncertainty is computed across tracking-epoch averages, not thousands of milliseconds or individual events. It describes repeatability within a patient; it is not population uncertainty.
"""),
md(r"""
# 5. Same error, different direction through state space

Error magnitude is a strong confound: activity at a high peak may differ simply because the error is high. For each prominent correction episode, choose two local crossings at `peak − 0.10 radius`:

```text
same error level       rising side → PEAK → falling side
behavioral meaning       worsening          recovering
```

The pair belongs to the same local episode and epoch and has nearly identical error magnitude. Target phase and cursor speed can still change during the roughly one-second interval, so we display those imbalances rather than claiming a causal contrast.
"""),
code(r"""
def same_error_pairs(d,ev,drop=.10):
    pairs=[]
    for p in ev:
        level=d['error_smooth'][p]-drop; ix=d['blocks'][d['block_id'][p]]
        lo=max(ix[0],p-2*FS_BEHAVIOR); hi=min(ix[-1],p+2*FS_BEHAVIOR)
        before=np.flatnonzero(d['error_smooth'][lo:p]<=level)
        after=np.flatnonzero(d['error_smooth'][p:hi+1]<=level)
        if len(before) and len(after):
            a=lo+before[-1]; b=p+after[0]
            if not d['edge'][a:b+1].any(): pairs.append((a,b))
    return np.asarray(pairs,int)

pairs={sid:same_error_pairs(d,events[sid]) for sid,d in recordings.items()}
print(f"{'ID':<3} {'pairs':>7} {'|Δerror|':>11} {'separation s':>14} {'Δspeed':>10} {'phase shift°':>13}")
for sid,d in recordings.items():
    a,b=pairs[sid].T
    phase_shift=np.angle(np.exp(1j*(d['phase'][b]-d['phase'][a])))
    print(f"{sid:<3} {len(a):7d} {np.median(abs(d['error_smooth'][b]-d['error_smooth'][a])):11.3f} "
          f"{np.median((b-a)/FS_BEHAVIOR):14.2f} {np.median(d['speed'][b]-d['speed'][a]):10.3f} "
          f"{np.rad2deg(np.median(phase_shift)):13.1f}")
"""),
code(r"""
fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=False)
same_error_effects={}
halfwin=5  # ±0.2 s
for ax,band in zip(axes,('theta','beta')):
    for x,(sid,d) in enumerate(recordings.items()):
        pp=pairs[sid]; rise=np.array([np.mean(d[band][a-halfwin:a+halfwin+1]) for a,b in pp])
        fall=np.array([np.mean(d[band][b-halfwin:b+halfwin+1]) for a,b in pp])
        diff=fall-rise; same_error_effects[(sid,band)]=diff
        jitter=RNG.normal(0,.035,len(diff)); ax.scatter(np.full(len(diff),x)+jitter,diff,s=22,alpha=.55)
        ax.plot([x-.18,x+.18],[np.mean(diff)]*2,color='k',lw=3)
    ax.axhline(0,color='.5',lw=.7); ax.set(xticks=range(len(recordings)),xticklabels=recordings.keys(),
        ylabel='recovering − worsening log power (robust z)',title=band)
plt.suptitle('Within-episode contrast at approximately the same error magnitude',y=1.02)
plt.tight_layout()

for sid in recordings:
    print(f"{sid}: theta {np.mean(same_error_effects[(sid,'theta')]):+.3f}; "
          f"beta {np.mean(same_error_effects[(sid,'beta')]):+.3f}")
"""),
md(r"""
# 6. ML bridge: can past neural activity predict an upcoming correction?

This analysis uses only 1-second spectral windows ending at the prediction time. It avoids the zero-phase Hilbert envelope used for descriptive event plots.

Candidate states are sampled every 0.2 s and must be:

- above the subject's median error;
- currently worsening (`d(error)/dt > 0`);
- edge-free from the start of the 1-s neural window through the next 0.52 s;
- fully inside one complete tracking epoch.

The label is whether mean future error slope becomes negative over the next 0.08–0.52 s. We compare a ridge classifier using behavior alone with behavior plus past global theta/beta. Testing leaves one entire tracking epoch out at a time; normalization occurs inside the training fold.
"""),
code(r"""
def auc_rank(y,score):
    y=np.asarray(y,bool); n1=y.sum(); n0=len(y)-n1
    if n1==0 or n0==0:return np.nan
    return (stats.rankdata(score)[y].sum()-n1*(n1+1)/2)/(n1*n0)

def ridge_scores(X,y,groups,alpha=1):
    pred=np.full(len(y),np.nan)
    for g in np.unique(groups):
        train=groups!=g; test=groups==g
        if len(np.unique(y[train]))<2:continue
        mu=X[train].mean(0); sd=np.maximum(X[train].std(0),1e-8)
        A=(X[train]-mu)/sd; B=(X[test]-mu)/sd
        A=np.c_[np.ones(len(A)),A]; B=np.c_[np.ones(len(B)),B]
        penalty=np.eye(A.shape[1])*alpha; penalty[0,0]=0
        pred[test]=B@np.linalg.solve(A.T@A+penalty,A.T@y[train])
    return pred

def prediction_table(d):
    rows=[]; future=int(.52*FS_BEHAVIOR)
    threshold=np.nanmedian(d['error_smooth'][(d['block_id']>=0)&(~d['edge'])])
    for j,k in enumerate(d['spec_index']):
        if k<FS_BEHAVIOR or k+future>=len(d['error']):continue
        b=d['block_id'][k]
        if b<0 or d['block_id'][k-FS_BEHAVIOR]!=b or d['block_id'][k+future]!=b:continue
        if d['edge'][k-FS_BEHAVIOR:k+future+1].any():continue
        if d['error_smooth'][k]<threshold or d['derror'][k]<=0:continue
        future_slope=np.mean(d['derror'][k+2:k+future+1])
        beh=[d['error_smooth'][k],d['derror'][k],d['speed'][k],
             np.sin(d['phase'][k]),np.cos(d['phase'][k]),
             (k-d['blocks'][b][0])/(d['blocks'][b][-1]-d['blocks'][b][0])]
        rows.append((beh+[d['past_theta'][j],d['past_beta'][j]],future_slope<0,b))
    X=np.array([r[0] for r in rows]); y=np.array([r[1] for r in rows],int); g=np.array([r[2] for r in rows])
    return X,y,g

prediction={}
print(f"{'ID':<3} {'states':>7} {'correct %':>10} {'behavior AUC':>14} {'+ neural AUC':>13} {'ΔAUC':>8}")
for sid,d in recordings.items():
    X,y,g=prediction_table(d)
    pb=ridge_scores(X[:,:6],y,g); pn=ridge_scores(X,y,g)
    ab=auc_rank(y,pb); an=auc_rank(y,pn); prediction[sid]=(ab,an,len(y),y.mean())
    print(f'{sid:<3} {len(y):7d} {100*y.mean():10.1f} {ab:14.3f} {an:13.3f} {an-ab:8.3f}')
"""),
md(r"""
Prediction is deliberately modest: global theta/beta may add nothing even if a focal channel is informative, and AUC from only 2–6 held-out epochs per patient is noisy. A positive ΔAUC is a lead for nested, channel-resolved modeling—not proof of a biomarker.
"""),
md(r"""
# 7. Are channel effects spatially repeatable?

Picking the largest of 64 correlations and then interpreting it is circular. A basic safeguard is split-half reliability: compute the same-error recovering-minus-worsening effect independently in odd and even tracking epochs, then ask whether channel effects agree.

RH has lateral right-hemisphere coordinates (`x > 0`); it is not medial frontal/ACC coverage, and clinical pathology prevents treating it as a healthy localization case.
"""),
code(r"""
fig,axes=plt.subplots(2,len(recordings),figsize=(4*len(recordings),7),sharex='col',sharey='row')
split_reliability={}
for col,(sid,d) in enumerate(recordings.items()):
    pp=pairs[sid]
    for row,band in enumerate(('theta','beta')):
        effects=[]
        for parity in (0,1):
            take=pp[(d['block_id'][pp[:,0]]%2)==parity]
            rise=np.stack([d[band+'_ch'][a-5:a+6].mean(0) for a,b in take])
            fall=np.stack([d[band+'_ch'][b-5:b+6].mean(0) for a,b in take])
            effects.append(np.mean(fall-rise,axis=0))
        r=stats.spearmanr(effects[0],effects[1]).statistic; split_reliability[(sid,band)]=r
        ax=axes[row,col]; ax.scatter(effects[0],effects[1],s=20)
        lim=max(np.max(np.abs(effects)),.1); ax.plot([-lim,lim],[-lim,lim],color='.5',lw=.7)
        ax.set(title=f'{sid} {band}: rho={r:+.2f}',xlabel='odd epochs',ylabel='even epochs')
plt.suptitle('Split-half channel effect reliability',y=1.01); plt.tight_layout()
"""),
code(r"""
# RH spatial case study: effects averaged across all same-error pairs.
d=recordings['RH']; pp=pairs['RH']
fig=plt.figure(figsize=(11,4))
for i,band in enumerate(('theta','beta'),1):
    rise=np.stack([d[band+'_ch'][a-5:a+6].mean(0) for a,b in pp])
    fall=np.stack([d[band+'_ch'][b-5:b+6].mean(0) for a,b in pp])
    effect=np.mean(fall-rise,axis=0); lim=max(np.max(np.abs(effect)),.1)
    ax=fig.add_subplot(1,2,i,projection='3d'); loc=d['locs']
    sc=ax.scatter(loc[:,0],loc[:,1],loc[:,2],c=effect,cmap='coolwarm',vmin=-lim,vmax=lim,s=42)
    ax.set(title=f'RH lateral right-frontal: {band}',xlabel='Talairach x',ylabel='y',zlabel='z')
    fig.colorbar(sc,ax=ax,shrink=.65,label='recovering − worsening')
plt.tight_layout()
"""),
md(r"""
## What this pass says

The simple global-band hypotheses are **not consistently supported**.

- Performance is heterogeneous: FP and RR improve from first to last complete epoch, whereas GF and RH worsen.
- The adjusted error–theta coefficient changes sign across epochs for several patients. There is no common early-positive, late-attenuated pattern.
- Before correction transitions, global theta is lower than the chosen pre-event baseline for FP, GF, and RH, but higher for RR. This is not a replicated theta increase.
- Global beta is close to baseline around the transition for FP, GF, and RR; RH shows higher beta. A consistent correction-related beta suppression or post-correction rebound is absent.
- At matched error crossings, recovering-minus-worsening theta is positive on average in FP and RH, near zero in RR, and negative in GF. These crossings occur ~0.8–1.2 s apart with substantial phase and speed change, so the contrast remains associational.
- Adding strictly past global theta/beta decreases held-out AUC in FP, GF, and RR and adds only +0.018 in RH. There is no evidence here that these two global features improve prediction over behavior.
- Channel-level recovering-versus-worsening effects have near-zero odd/even-epoch reliability. The strongest-looking channels should not be localized or interpreted yet.

The strongest positive discovery is behavioral: raw distance combines predictable pursuit lag, inward shortcuts, target phase, and edge saturation. A better neural target is likely **unexpected residual error or correction state after modeling that structure**, not raw Euclidean distance alone.
"""),
md(r"""
# Conclusions and next decisions

Use the executed outputs above to distinguish three levels of claim:

1. **Behavioral fact:** tracking errors are predominantly behind and inside the target path; phase, block, lag, and edge saturation are major structure.
2. **Within-patient neural association:** event-baselined or same-error theta/beta changes may repeat across epochs for an individual.
3. **General neural mechanism:** not established with four patients, heterogeneous coverage, and observational data.

### Most valuable next analyses

- Fit expected error as a function of target phase and block on training revolutions, then ask whether neural power tracks held-out **unexpected residual error**.
- Separate beta suppression near correction from beta rebound after recovery using phase-specific baselines.
- Repeat channel results with local/bipolar referencing and an explicit broadband-artifact screen.
- For predictive modeling, add channel features through PCA fitted inside each training fold and compare against within-epoch circular-shift nulls.
- Test whether tangential catch-up and radial correction have different neural signatures; most selected events are behind/inside, so these components are not equally sampled.

### Interpretation guardrails

- Time-on-task is not automatically learning.
- A behavioral error peak is not the neural motor-command onset.
- Lower continuous beta power is not automatically “ERD”; ERD needs an event baseline.
- Channel ranking without held-out validation is discovery, not localization.
- The subject—not windows, events, samples, or electrodes—is the unit for claims about people.
"""),
]

for i,c in enumerate(cells):
    c['id']=f'cell-{i:03d}'

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
    "language_info":{"name":"python","version":"3"}},"nbformat":4,"nbformat_minor":5}
output = ROOT / 'notebooks' / '02_online_correction_research.ipynb'
output.write_text(json.dumps(nb,indent=1), encoding='utf-8')
print('Wrote', output.relative_to(ROOT), 'with', len(cells), 'cells')
