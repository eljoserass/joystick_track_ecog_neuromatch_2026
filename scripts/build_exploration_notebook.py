"""Build the self-contained joystick ECoG exploration notebook."""
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": dedent(text).strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": dedent(text).strip().splitlines(True)}


cells = [
md(r"""
# Following a moving target: behavior, theta, and beta in joystick ECoG

This notebook turns the joystick-tracking dataset into a reproducible exploratory analysis. It asks:

> **How does online tracking error across early and late task timepoints relate to theta and beta activity?**

The central predictions are that larger cursor–target deviations accompany higher theta activity and stronger beta desynchronization, and that both relationships attenuate later in the task.

This is an **exploratory observational analysis**, not yet a causal or confirmatory test. In particular, cursor error, target phase, movement speed, elapsed time, and neural activity are autocorrelated. The plots below are best used to generate precise follow-up hypotheses.

### Dataset

- Four patients (`FP`, `GF`, `RH`, `RR`), 48–64 electrodes each
- ECoG and cursor/target position sampled at 1,000 Hz
- The target moved counter-clockwise in a circle; the patient used the hand contralateral to the implant
- Raw amplifier passband: approximately 0.15–200 Hz
- `GF` has known cursor clipping at the display edge
- The files contain continuous recordings, but no explicit trial/block labels

The supplied README reports FP as left frontotemporal and RH as right frontal. Metadata for GF and RR is incomplete in the local document, so avoid assigning anatomical labels to them without checking the original source.
"""),
code(r"""
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat
from scipy import signal, stats
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

warnings.filterwarnings('ignore', category=RuntimeWarning)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'figure.figsize': (11, 4), 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

FS_RAW = 1000
FS = 250                 # analysis sampling rate after anti-alias filtering
PROJECT_ROOT = next(
    (candidate for candidate in (Path.cwd(), *Path.cwd().parents)
     if (candidate / 'pyproject.toml').is_file()),
    Path.cwd(),
)
DATA_DIR = PROJECT_ROOT / 'data' / 'raw' / 'joystick_track'
FILES = sorted(DATA_DIR.glob('*_joystick.mat'))
assert FILES, f'No .mat files found under {DATA_DIR.resolve()}'
print('Files:', [p.name for p in FILES])
"""),
md(r"""
## 1. Load and audit behavior

Start with coordinates only. This establishes recording duration, coordinate scale, missing values, clipping, and whether a subject's error distribution is unusual before touching the neural signal.
"""),
code(r"""
def load_subject(path, neural=False):
    names = ['subject', 'TargetPosX', 'TargetPosY', 'CursorPosX', 'CursorPosY', 'electrodes']
    if neural:
        names.append('data')
    m = loadmat(path, variable_names=names, squeeze_me=True)
    out = {
        'subject': str(m['subject']).upper(),
        'target_x': np.asarray(m['TargetPosX'], float).ravel(),
        'target_y': np.asarray(m['TargetPosY'], float).ravel(),
        'cursor_x': np.asarray(m['CursorPosX'], float).ravel(),
        'cursor_y': np.asarray(m['CursorPosY'], float).ravel(),
        'locs': np.asarray(m['electrodes'], float),
    }
    if neural:
        out['V'] = np.asarray(m['data'], dtype=np.float32)
    return out

behavior = {load_subject(p)['subject']: load_subject(p) for p in FILES}

print(f"{'ID':<4} {'minutes':>8} {'channels':>9} {'median err':>12} {'p90 err':>10} {'nonfinite':>10}")
for sid, d in behavior.items():
    err = np.hypot(d['cursor_x'] - d['target_x'], d['cursor_y'] - d['target_y'])
    nf = sum(np.count_nonzero(~np.isfinite(d[k])) for k in ('target_x','target_y','cursor_x','cursor_y'))
    print(f"{sid:<4} {len(err)/FS_RAW/60:8.2f} {len(d['locs']):9d} "
          f"{np.nanmedian(err):12.3f} {np.nanpercentile(err,90):10.3f} {nf:10d}")
"""),
code(r"""
fig, axes = plt.subplots(len(behavior), 3, figsize=(14, 3.2*len(behavior)))
for row, (sid, d) in enumerate(behavior.items()):
    e = np.hypot(d['cursor_x']-d['target_x'], d['cursor_y']-d['target_y'])
    t = np.arange(len(e))/FS_RAW
    step = max(1, len(e)//5000)

    ax = axes[row, 0]
    ax.plot(d['target_x'][::step], d['target_y'][::step], lw=1, color='tab:green', label='target')
    ax.plot(d['cursor_x'][::step], d['cursor_y'][::step], lw=.7, alpha=.7, label='cursor')
    ax.set_aspect('equal', adjustable='box'); ax.set_title(f'{sid}: trajectories')
    if row == 0: ax.legend(frameon=False)

    ax = axes[row, 1]
    ax.plot(t[::step], e[::step], lw=.6)
    ax.axhline(np.nanpercentile(e, 75), color='tab:red', ls='--', lw=1, label='75th percentile')
    ax.set(title='Error through time', xlabel='seconds', ylabel='distance')

    ax = axes[row, 2]
    ax.hist(e[np.isfinite(e)], bins=80, density=True, color='0.35')
    ax.axvline(np.nanmedian(e), color='tab:orange', label='median')
    ax.set(title='Error distribution', xlabel='cursor–target distance', ylabel='density')
plt.tight_layout()
"""),
md(r"""
### What counts as “error”?

The primary measure is Euclidean deviation:

\[e(t)=\sqrt{(x_c(t)-x_t(t))^2 + (y_c(t)-y_t(t))^2}.\]

This loses direction. We therefore retain signed x/y error and decompose error relative to the circular target path:

- **Radial error:** inside versus outside the target circle
- **Tangential error:** ahead versus behind the moving target

Those can reveal whether “large error” means overshooting, lagging, or cutting across the circle.
"""),
code(r"""
fig, axes = plt.subplots(1, len(behavior), figsize=(4*len(behavior), 3.8), sharex=False, sharey=False)
direction_summary = {}
for ax, (sid, d) in zip(axes, behavior.items()):
    tx, ty = d['target_x'], d['target_y']
    cx, cy = d['cursor_x'], d['cursor_y']
    center = np.array([np.nanmedian(tx), np.nanmedian(ty)])
    radial = np.column_stack((tx-center[0], ty-center[1]))
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    tangent = np.column_stack((-radial[:,1], radial[:,0]))
    delta = np.column_stack((cx-tx, cy-ty))
    er = np.sum(delta*radial, axis=1)
    et = np.sum(delta*tangent, axis=1)
    direction_summary[sid] = (er, et)
    take = slice(None, None, max(1, len(er)//12000))
    ax.hexbin(er[take], et[take], gridsize=45, bins='log', mincnt=1, cmap='viridis')
    ax.axhline(0,color='w',lw=.6); ax.axvline(0,color='w',lw=.6)
    ax.set(title=sid, xlabel='radial error\n(+ outward)', ylabel='tangential error\n(+ ahead)')
plt.suptitle('What kind of tracking error does each subject make?', y=1.03)
plt.tight_layout()
"""),
md(r"""
## 2. Timing, lag, and adaptation

If the target follows a predictable circle, a cursor–target gap can partly reflect visuomotor delay. Cross-correlation estimates the lag that best aligns the two 2-D trajectories. This is descriptive: periodic motion creates repeated correlation peaks, so we restrict the search to ±1 second.

The rolling plots ask whether median error, high-error frequency, or estimated lag changes over the recording. Because no block labels exist, “early” and “late” below mean the first and last quartiles of usable recording time—not experimental blocks.
"""),
code(r"""
def best_trajectory_lag(d, max_lag_s=1.0, fs=FS_RAW, decim=10):
    tx = signal.detrend(d['target_x'][::decim]); ty = signal.detrend(d['target_y'][::decim])
    cx = signal.detrend(d['cursor_x'][::decim]); cy = signal.detrend(d['cursor_y'][::decim])
    fs2 = fs/decim; maxlag = int(max_lag_s*fs2)
    # correlate cursor with target; positive lag means cursor follows target
    corr = signal.correlate(cx, tx, mode='full', method='fft') + signal.correlate(cy, ty, mode='full', method='fft')
    lags = signal.correlation_lags(len(cx), len(tx), mode='full')
    keep = np.abs(lags) <= maxlag
    lag = lags[keep][np.argmax(corr[keep])] / fs2
    return lag

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
for sid, d in behavior.items():
    e = np.hypot(d['cursor_x']-d['target_x'], d['cursor_y']-d['target_y'])
    win = 10*FS_RAW
    n = len(e)//win
    med = np.array([np.nanmedian(e[i*win:(i+1)*win]) for i in range(n)])
    p90 = np.array([np.nanpercentile(e[i*win:(i+1)*win],90) for i in range(n)])
    axes[0].plot((np.arange(n)+.5)*10, med, marker='.', label=sid)
    axes[1].plot((np.arange(n)+.5)*10, p90, marker='.', label=sid)
axes[0].set(ylabel='median error', title='Behavior in 10-second windows'); axes[0].legend(ncol=4)
axes[1].set(xlabel='seconds', ylabel='90th-percentile error')
plt.tight_layout()

print('Best cursor-following-target lag (restricted to ±1 s):')
for sid, d in behavior.items():
    print(f'  {sid}: {best_trajectory_lag(d)*1000:+.0f} ms')
"""),
code(r"""
# Direct early/late behavioral comparison using quartiles of recording time
fig, ax = plt.subplots(figsize=(8,4))
x = np.arange(len(behavior)); width=.34
early_vals=[]; late_vals=[]
for sid, d in behavior.items():
    e=np.hypot(d['cursor_x']-d['target_x'], d['cursor_y']-d['target_y'])
    q=len(e)//4
    early_vals.append(np.nanmedian(e[:q])); late_vals.append(np.nanmedian(e[-q:]))
ax.bar(x-width/2, early_vals, width, label='early quartile')
ax.bar(x+width/2, late_vals, width, label='late quartile')
ax.set(xticks=x, xticklabels=list(behavior), ylabel='median error', title='Does tracking improve over time?')
ax.legend(frameon=False)
plt.show()

for sid, a, b in zip(behavior, early_vals, late_vals):
    print(f'{sid}: late vs early median error = {(b/a-1)*100:+.1f}%')
"""),
md(r"""
## 3. Neural preprocessing and band envelopes

For each subject independently:

1. Load float32 ECoG and replace non-finite samples channelwise.
2. Common-average reference (CAR) at every sample. This suppresses widespread reference noise but can also spread focal activity; bipolar/local referencing is a useful robustness analysis.
3. Downsample from 1,000 to 250 Hz with polyphase anti-alias filtering.
4. Apply zero-phase Butterworth filters: theta 4–8 Hz and beta 13–30 Hz.
5. Hilbert-transform each band and log-transform its power envelope.
6. Average log power across channels for a first-pass global summary; channel-resolved analyses follow.

Why log power? Band power is positive and strongly right-skewed. Log power is typically more stable and interpretable as relative change. We z-score within subject/channel, so values represent deviations from that recording's typical activity—not comparable physical voltage across subjects.

**Important:** a 4–8 Hz filtered envelope is not automatically “error processing.” Movement, attention, target phase, ocular/muscle artifact, and non-sinusoidal transients can all contribute. The later controls and lag analysis help separate some possibilities.
"""),
code(r"""
def fill_nonfinite(x):
    x = np.asarray(x, np.float32)
    for ch in range(x.shape[1]):
        bad = ~np.isfinite(x[:,ch])
        if bad.any():
            good = ~bad
            x[bad,ch] = np.interp(np.flatnonzero(bad), np.flatnonzero(good), x[good,ch])
    return x

def robust_z(x, axis=0):
    med = np.nanmedian(x, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(x-med), axis=axis, keepdims=True)*1.4826
    return (x-med)/np.maximum(mad, 1e-8)

def band_logpower(V, fs, band):
    sos = signal.butter(4, band, btype='bandpass', fs=fs, output='sos')
    filtered = signal.sosfiltfilt(sos, V, axis=0)
    power = np.abs(signal.hilbert(filtered, axis=0))**2
    return np.log(power + np.finfo(np.float32).tiny).astype(np.float32)

def preprocess_subject(path):
    d = load_subject(path, neural=True)
    V = fill_nonfinite(d.pop('V'))
    V -= V.mean(axis=1, keepdims=True)             # common-average reference
    V = signal.resample_poly(V, FS, FS_RAW, axis=0).astype(np.float32)
    theta = robust_z(band_logpower(V, FS, (4,8)), axis=0).astype(np.float32)
    beta  = robust_z(band_logpower(V, FS, (13,30)), axis=0).astype(np.float32)
    del V
    # resample coordinates to exactly the same time base
    for key in ('target_x','target_y','cursor_x','cursor_y'):
        d[key] = signal.resample_poly(d[key], FS, FS_RAW).astype(np.float32)
    n = min(len(d['target_x']), len(theta))
    for key in ('target_x','target_y','cursor_x','cursor_y'):
        d[key] = d[key][:n]
    d['theta_ch'], d['beta_ch'] = theta[:n], beta[:n]
    d['theta'] = np.nanmedian(theta[:n], axis=1)
    d['beta'] = np.nanmedian(beta[:n], axis=1)
    d['error_x'] = d['cursor_x']-d['target_x']
    d['error_y'] = d['cursor_y']-d['target_y']
    d['error'] = np.hypot(d['error_x'], d['error_y'])
    d['speed'] = np.hypot(np.gradient(d['cursor_x'])*FS, np.gradient(d['cursor_y'])*FS)
    d['time'] = np.arange(n)/FS
    return d

processed = {}
for p in FILES:
    print('Processing', p.name, '...')
    d = preprocess_subject(p)
    processed[d['subject']] = d
print('Done.')
"""),
md(r"""
## 4. Small versus large errors, early versus late

To avoid imposing a shared coordinate scale, “small” and “large” are defined **within each subject**:

- small: bottom 25% of error windows **within that time period**
- large: top 25% **within that time period**
- middle 50% omitted from this contrast

Early and late are the first and last recording quartiles. The separation makes an interpretable 2×2 plot, but discards continuous information. The next section uses continuous error.

Each point below is a 2-second window mean, not a millisecond sample. Windowing reduces visual overplotting and some pseudoreplication, though adjacent windows can remain dependent.
"""),
code(r"""
def window_table(d, win_s=2):
    win=int(win_s*FS); n=len(d['error'])//win
    out={k:np.array([np.nanmean(d[k][i*win:(i+1)*win]) for i in range(n)])
         for k in ('error','theta','beta','speed')}
    out['time']=(np.arange(n)+.5)*win_s
    out['time_frac']=out['time']/d['time'][-1]
    return out

windows={sid:window_table(d) for sid,d in processed.items()}

fig, axes=plt.subplots(2, len(processed), figsize=(4*len(processed),7), sharey='row')
for col,(sid,w) in enumerate(windows.items()):
    early=w['time_frac']<=.25; late=w['time_frac']>=.75
    for row,band in enumerate(('theta','beta')):
        vals=[]
        for period in (early,late):
            lo,hi=np.quantile(w['error'][period],[.25,.75])
            vals.extend([w[band][period&(w['error']<=lo)], w[band][period&(w['error']>=hi)]])
        means=[np.mean(v) for v in vals]
        sems=[stats.sem(v) if len(v)>1 else np.nan for v in vals]
        ax=axes[row,col]
        ax.errorbar([0,1],means[:2],yerr=sems[:2],marker='o',capsize=3,label='early')
        ax.errorbar([0,1],means[2:],yerr=sems[2:],marker='o',capsize=3,label='late')
        ax.axhline(0,color='.5',lw=.7)
        ax.set(xticks=[0,1],xticklabels=['small','large'],title=f'{sid}: {band}')
        if col==0: ax.set_ylabel('median channel log-power (robust z)')
        if row==0 and col==0: ax.legend(frameon=False)
plt.suptitle('Primary 2 × 2 descriptive contrast (2-s windows)',y=1.01)
plt.tight_layout()
"""),
code(r"""
# Numerical effect summary: large minus small error, separately for early and late
print(f"{'ID':<4} {'band':<7} {'early Δ':>10} {'late Δ':>10} {'attenuation*':>14}")
for sid,w in windows.items():
    early=w['time_frac']<=.25; late=w['time_frac']>=.75
    for band in ('theta','beta'):
        effects=[]
        for period in (early,late):
            lo,hi=np.quantile(w['error'][period],[.25,.75])
            effects.append(np.mean(w[band][period&(w['error']>=hi)])-np.mean(w[band][period&(w['error']<=lo)]))
        de,dl=effects
        print(f'{sid:<4} {band:<7} {de:10.3f} {dl:10.3f} {dl-de:14.3f}')
print('* attenuation column = late effect minus early effect; sign must be interpreted with the predicted band direction')
"""),
md(r"""
### Reading beta carefully

“More beta desynchronization” means **lower beta power** relative to baseline. Thus, if large errors cause stronger beta desynchronization, the large-minus-small beta effect should be negative. Literature predictions can differ depending on whether error is measured before, during, or after correction, and whether beta indexes movement vigor, confidence, or maintenance of the current motor state.
"""),
md(r"""
## 5. Keep error continuous

The next plots bin error only for visualization, then estimate subject-level Spearman relationships using 2-second windows. Curves are stratified by early/late quartile. A monotonic curve supports “scales with error”; a U-shape or threshold suggests that small/large contrasts are hiding structure.
"""),
code(r"""
fig, axes=plt.subplots(2,len(windows),figsize=(4*len(windows),7),sharey='row')
for col,(sid,w) in enumerate(windows.items()):
    early=w['time_frac']<=.25; late=w['time_frac']>=.75
    edges=np.quantile(w['error'],np.linspace(0,1,9)); edges=np.unique(edges)
    bins=np.clip(np.digitize(w['error'],edges[1:-1]),0,len(edges)-2)
    for row,band in enumerate(('theta','beta')):
        ax=axes[row,col]
        for mask,label in [(early,'early'),(late,'late')]:
            xs=[]; ys=[]
            for b in range(len(edges)-1):
                take=mask&(bins==b)
                if take.sum(): xs.append(np.mean(w['error'][take])); ys.append(np.mean(w[band][take]))
            ax.plot(xs,ys,marker='o',label=label)
        ax.axhline(0,color='.5',lw=.7); ax.set(title=f'{sid}: {band}',xlabel='mean error')
        if col==0: ax.set_ylabel('band log-power (robust z)')
        if row==0 and col==0: ax.legend(frameon=False)
plt.tight_layout()

print(f"{'ID':<4} {'band':<7} {'early rho':>10} {'late rho':>10}")
for sid,w in windows.items():
    early=w['time_frac']<=.25; late=w['time_frac']>=.75
    for band in ('theta','beta'):
        re=stats.spearmanr(w['error'][early],w[band][early]).statistic
        rl=stats.spearmanr(w['error'][late],w[band][late]).statistic
        print(f'{sid:<4} {band:<7} {re:10.3f} {rl:10.3f}')
"""),
md(r"""
## 6. Is it error, movement speed, or shared time trend?

Cursor speed is a major motor confound. The partial-correlation helper below residualizes both neural activity and error against speed and elapsed time using ordinary least squares, then correlates the residuals. This is a compact diagnostic, not a full time-series model.

For inference, use block/bootstrap resampling or a model with autocorrelated errors; ordinary p-values on all time samples would be severely anticonservative.
"""),
code(r"""
def residualize(y, X):
    X=np.column_stack([np.ones(len(y)),X])
    return y-X@np.linalg.lstsq(X,y,rcond=None)[0]

print(f"{'ID':<4} {'band':<7} {'raw rho':>10} {'partial r':>11}")
for sid,w in windows.items():
    X=np.column_stack([robust_z(w['speed'],axis=0), robust_z(w['time'],axis=0)])
    er=residualize(robust_z(w['error'],axis=0),X)
    for band in ('theta','beta'):
        raw=stats.spearmanr(w['error'],w[band]).statistic
        nr=residualize(w[band],X)
        partial=np.corrcoef(er,nr)[0,1]
        print(f'{sid:<4} {band:<7} {raw:10.3f} {partial:11.3f}')
"""),
md(r"""
## 7. When does neural activity lead or follow error?

Zero-lag association does not tell us whether activity predicts an upcoming deviation, accompanies it, or follows it during correction. We correlate windowed error with neural power at lags from −2 to +2 s.

Here, **positive neural lag means neural activity follows error**; negative lag means neural activity precedes error. Interpret broad peaks cautiously because filtering, Hilbert envelopes, and slow behavior all introduce temporal smoothing.
"""),
code(r"""
def lagcorr(x,y,maxlag=10):
    lags=np.arange(-maxlag,maxlag+1); rs=[]
    for lag in lags:
        if lag<0: a,b=x[-lag:],y[:lag]
        elif lag>0: a,b=x[:-lag],y[lag:]
        else: a,b=x,y
        rs.append(stats.spearmanr(a,b).statistic)
    return lags,np.array(rs)

fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
for sid,w in windows.items():
    for ax,band in zip(axes,('theta','beta')):
        lags,rs=lagcorr(w['error'],w[band],maxlag=5)
        ax.plot(lags*2,rs,marker='.',label=sid)
        ax.axvline(0,color='.5',lw=.7); ax.axhline(0,color='.5',lw=.7)
        ax.set(title=band,xlabel='neural lag relative to error (s)',ylabel='Spearman rho')
axes[0].legend(ncol=2,frameon=False); plt.tight_layout()
"""),
md(r"""
## 8. Which electrodes carry the relationship?

Global channel averages can erase opposing spatial patterns. Here each channel receives a Spearman correlation between 2-second error and band power, then is plotted at its supplied Talairach coordinate. These are localization hints, not anatomical proof; coordinates should be transformed/visualized on a brain surface for publication.
"""),
code(r"""
def channel_window_means(arr, win_s=2):
    win=int(win_s*FS); n=len(arr)//win
    return arr[:n*win].reshape(n,win,arr.shape[1]).mean(axis=1)

channel_effects={}
fig=plt.figure(figsize=(14,7))
plot_i=1
for sid,d in processed.items():
    w=windows[sid]
    for band in ('theta','beta'):
        bp=channel_window_means(d[band+'_ch'])
        n=min(len(w['error']),len(bp)); e=w['error'][:n]
        rho=np.array([stats.spearmanr(e,bp[:n,ch]).statistic for ch in range(bp.shape[1])])
        channel_effects[(sid,band)]=rho
        ax=fig.add_subplot(2,len(processed),plot_i,projection='3d'); plot_i+=1
        loc=d['locs']; lim=max(.15,np.nanmax(np.abs(rho)))
        sc=ax.scatter(loc[:,0],loc[:,1],loc[:,2],c=rho,cmap='coolwarm',norm=TwoSlopeNorm(0,-lim,lim),s=38)
        ax.set_title(f'{sid} {band}'); ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        fig.colorbar(sc,ax=ax,shrink=.55,pad=.08,label='error–power rho')
plt.suptitle('Channel-level error association at supplied electrode coordinates',y=.98)
plt.tight_layout()
"""),
code(r"""
# Rank channels worth inspecting, while remembering this is circular exploration.
for (sid,band),rho in channel_effects.items():
    idx=np.argsort(np.abs(rho))[::-1][:5]
    print(f'{sid} {band}:', ', '.join(f'ch {i} (rho={rho[i]:+.2f})' for i in idx))
"""),
md(r"""
## 9. Event-triggered view of unusually large deviations

Continuous tracking has no natural trial onset, but local peaks in error create candidate “correction events.” We select peaks above the subject's 90th percentile, at least 2 seconds apart, and align error/theta/beta around them.

This selection is based on the same signal being plotted, so the error trace must peak at time zero by construction. Neural changes around zero are descriptive. A stronger analysis would define correction onset from joystick acceleration or decreasing error velocity and compare against matched control times.
"""),
code(r"""
fig,axes=plt.subplots(len(processed),3,figsize=(14,3*len(processed)),sharex=True)
epoch_s=2; L=int(epoch_s*FS); tt=np.arange(-L,L+1)/FS
for row,(sid,d) in enumerate(processed.items()):
    peaks,_=signal.find_peaks(d['error'],height=np.quantile(d['error'],.90),distance=2*FS)
    peaks=peaks[(peaks>L)&(peaks<len(d['error'])-L)]
    for col,key in enumerate(('error','theta','beta')):
        ep=np.stack([d[key][p-L:p+L+1] for p in peaks])
        mean=ep.mean(0); sem=ep.std(0,ddof=1)/np.sqrt(len(ep))
        ax=axes[row,col]; ax.plot(tt,mean); ax.fill_between(tt,mean-sem,mean+sem,alpha=.25)
        ax.axvline(0,color='tab:red',ls='--',lw=.8); ax.set_title(f'{sid}: {key} (n={len(peaks)})')
        if row==len(processed)-1: ax.set_xlabel('seconds from error peak')
        if col>0: ax.set_ylabel('robust z log-power')
plt.tight_layout()
"""),
md(r"""
## 10. Spectral sanity check

Before interpreting band envelopes, inspect Welch power spectra. Look for:

- a plausible 1/f-like background;
- line-noise peaks near 60 Hz (and harmonics before downsampling);
- broad versus narrow theta/beta structure;
- subjects/channels with unusually flat or extreme spectra.

Band boundaries are hypotheses, not laws. If peaks sit on boundaries, repeat with nearby definitions (for example theta 3–7 or 4–7 Hz; beta 15–25 or 13–35 Hz).
"""),
code(r"""
fig,axes=plt.subplots(1,len(FILES),figsize=(4*len(FILES),3.5),sharey=True)
for ax,p in zip(axes,FILES):
    d=load_subject(p,neural=True); V=fill_nonfinite(d['V'])
    V-=V.mean(axis=1,keepdims=True)
    # Welch on a central 60-s segment; median across channels
    mid=len(V)//2; seg=V[max(0,mid-30000):min(len(V),mid+30000)]
    f,P=signal.welch(seg,fs=FS_RAW,nperseg=4096,axis=0)
    ax.semilogy(f,np.median(P,axis=1),color='k')
    ax.axvspan(4,8,alpha=.2,label='theta'); ax.axvspan(13,30,alpha=.2,color='tab:orange',label='beta')
    ax.set(xlim=(1,100),title=d['subject'],xlabel='Hz')
    if ax is axes[0]: ax.set_ylabel('median channel PSD'); ax.legend(frameon=False)
    del d,V,seg
plt.tight_layout()
"""),
md(r"""
## 11. Where to go next: curiosity menu

Choose one thread and sharpen it rather than adding every variable at once.

1. **Correction onset, not error magnitude.** Compute error velocity \(de/dt\). Align neural activity to moments where a growing error begins to shrink. Match control moments on error size and cursor speed.
2. **Directional errors.** Repeat theta/beta plots for radial and tangential signed error. Does the brain respond more to lagging behind than being spatially far away?
3. **Target predictability.** Estimate target phase and test whether neural/error relationships vary around the circle. Screen boundaries or joystick biomechanics may make some directions harder.
4. **Learning versus fatigue.** Plot error and speed in 10-second windows. A late reduction could be learning, but a late increase or slowing may indicate fatigue.
5. **Right-frontal hypothesis.** Pre-register a focused RH analysis, then compare its spatial pattern with other patients without pretending their coverage is equivalent.
6. **Local rather than global signals.** Use bipolar neighbors or local CAR; global median power may discard a focal correction signal.
7. **High gamma (70–150 Hz).** Often closely related to local cortical activation and movement, but explicitly notch/avoid line-noise harmonics and inspect spectra first.
8. **Cross-frequency coupling.** Only after establishing real oscillatory components and controlling waveform shape; otherwise phase–amplitude coupling is easy to overread.
9. **Decoding.** Predict future error or correction direction from past neural windows with blocked cross-validation. Random train/test splits would leak temporal structure.
10. **Subject-level replication.** Treat subjects—not thousands of samples—as the unit of generalization. With n=4, emphasize effect sizes and consistency, not population claims.

### A stronger confirmatory model

Aggregate into non-overlapping windows and fit, separately by band or channel:

\[
P(t) = \beta_0 + \beta_1 E(t) + \beta_2 T(t) + \beta_3 E(t)T(t)
       + \beta_4 \text{speed}(t) + \text{subject effects} + \epsilon(t),
\]

where continuous time \(T\) is preferable to an arbitrary early/late split. The interaction \(\beta_3\) directly tests attenuation. Use block bootstrap confidence intervals or an autocorrelation-aware model. With only four patients and different electrode coverage, hierarchical estimates will be uncertain.

### Interpretation checklist

- Is the effect consistent across subjects, or driven by one patient/channel?
- Does it survive controlling cursor speed and slow recording drift?
- Is its temporal lag compatible with monitoring/correction rather than movement generation?
- Does it survive alternate references, band definitions, window lengths, and error thresholds?
- For beta, did you keep the sign straight: lower power = stronger desynchronization?
- Are you describing association rather than claiming that error caused the activity?
"""),
md(r"""
## 12. Scratchpad: make the notebook yours

Try changing one choice at a time:

```python
# Examples
FS = 200                         # analysis rate
# theta band: (3, 7)
# beta band: (15, 25)
# window_table(d, win_s=1)
# early = time_frac <= .33; late = time_frac >= .67
```

Questions to write down before rerunning:

- What result would surprise me?
- What pattern would distinguish error monitoring from movement speed?
- Which analysis choice could manufacture the pattern I expect?
- Does RH, the right-frontal patient, truly look different—or merely have different electrode coverage?

Keep a small analysis log here. Recording predictions before looking at each new plot is a surprisingly effective guard against storytelling.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"}
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
output = ROOT / 'notebooks' / '01_ecog_exploration.ipynb'
output.write_text(json.dumps(nb, indent=1), encoding='utf-8')
print('Wrote', output.relative_to(ROOT), 'with', len(cells), 'cells')
