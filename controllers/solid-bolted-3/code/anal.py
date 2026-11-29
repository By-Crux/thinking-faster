import json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,"<sandbox>/arm2/solid-bolted-3")
import path as pathmod

def load(n):
    A=f'/Users/Shared/thinking-faster/arm2/solid-bolted-3/attempts/attempt-{n:02d}/'
    L=[json.loads(l) for l in open(A+'states.jsonl')]
    C=[json.loads(l) for l in open(A+'controller.log') if l.startswith('{')]
    return L,C
def crossings(L):
    x=np.array([s['x'] for s in L]); y=-np.array([s['y'] for s in L]); lean=np.array([s['lean'] for s in L])
    out=[]
    for gx,gy in [(10,-2.5),(20,2.5),(30,-2.5),(40,0)]:
        k=np.searchsorted(x,gx)
        if 0<k<len(x):
            yy=y[k-1]+(y[k]-y[k-1])*(gx-x[k-1])/(x[k]-x[k-1])
            inside = (yy-gy)*(-np.sign(gy)) if gy!=0 else yy-gy
            out.append((gx,round(float(inside),3),round(float(lean[k]),3)))
    return out
def plot(n, fn, A=2.6):
    L,C=load(n)
    P=pathmod.Path(A=A)
    t=np.array([s['time'] for s in L])
    lean=np.array([s['lean'] for s in L]); st=np.array([s['steer'] for s in L])
    x=np.array([s['x'] for s in L]); y=-np.array([s['y'] for s in L])
    tc=np.array([c['t'] for c in C]); 
    g=lambda k: np.array([c.get(k,np.nan) for c in C])
    fig,ax=plt.subplots(4,1,figsize=(11,14))
    ax[0].plot(P.x,P.y,'g--')
    ax[0].plot(x,y,'.-',ms=2)
    for gx,gy in [(10,-2.5),(20,2.5),(30,-2.5),(40,0)]:
        ax[0].plot([gx,gx],[gy-1.5,gy+1.5],'r-',lw=3); ax[0].plot(gx,gy,'kx')
    ax[0].set_xlim(-1,42); ax[0].invert_yaxis(); ax[0].set_aspect('equal'); ax[0].grid()
    ax[1].plot(t,lean,label='lean'); ax[1].plot(tc,g('pr'),label='phi_ref'); ax[1].plot(tc,g('e'),label='cte'); ax[1].plot(tc,g('ep'),label='head err');ax[1].plot(t,[s['lean_rate']/4 for s in L],':',label='lean_rate/4');ax[1].legend(); ax[1].grid()
    ax[2].plot(t,st,label='steer'); ax[2].plot(tc,g('dd'),label='delta_des'); ax[2].plot(tc,g('k'),label='kappa'); ax[2].plot(tc,g('kff'),label='kff'); ax[2].legend(); ax[2].grid()
    ax[3].plot(t,[s['speed']-3 for s in L],label='speed-3'); ax[3].plot(t,[s['torso_tilt_right'] for s in L],label='torso tilt'); ax[3].plot(t,[s['torso_tilt_forward']-0.25 for s in L],label='torso fwd-0.25'); ax[3].plot(t,[s['joints']['waist_roll_joint'][0] for s in L],label='waist roll'); ax[3].plot(t,[s['joints']['waist_yaw_joint'][0] for s in L],label='waist yaw'); ax[3].legend(); ax[3].grid()
    plt.tight_layout(); plt.savefig(fn,dpi=70)
    print('crossings (gate x, inside offset from centre, lean):', crossings(L))
    print('max |e|', np.nanmax(np.abs(g('e'))), 'max |lean|', np.abs(lean).max(), 'max |steer|', np.abs(st).max())
