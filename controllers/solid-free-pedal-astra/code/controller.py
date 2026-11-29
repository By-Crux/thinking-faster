"""Crank-synchronized gait, an arm-operated bank controller, and course tracking."""
import math
from math import sin,cos,tan,atan,atan2,acos,hypot,sqrt,pi

def clip(x,lo,hi): return min(max(x,lo),hi)
def wrap(x): return (x+pi)%(2*pi)-pi

# Approximate two-link geometry, in units of thigh length. The shoes pivot
# freely, and a small fixed ankle angle extends the second link to the cleat.
L=hypot(1.10,0.15)
alpha=atan2(.15,1.10)
def pedal_pose(angle):
    x=.320+.413*cos(angle)
    down=1.474+.413*sin(angle)
    k=acos(clip((x*x+down*down-1-L*L)/(2*L),-.999,.999))
    h=-atan2(x,down)-atan2(L*sin(k),1+L*cos(k))
    return h,k+alpha

# Odometry in a ground frame whose lateral axis points right. Use the fixed
# arch both for a range fix and as a bearing reference for heading.
x=y=psi=0.
last=None
gates=[(10,-2.5),(20,2.5),(30,-2.5),(40,0)]
def locate(s):
    global x,y,psi,last
    v=s['speed']; steer=s['steer']; bank=s['lean']; t=s['time']
    gx,gy=gates[min(s['gates_passed'],3)]; d=s['waypoint_distance']; b=s['waypoint_bearing']
    if last:
        dt=t-last[0]; ds=(v+last[1])*.5*dt
        dp=1.10*tan(.5*(steer+last[2]))*ds+.05*(steer-last[2]); side=.277*(bank-last[3]); mid=psi+.5*dp
        x+=ds*cos(mid)-side*sin(mid); y+=ds*sin(mid)+side*cos(mid); psi+=dp
        a=atan2(gy-y,gx-x); z=hypot(gy-y,gx-x)
        if d>1.8:
            psi+=.45*wrap(a-b-psi)
            x+=.65*(z-d)*cos(a); y+=.65*(z-d)*sin(a)
        else:
            x+=.5*(gx-d*cos(psi+b)-x); y+=.5*(gy-d*sin(psi+b)-y)
    last=(t,v,steer,bank)

# Reference lane, in 5 m sections. Specify offset, slope and second
# derivative; smooth connections and fairly wide turns around the arches.
knots=[(0,0,-.015),(-1.15,-.39,0),(-2.37,0,.17),(0,.87,0),
       (2.37,0,-.17),(0,-.87,0),(-2.37,0,.17),(-1.15,.39,0),(0,0,-.11)]
segments=[]
for (a,b,c),(a1,b1,c1) in zip(knots,knots[1:]):
    b=5*b; c=12.5*c
    dy=a1-(a+b+c); ds=5*b1-b-2*c; dc=25*c1-2*c
    segments.append((a,b,c,10*dy-4*ds+.5*dc,-15*dy+7*ds-dc,6*dy-3*ds+.5*dc))

def path(x):
    if x>=40: return -.055*(x-40)**2,-.11*(x-40),-.11
    j=max(0,int(x*.2)); z=x*.2-j
    a,b,c,d,e,f=segments[j]
    return (a+z*(b+z*(c+z*(d+z*(e+z*f)))),
            .20*(b+z*(2*c+z*(3*d+z*(4*e+z*5*f)))),
            .04*(2*c+z*(6*d+z*(12*e+z*20*f))))

phase=0.; u_last=0.; dbank=0.; lastbank=0.; e_last=0.; base=None
pitch_nom=.25; lastpitch=.25; lastrr=0.; head_fast=0.; head_slow=0.

def control(s):
    global phase,u_last,dbank,lastbank,e_last,base
    global pitch_nom,lastpitch,lastrr,head_fast,head_slow
    if base is None: base=dict(s['targets'])
    q=s['joints']; T={};v=s['speed']; t=s['time']; a=s['crank_angle']
    # A smooth phase clock, with limited advance relative to the measured
    # crank so that a lagging pedal is loaded gradually, not kicked.
    freq=clip(5.08+1.4*(3.05-v),2.,7.)*clip((t+.025)/1.35,0.,1.)
    phase+=.05*freq
    lead=clip(wrap(phase-a),-.23,.48)
    phase=a+lead
    for side,theta in [('right',a),('left',a+pi)]:
        h,k=pedal_pose(theta); hn,kn=pedal_pose(theta+lead)
        for name,cur,des in [('hip_pitch',h,hn),('knee',k,kn)]:
            j=side+'_'+name+'_joint'
            T[j]=des+.45*(q[j][0]-cur)
        j=side+'_ankle_pitch_joint'; T[j]=.032-.032*cos(theta+lead)
        for name in ('hip_roll','hip_yaw','ankle_roll'):
            j=side+'_'+name+'_joint'; T[j]=.45*base[j]+.55*q[j][0]
    locate(s)
    bank=.64*s['lean']+.36*s['torso_tilt_right']
    dbank=.16*dbank+.84*(.58*(.6*s['lean_rate']+.4*s['torso_spin'][0])+.42*(bank-lastbank)*20); lastbank=bank
    # Track a point near the rider rather than chasing the contact patch as
    # it moves back and forth under the rider during balance corrections.
    xp=x+.28*cos(psi)-.42*sin(bank)*sin(psi)
    yp=y+.28*sin(psi)+.42*sin(bank)*cos(psi)
    yr,sl,c=path(xp)
    # The course supplies a nominal curvature and bank profile. Follow both
    # the bank and its slope as we round the turns. Average the curvature
    # over a small interval of the geometric path for a smooth bank cue.
    def curvature(at):
        _,slope,c2=path(max(0.,at)); return c2/(1+slope*slope)**1.5
    k=c/(1+sl*sl)**1.5
    ka=curvature(xp-1.10); kb=curvature(xp+1.10)
    kff=.5*k+.25*(ka+kb)
    bank0=atan(v*v/9.81*kff)
    d0=(kb-ka)/2.20*v*cos(psi)*v*v/9.81*cos(bank0)**2
    course=psi+.65*dbank/max(1.5,v)+.28*9.81/max(v*v,4)*bank
    herr=wrap(atan(sl)-course)
    head_fast+=.48*(herr-head_fast); head_slow+=.086*(head_fast-head_slow)
    corr=.56*herr+clip(.48*(head_fast-head_slow),-.13,.13)+.118*(yr-yp)/sqrt(1+sl*sl)
    ref=clip(bank0+atan(v*v/9.81*corr),-.36,.36)
    st=s['steer']; gain=9/max(v*v,4); support=gain*bank
    # Budget steering away from the balance point. Once the fork is well
    # into the turn, start unloading it: the bars take time to come back.
    over=st-support
    effort=gain*(1.52*clip(bank-ref,-.17,.17)+.61*(dbank-d0))-.78*over*min(1.,abs(over)/.14)
    exc=.235+.090*clip((abs(dbank)-.48)/.55,0,1)
    des=clip(support+clip(effort,-exc,exc),-.52,.52)
    u=.82*des+.18*u_last; u_last=u
    emax=.070+.015*clip((abs(dbank)-.50)/.50,0,1)
    e=clip(.68*(u-st)-.029*s['steer_rate'],-emax,emax)
    # Limit start-up impulses at the grips, but ease off quickly once the
    # fork is moving fast enough or the bank starts to come back.
    accel=.032 if (e_last*e>=0 and abs(e)>abs(e_last)) else .052
    e=e_last+clip(e-e_last,-accel,accel); e_last=e
    j='waist_yaw_joint'; T[j]=.5*q[j][0]-.5*.16*st-.18*e
    T['waist_pitch_joint']=.25+.055*min(t,1.)
    # A little compliance in all directions keeps the arms from fighting the
    # closed kinematic chain as alternating leg loads rock the saddle.
    # Roll of the rider relative to the frame: allow the arms to reach across
    # when the torso is buffeted. Keep the hands at the bar, not at the same
    # point relative to the shoulders.
    rr=s['torso_tilt_right']-s['lean']+.02*st+.011*cos(a)
    drr=.55*20*(rr-lastrr)+.45*(s['torso_spin'][0]-s['lean_rate']); lastrr=rr
    T['waist_roll_joint']=clip(-.54*rr-.050*drr,-.11,.11)
    rr=clip(rr+.035*drr,-.20,.20)
    pitch=s['torso_tilt_forward']; pr=pitch-(pitch_nom+.15*st*st)
    dp=(pitch-lastpitch)*20; lastpitch=pitch
    if all(s['grips'].values()): pitch_nom+=.038*clip(pr,-.08,.08)
    T['waist_pitch_joint']+=clip(-.50*pr-.039*dp,-.12,.12)
    for side,sgn in [('left',1),('right',-1)]:
        cyc=sgn*(.012*sin(a)+.021*cos(a))*min(t,1.)
        offsets={'shoulder_pitch':(-1.13*sgn,-.15,.34,cyc-.015),
                 'elbow':(.64*sgn,.78,.24,-cyc+.9*sgn*rr),
                 'shoulder_yaw':(.34,-.30*sgn,.25,.78*rr),'shoulder_roll':(0.,0.,.23,-.016*sgn+.35*rr),
                 'wrist_yaw':(.035,0.,.22,0.),'wrist_pitch':(.14*sgn,-.22,.22,0.)}
        for nm,(slope,quad,stiff,bias) in offsets.items():
            j=side+'_'+nm+'_joint'; nom=base[j]+bias+slope*st+quad*st**2
            inc=stiff*(nom-q[j][0])+(slope+quad*(2*st+e))*e*.91
            if not s['grips'][side]:
                # Reach for where that end of the actual bar is moving,
                # rather than pushing further toward the steering command.
                pitch_comp={'shoulder_pitch':.62,'elbow':-2.0}.get(nm,0.)*pr
                reach=nom+pitch_comp+(slope+2*quad*st)*clip(.05*s['steer_rate'],-.08,.08)
                inc=.74*(reach-q[j][0])
            T[j]=q[j][0]+clip(inc,-.09,.09)
    return {'targets':T}
