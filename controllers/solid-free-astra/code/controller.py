import math

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def wrap(x):
    return (x+math.pi)%(2*math.pi)-math.pi

# Estimate position and heading from the landmark and rolling wheel odometry.
# Coordinates are forward / right of the starting line.
landmarks = [(10.,-2.5),(20.,2.5),(30.,-2.5),(40.,0.)]
pose = None

def locate(s):
    global pose
    g = min(3,s['gates_passed'])
    gx,gy = landmarks[g]
    d,b = s['waypoint_distance'],s['waypoint_bearing']
    v, phi, delta = s['speed'], s['lean'], s['steer']
    w = 1.093*v*math.tan(delta)/math.cos(phi) + .02*s['lean_rate'] + .086*s['steer_rate']
    t = s['time']
    if pose is None:
        x,y,h = 0.,0.,0.
    else:
        px,py,ph,pw,pv,pt,pg = pose
        dt = t-pt
        dh = .5*(w+pw)*dt
        h = ph+dh
        ds = .5*(v+pv)*dt
        px += ds*math.cos(ph+.5*dh)
        py += ds*math.sin(ph+.5*dh)
        obs_h = math.atan2(gy-py,gx-px)-b
        h += (0.96 if g!=pg else .08*min(1.,(d/2)**2)) * wrap(obs_h-h)
        x,y = gx-d*math.cos(h+b), gy-d*math.sin(h+b)
    pose = x,y,h,w,v,t,g
    return x,y,h

amp = 2.82
f = math.pi/10.
c3 = -.034
kpeak = amp*f*f*(1+9*c3)/(1+c3)
bump = 50*kpeak-3*amp

def road(x):
    # Position, tangent angle and curvature of the reference slalom line.
    if 10. <= x <= 30.:
        a = x*f
        y = amp/(1+c3)*(math.cos(a)+c3*math.cos(3*a))
        slope = -amp*f/(1+c3)*(math.sin(a)+3*c3*math.sin(3*a))
        ddy = -amp*f*f/(1+c3)*(math.cos(a)+9*c3*math.cos(3*a))
    else:
        t = clamp((x if x<10 else 40-x)*.1,0.,1.)
        y = -amp*t*t*(3-2*t) + bump*t**3*(1-t)**2
        slope = .1*(-6*amp*t*(1-t) + bump*t*t*(3-8*t+5*t*t))
        ddy = .01*(-6*amp*(1-2*t) + bump*t*(6-24*t+20*t*t))
        # Ease into and out of the line with level wheels.
        y += 3*amp*t*t*(1-t)**3
        slope += .3*amp*t*(1-t)**2*(2-5*t)
        ddy += .03*amp*(2-18*t+36*t*t-20*t**3)
        if x>30: slope = -slope
    return y,math.atan(slope),ddy/(1+slope*slope)**1.5

# The line has a changing curvature. Smooth its corresponding bank profile
# spatially so the rider isn't being asked to snap between bank angles.
sigma=.35
samples=[(j*.2, math.exp(-.5*(j*.2/sigma)**2)) for j in range(-5,6)]
sw=sum(w for q,w in samples)
samples=[(q,w/sw) for q,w in samples]

def reference_bank(x,v,vx):
    p,dp = 0.,0.
    for q,w in samples:
        curv = road(x+vx*(q+.145))[2]
        bank = .957*math.atan(v*v/9.81*curv)
        p += w*bank
        dp += w*q/(sigma*sigma)*bank
    return p,dp

base = None
last_u = 0.
slow_u = 0.
prev_du = 0.
last_held = {'left':0., 'right':0.}
last_free = {'left':-10., 'right':-10.}

def control(s):
    global base,last_u,slow_u,prev_du
    if base is None: base = s['targets'].copy()
    x,y,h = locate(s)
    v = max(2.7, s['speed'])
    ref,course,_ = road(x)
    vx = v*math.cos(course)
    bank,bank_rate = reference_bank(x,v,vx)
    phi = s['lean']
    # Feedforward bar angle plus full-state balance and line feedback.
    wheelbase = .915
    des = math.atan(wheelbase*math.cos(phi)*road(x+.07*vx)[2])
    eh = wrap(h+.27/v*s['lean_rate']-course)
    ey = (y-ref)*math.cos(course)
    # Ask for a bounded change in bank to repair a line error, then track
    # that bank with a bounded roll rate. This keeps a big disturbance
    # from requesting a full-lock slalom back in the opposite direction.
    # A rider who is already banked back toward the line need not bank
    # even harder. Add damping from the bank relative to the line's turn.
    eh_damped = eh + .32*9.81/v*(math.tan(phi)-math.tan(bank))
    corr = v*v/9.81*(-.46*eh_damped-.116*ey)
    corr = .37*math.tanh(corr/.37)
    max_bank = math.atan(.255*v*v/(9.81*wheelbase))
    requested = clamp(bank+corr,-max_bank,max_bank)
    ff_weight = 1.-.50*min(1.,(corr/.30)**2)
    rate = clamp(ff_weight*bank_rate + 2.45*(requested-phi),-.55,.55)
    des += wheelbase*9.81/(v*v)*(phi-bank+.80*(s['lean_rate']-rate))
    # Leave clearance at the extremes of the bar arc. Only use more lock
    # when a substantial bank at the current speed really requires it.
    eq_lock = .915*9.81/(v*v)*abs(math.tan(phi))
    lock = clamp(.274+max(0.,eq_lock-.215),.274,.44)
    goal = clamp((des+.004 + .20*(des-s['steer']) - .018*s['steer_rate'])/1.085, -lock, lock)
    du = .047 if s['time']<.30 else .062
    # Avoid sharp acceleration reversals that pull the bar from a palm.
    step = clamp(.70*(goal-last_u),-du,du)
    step = clamp(step,prev_du-.068,prev_du+.068)
    u = last_u+step
    barpose = clamp((s['steer']+.01)/1.065,-.60,.60)
    if not any(s['grips'].values()):
        u,step,slow_u = barpose,0.,barpose
    else:
        u = clamp(u,barpose-.15,barpose+.15)
    last_u,prev_du = u,step
    slow_u += .38*(u-slow_u)
    # Soft impedance around a coordinated riding pose. The elbows adjust the
    # reach/height independently of the push-pull at the two shoulders.
    targets = {}
    def setj(name,off,firm):
        j = name+'_joint'
        q,dq = s['joints'][j]
        nom = base[j]+off
        targets[j] = firm*nom + (1-firm)*(q+.018*dq)
    setj('waist_yaw',-.4*slow_u,.72)
    t = s['time']
    for side,sgn in (('left',1),('right',-1)):
        grip = s['grips'][side]
        if grip: last_held[side] = t
        else: last_free[side] = t
        contact = clamp((t-last_free[side])/.20,0.,1.)
        a = barpose + contact*(u-barpose)
        # Second-order terms account for the arc the grips sweep out.
        shape = (slow_u if grip else barpose)**2
        dyaw = s['joints']['waist_yaw_joint'][0]+.4*a
        ap = -sgn*(.70*a+.76*dyaw) - .52*shape
        ar = .66*a - .86*dyaw - sgn*.25*shape
        ay = .32*a - .52*dyaw - sgn*.16*shape
        el = sgn*(.50*a+.54*dyaw) + .64*shape
        # Yield slightly at the shoulders when the rider moves relative to
        # the frame. With an open hand, reach to where the grip actually is.
        r = 1.-.63*contact
        pitch_err = r*clamp(s['torso_tilt_forward']-.25,-.30,.30)
        roll_err = r*clamp(s['torso_tilt_right']-phi,-.30,.30)
        ap += 1.3*pitch_err
        el -= 1.0*pitch_err
        ar += 1.1*roll_err
        ay += .5*roll_err
        if not grip:
            dt = t-last_held[side]
            g = clamp((dt-.15)/.35,0.,1.)
            ap -= g*(.035+.066*math.sin(5*dt))
            ar -= g*sgn*(.025+.084*math.sin(3.8*dt))
            el += g*(.045+.10*math.sin(6.2*dt))
        setj(side+'_shoulder_pitch',ap,.76)
        setj(side+'_shoulder_roll',ar,.58)
        setj(side+'_shoulder_yaw',ay,.58)
        setj(side+'_elbow',el,.60)
        setj(side+'_wrist_pitch',-.22*a*a,.42)
        # Bound the combined corrective effort of an arm. The limits apply
        # to deviations from a velocity-matched setpoint, not joint travel.
        budget=0.
        arm=[]
        for part,scale in (('shoulder_pitch',.052),('shoulder_roll',.054),('shoulder_yaw',.060),('elbow',.048)):
            j = side+'_'+part+'_joint'
            q,dq=s['joints'][j]
            center=q+.023*dq
            err=targets[j]-center
            arm.append((j,center,err))
            budget+=(err/scale)**2
        if budget>1.:
            factor=1./math.sqrt(budget)
            for j,center,err in arm:
                targets[j]=center+factor*err
        # Keep light pressure on both pedals without standing off the seat.
        preload = .5*clamp(t/.40,0.,1.)
        setj(side+'_hip_pitch',.015*preload,1.)
        setj(side+'_knee',-.035*preload,1.)
        setj(side+'_ankle_pitch',.020*preload,1.)
    throttle = 3.+clamp(.76*(s['time']-.15),0.,.85)
    return {'targets': targets, 'throttle': throttle}
