
import numpy as np, math
def rot(axis, a):
    c,s=math.cos(a),math.sin(a)
    if axis=='x': return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    if axis=='y': return np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def rpy(r,p,y): return rot('z',y)@rot('y',p)@rot('x',r)
def T(R=np.eye(3),p=(0,0,0)):
    M=np.eye(4); M[:3,:3]=R; M[:3,3]=p; return M
def wrist_frame(q, side):
    sgn = 1 if side=='left' else -1
    M = T(rot('z',q['waist_yaw_joint']))
    M = M@T(np.eye(3),(-0.0039635,0,0.035))@T(rot('x',q['waist_roll_joint']))
    M = M@T(np.eye(3),(0,0,0.019))@T(rot('y',q['waist_pitch_joint']))
    p=side+'_'
    M = M@T(rpy(sgn*0.27931,0,0),(0.0039563,sgn*0.10022,0.24778))@T(rot('y',q[p+'shoulder_pitch_joint']))
    M = M@T(rpy(-sgn*0.27925,0,0),(0,sgn*0.038,-0.013831))@T(rot('x',q[p+'shoulder_roll_joint']))
    M = M@T(np.eye(3),(0,sgn*0.00624,-0.1032))@T(rot('z',q[p+'shoulder_yaw_joint']))
    M = M@T(np.eye(3),(0.015783,0,-0.080518))@T(rot('y',q[p+'elbow_joint']))
    M = M@T(np.eye(3),(0.100,sgn*0.00188791,-0.010))@T(rot('x',q[p+'wrist_roll_joint']))
    M = M@T(np.eye(3),(0.038,0,0))@T(rot('y',q[p+'wrist_pitch_joint']))
    M = M@T(np.eye(3),(0.046,0,0))@T(rot('z',q[p+'wrist_yaw_joint']))
    return M
