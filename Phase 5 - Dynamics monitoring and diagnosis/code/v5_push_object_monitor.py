"""Contact-conditioned object prediction residuals; no injected parameters."""
import numpy as np

VERSION='push_object_prediction_v1'
FEATURES=['push_contact_valid','push_sindy_object_error_m','push_node_object_error_m',
          'push_sindy_speed_error_m_s','push_node_speed_error_m_s','push_object_speed_m_s']
ERRORS=FEATURES[1:5]

def object_features(before,after,ps,pn,contact,dt):
    if not np.isfinite(dt) or dt<=0:raise ValueError('Invalid control duration')
    a=np.asarray(before,dtype=float)[17:19];b=np.asarray(after,dtype=float)[17:19]
    sp=np.asarray(ps,dtype=float)[17:19];npred=np.asarray(pn,dtype=float)[17:19]
    speed=float(np.linalg.norm(b-a)/dt)
    return dict(zip(FEATURES,[float(bool(contact)),float(np.linalg.norm(sp-b)),
        float(np.linalg.norm(npred-b)),abs(float(np.linalg.norm(sp-a)/dt)-speed),
        abs(float(np.linalg.norm(npred-a)/dt)-speed),speed]))

def robot_cube_contact(base):
    root=int(base._body_id('ur5e_base'))
    if root<0:return False
    for i in range(int(base.data.ncon)):
        c=base.data.contact[i]
        if int(c.geom1)<0 or int(c.geom2)<0 or int(c.efc_address)<0 or float(c.dist)>0:continue
        b1=int(base.model.geom_bodyid[c.geom1]);b2=int(base.model.geom_bodyid[c.geom2])
        other=b2 if b1==int(base.cube_bid) else b1 if b2==int(base.cube_bid) else None
        if other is None or other==int(base.cube_bid):continue
        while other>0 and other!=root:other=int(base.model.body_parentid[other])
        if other==root:return True
    return False

def calibrate_object(rows,interval=5,alpha=.35):
    selected=[r for r in rows if int(r['step'])%interval==0]
    episodes=sorted({int(r['episode']) for r in selected})
    if len(episodes)<8:raise ValueError('Push object calibration requires at least 8 nominal episodes')
    cut=max(1,int(len(episodes)*.7));train=set(episodes[:cut]);valid=set(episodes[cut:])
    accum=[];state=None;previous=None
    for r in selected:
        if r['phase']!='PUSH' or not r['push_contact_valid']:
            state=None;previous=None;continue
        values=np.array([r[k] for k in ERRORS],float)
        if not np.all(np.isfinite(values)):raise ValueError('Invalid nominal object residual')
        key=int(r['episode'])
        if previous is None or previous[0]!=key or int(r['step'])-previous[1]!=interval:state=None
        state=values if state is None else (1-alpha)*state+alpha*values
        accum.append((key,state.copy()));previous=(key,int(r['step']))
    tr=[v for e,v in accum if e in train];va=[v for e,v in accum if e in valid]
    if len(tr)<30 or len(va)<10 or len({e for e,v in accum if e in valid})<2:
        raise ValueError('Insufficient nominal PUSH contact samples: need 30 train, 10 validation, 2 validation episodes')
    # Hold out whole episodes. Conservative envelope uses nominal data only.
    bounds=np.maximum(np.max(tr,axis=0),np.max(va,axis=0))
    floors=np.array([.00005,.00005,.0025,.0025])
    thresholds=np.maximum(floors,1.25*bounds+floors*.2)
    return dict(version=VERSION,enabled=True,thresholds=dict(zip(ERRORS,thresholds.tolist())),
        train_episodes=sorted(train),validation_episodes=sorted(valid),train_samples=len(tr),
        validation_samples=len(va),interval=interval,alpha=alpha,confirm_checks=3)

class PushObjectMonitor:
    def __init__(self,cal=None):
        self.cal=dict(cal or {});self.reset()
        self.enabled=bool(self.cal.get('enabled') and self.cal.get('version')==VERSION)
        if self.enabled:
            if any(not np.isfinite(self.cal['thresholds'].get(k,np.nan)) or self.cal['thresholds'][k]<=0 for k in ERRORS):
                raise ValueError('Invalid push object thresholds')
    def reset(self):
        self.ema=None;self.count=0;self.previous_step=None
    def update(self,sig,step,phase):
        result={'push_object_monitor_enabled':self.enabled,'push_object_confirm_count':0,
                'push_object_shift_evidence':False,'push_sindy_object_ratio':0.,'push_node_object_ratio':0.}
        if not self.enabled or phase!='PUSH' or not sig.get('push_contact_valid',False):
            self.reset();return result
        values=np.array([sig[k] for k in ERRORS],float)
        if not np.all(np.isfinite(values)):
            self.reset();return result
        if self.previous_step is not None and step-self.previous_step!=self.cal['interval']:self.reset()
        self.previous_step=step
        alpha=self.cal['alpha'];self.ema=values if self.ema is None else (1-alpha)*self.ema+alpha*values
        ratios=self.ema/np.array([self.cal['thresholds'][k] for k in ERRORS])
        s=float(max(ratios[0],ratios[2]));n=float(max(ratios[1],ratios[3]))
        self.count=self.count+1 if s>1. and n>1. else 0
        result.update(push_sindy_object_ratio=s,push_node_object_ratio=n,
            push_object_confirm_count=self.count,push_object_shift_evidence=self.count>=self.cal['confirm_checks'])
        return result
