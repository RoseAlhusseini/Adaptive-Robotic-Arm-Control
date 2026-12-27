"""Ideal simulated total-contact-force / COM-acceleration mass observer.

Includes floor forces. Never reads live body mass, inertia or shift parameters.
"""
from collections import deque
import numpy as np
import mujoco

VERSION='push_total_contact_mass_v1'

def mass_from_force(force,acceleration,gravity):
    force=np.asarray(force,float);excitation=np.asarray(acceleration,float)-np.asarray(gravity,float)
    if not np.all(np.isfinite(np.r_[force,excitation])):return None
    norm=float(excitation@excitation)
    if norm<1.:return None
    mass=float(force@excitation/norm)
    if not np.isfinite(mass) or mass<=0:return None
    mismatch=float(np.linalg.norm(force-mass*excitation)/max(np.linalg.norm(force),1e-8))
    return mass if mismatch<=.10 else None

class PushMassObserver:
    def __init__(self,cal=None,enabled=True):
        self.cal=dict(cal or {});self.enabled=bool(enabled);self.reset()
        self.calibrated=bool(self.cal.get('enabled') and self.cal.get('version')==VERSION)
        if self.calibrated:
            if not np.isfinite(self.cal.get('reference_mass_kg',np.nan)) or self.cal['reference_mass_kg']<=0:
                raise ValueError('Invalid nominal push mass')
            if not np.isfinite(self.cal.get('relative_threshold',np.nan)) or self.cal['relative_threshold']<=0:
                raise ValueError('Invalid push mass threshold')
    def reset(self):
        self.samples=deque(maxlen=5);self.count=0;self.confirmed=False;self.last_step=None
    def sample(self,env,step):
        out=dict(push_mass_sensor_valid=False,push_mass_sensor_status='disabled',
            push_mass_sample_kg=float('nan'),push_mass_estimate_kg=float('nan'),
            push_mass_observer_enabled=self.enabled and self.calibrated,
            push_mass_shift_confirmed=False,push_mass_confirm_count=0,
            push_mass_relative_error=float('nan'),push_mass_reference_kg=self.cal.get('reference_mass_kg',float('nan')))
        if not self.enabled or env.task!='push':return out
        if self.last_step is not None and step<=self.last_step:self.reset()
        self.last_step=step
        def invalid(reason):
            self.samples.clear();self.count=0
            out.update(push_mass_sensor_status=reason,push_mass_shift_confirmed=self.confirmed)
            return out
        base=env.base;m,d=base.model,base.data;bid=int(base.cube_bid);dof=int(base.cube_dof_adr)
        jid=int(m.body_jntadr[bid])
        if (int(m.body_jntnum[bid])!=1 or int(m.jnt_type[jid])!=int(mujoco.mjtJoint.mjJNT_FREE)
            or int(m.jnt_dofadr[jid])!=dof or int(m.body_parentid[bid])!=0
            or np.linalg.norm(m.body_ipos[bid])>1e-8 or np.linalg.norm(m.dof_armature[dof:dof+6])>1e-8):
            return invalid('unsupported_cube_layout')
        for name in ['qfrc_passive','qfrc_applied','qfrc_actuator']:
            if np.linalg.norm(getattr(d,name)[dof:dof+6])>1e-7:return invalid('unmeasured_joint_force')
        if np.linalg.norm(d.xfrc_applied[bid])>1e-7:return invalid('unmeasured_body_force')
        force=np.zeros(3);contacts=0
        for i in range(int(d.ncon)):
            c=d.contact[i];g1,g2=int(c.geom1),int(c.geom2)
            if min(g1,g2)<0 or int(c.efc_address)<0:continue
            b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            sign=-1. if b1==bid and b2!=bid else 1. if b2==bid and b1!=bid else 0.
            if sign==0.:continue
            local=np.zeros(6);mujoco.mj_contactForce(m,d,i,local)
            if np.linalg.norm(local[:3])<=1e-7:continue
            force+=sign*np.asarray(c.frame,float).reshape(3,3).T@local[:3];contacts+=1
        if not contacts:return invalid('no_force_bearing_contact')
        acceleration=np.asarray(d.qacc[dof:dof+3],float)
        mass=mass_from_force(force,acceleration,m.opt.gravity)
        if mass is None:return invalid('inconsistent_force_acceleration')
        self.samples.append(mass)
        estimate=float(np.median(self.samples))
        valid=len(self.samples)==self.samples.maxlen
        out.update(push_mass_sensor_valid=valid,push_mass_sensor_status='valid' if valid else 'warming_up',
            push_mass_sample_kg=mass,push_mass_estimate_kg=estimate,
            push_total_contact_force_z_n=float(force[2]),push_cube_acceleration_z_m_s2=float(acceleration[2]))
        if valid and self.calibrated:
            relative=abs(estimate/self.cal['reference_mass_kg']-1.)
            self.count=self.count+1 if relative>self.cal['relative_threshold'] else 0
            self.confirmed=self.confirmed or self.count>=3
            out['push_mass_relative_error']=relative
        else:self.count=0
        out.update(push_mass_shift_confirmed=self.confirmed,push_mass_confirm_count=self.count)
        return out

def calibrate_push_mass(rows):
    valid=[r for r in rows if r.get('push_mass_sensor_valid') and np.isfinite(r.get('push_mass_estimate_kg',np.nan))]
    episodes=sorted({int(r['episode']) for r in valid})
    if len(valid)<100 or len(episodes)<8:raise ValueError('Need 100 valid nominal push mass samples and 8 episodes')
    cut=int(len(episodes)*.7);train=set(episodes[:cut]);validation=set(episodes[cut:])
    tr=[r['push_mass_estimate_kg'] for r in valid if r['episode'] in train]
    va=[r['push_mass_estimate_kg'] for r in valid if r['episode'] in validation]
    if len(tr)<60 or len(va)<30:raise ValueError('Insufficient nominal push mass train/validation data')
    reference=float(np.median(tr));errors=np.abs(np.r_[tr,va]/reference-1.)
    return dict(version=VERSION,enabled=True,reference_mass_kg=reference,
        relative_threshold=max(.12,float(errors.max())*1.5+.02),window_samples=5,confirm_checks=3,
        train_episodes=sorted(train),validation_episodes=sorted(validation),samples=len(valid))
