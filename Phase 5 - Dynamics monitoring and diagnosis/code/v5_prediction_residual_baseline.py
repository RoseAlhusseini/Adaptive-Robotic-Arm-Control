"""Experimental nominal-only conditional calibration of prediction errors.

Six SINDy/Neural ODE error magnitudes form the evidence. Context predicts their
nominal baseline; context itself is never used as an anomaly score. No force
sensor, scenario label or injected physical parameter enters an online decision.
"""
from collections import deque
import hashlib
from pathlib import Path
import joblib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesRegressor

VERSION='conditional_prediction_residual_v1'
ERROR_FEATURES=('sindy_joint_error','node_joint_error','sindy_velocity_error_rad_s',
                'node_velocity_error_rad_s','sindy_cart_error_m','node_cart_error_m')
CONTEXT_FEATURES=('action_norm','tracking_error','task_error','gate','phase_monitor_checks')

def features(signature):
    y=np.array([float(signature[k]) for k in ERROR_FEATURES])
    x=np.array([float(signature[k]) for k in CONTEXT_FEATURES])
    if not np.isfinite(y).all() or not np.isfinite(x).all() or (y<0).any():raise ValueError('Invalid residual/context features')
    return x,y


def fit_nominal(episodes,task,calibration_sha256,interval=5):
    ids=sorted(episodes)
    if len(ids)<30:raise ValueError('Need at least 30 nominal episodes')
    train=ids[:20];calibration=ids[20:];models={}
    phases=sorted({r['monitor_phase'] for seq in episodes.values() for r in seq})
    for phase in phases:
        selected=[(ep,r) for ep in train for r in episodes[ep] if r['monitor_phase']==phase]
        if len(selected)<30 or len({ep for ep,r in selected})<5:raise ValueError(f'Insufficient nominal training coverage for {phase}')
        pairs=[features(r) for ep,r in selected]
        x=np.array([a for a,b in pairs]);y=np.array([b for a,b in pairs]);epids=np.array([ep for ep,r in selected])
        scale=np.maximum(np.median(y,axis=0),1e-8);target=np.log1p(y/scale);out_of_episode=np.zeros_like(target)
        def regressor():return ExtraTreesRegressor(n_estimators=50,min_samples_leaf=5,random_state=0,n_jobs=1)
        for ep in set(epids):
            keep=epids!=ep;reg=regressor().fit(x[keep],target[keep]);out_of_episode[~keep]=reg.predict(x[~keep])
        covariance=LedoitWolf().fit(target-out_of_episode)
        models[phase]=dict(scale=scale,regressor=regressor().fit(x,target),covariance=covariance,threshold=None)
    artifact=dict(version=VERSION,task=task,models=models,train_episodes=train,calibration_episodes=calibration,
        calibration_sha256=calibration_sha256,interval=interval,confirmation_checks=3,threshold_margin=1.10,
        error_features=ERROR_FEATURES,context_features=CONTEXT_FEATURES,control_distribution='fixed nominal V4')
    # Thresholds from nominal episode maxima of three consecutive checks, not
    # row quantiles. Calibration episodes set bounds; they are not a test set.
    maxima={phase:[] for phase in phases}
    coverage={phase:set() for phase in phases}
    for ep,seq in episodes.items():
        previous=None;window=deque(maxlen=3)
        for row in seq:
            phase=row['monitor_phase'];step=int(float(row['step']))
            if previous is None or phase!=previous[0] or step-previous[1]!=interval:window.clear()
            previous=(phase,step);window.append(score(artifact,phase,row))
            if len(window)==3:
                maxima[phase].append(min(window))
                if ep in calibration:coverage[phase].add(ep)
    for phase in phases:
        if len(coverage[phase])<2:raise ValueError(f'Insufficient independent nominal calibration episodes for {phase}')
        models[phase]['threshold']=max(1e-9,max(maxima[phase])*artifact['threshold_margin'])
    return artifact


def score(artifact,phase,signature):
    model=artifact['models'][phase];x,y=features(signature)
    residual=np.log1p(y/model['scale'])-model['regressor'].predict(x.reshape(1,-1))[0]
    return float(model['covariance'].mahalanobis(residual.reshape(1,-1))[0])


class PredictionResidualBaseline:
    def __init__(self,artifact=None):
        self.artifact=artifact;self.reset()
    @classmethod
    def load(cls,root,task):
        root=Path(root);path=root/'runs/hybrid_residual_v5_dynamics_shift'/task/'prediction_residual_baseline.joblib'
        if not path.is_file():raise RuntimeError('Missing prediction residual baseline; run prepare_v5_prediction_residual_baseline.py first')
        artifact=joblib.load(path)
        cal=path.with_name('dynamics_monitor_calibration.json')
        if (artifact.get('version')!=VERSION or artifact.get('task')!=task
            or artifact.get('calibration_sha256')!=hashlib.sha256(cal.read_bytes()).hexdigest()):
            raise RuntimeError('Baseline/calibration mismatch; rebuild baseline from matching nominal traces')
        return cls(artifact)
    def reset(self):self.previous=None;self.count=0
    def update(self,signature,step,phase):
        result=dict(prediction_residual_baseline_enabled=self.artifact is not None,
            prediction_residual_score=float('nan'),prediction_residual_threshold=float('nan'),
            prediction_residual_bad=False,prediction_residual_confirmed=False,prediction_residual_count=0,
            prediction_residual_status='disabled')
        if self.artifact is None:return result
        phase_changed=self.previous is not None and phase!=self.previous[0]
        if self.previous is not None and (phase!=self.previous[0] or step-self.previous[1]!=self.artifact['interval']):self.count=0
        self.previous=(phase,step)
        if phase not in self.artifact['models']:
            self.count=0;result['prediction_residual_status']='unseen_phase';return result
        try:value=score(self.artifact,phase,signature)
        except (ValueError,KeyError,TypeError):
            self.count=0;result['prediction_residual_status']='invalid_features';return result
        threshold=self.artifact['models'][phase]['threshold'];bad=bool(np.isfinite(value) and value>threshold)
        if phase_changed and self.artifact.get('skip_first_check_after_phase_change',False):
            # Keep the transition measurement visible, but start confirmation
            # with the following fresh check in the new phase. A persistent
            # fault still requires the same three eligible consecutive checks.
            self.count=0
            result.update(prediction_residual_score=value,prediction_residual_threshold=threshold,
                prediction_residual_bad=bad,prediction_residual_status='phase_transition')
            return result
        self.count=self.count+1 if bad else 0
        result.update(prediction_residual_score=value,prediction_residual_threshold=threshold,
            prediction_residual_bad=bad,prediction_residual_count=self.count,
            prediction_residual_confirmed=self.count>=self.artifact['confirmation_checks'],prediction_residual_status='valid')
        return result
