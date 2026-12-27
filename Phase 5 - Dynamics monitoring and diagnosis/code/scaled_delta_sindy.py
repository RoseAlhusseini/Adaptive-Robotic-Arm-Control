"""Discrete sparse polynomial dynamics with scaled inputs, library and targets.

STLSQ is implemented here with ridge refits; no PySINDy version-dependent
serialization. Output remains a delta, matching the existing V5 interface.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from threadpoolctl import threadpool_limits

class ScaledDeltaSINDy:
    def __init__(self,degree=2,threshold=.02,alpha=1.,moving_weight=1.):
        self.degree=degree;self.threshold=threshold;self.alpha=alpha;self.moving_weight=moving_weight
    def fit(self,features,delta):
        features=np.asarray(features,float);delta=np.asarray(delta,float)
        if features.shape[1]!=36 or delta.shape[1]!=29:raise ValueError('Expected 29 observations and 7 actions')
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(delta)):raise ValueError('Nonfinite training data')
        self.input_indices=np.r_[np.arange(20),np.arange(29,36)]
        raw=features[:,self.input_indices]
        self.input_scaler=StandardScaler().fit(raw)
        self.library=PolynomialFeatures(self.degree,include_bias=False)
        f=self.library.fit_transform(self.input_scaler.transform(raw))
        self.library_scaler=StandardScaler().fit(f)
        f=self.library_scaler.transform(f)
        theta=np.c_[np.ones(len(f)),f]
        self.target_scale=np.maximum(delta[:,:20].std(axis=0),1e-6)
        target=delta[:,:20]/self.target_scale
        weights=np.where(np.linalg.norm(delta[:,17:19],axis=1)>1e-5,self.moving_weight,1.)
        self.coef_=np.zeros((20,theta.shape[1]))
        with threadpool_limits(limits=1):
            gram=theta.T@(theta*weights[:,None]);rhs=theta.T@(target*weights[:,None])
            def solve(active,col):
                g=gram[np.ix_(active,active)].copy()
                reg=np.full(len(active),self.alpha);reg[active==0]=0.
                g.flat[::len(active)+1]+=reg
                return np.linalg.solve(g,rhs[active,col])
            for col in range(20):
                if np.max(np.abs(delta[:,col]))<1e-12:continue
                active=np.arange(theta.shape[1]);coef=solve(active,col)
                for _ in range(8):
                    keep=np.abs(coef)>=self.threshold
                    keep[active==0]=True
                    chosen=active[keep]
                    if np.array_equal(chosen,active):break
                    active=chosen;coef=solve(active,col)
                self.coef_[col,active]=coef
        return self
    def predict(self,features):
        features=np.asarray(features,float)
        if features.ndim!=2 or features.shape[1]!=36:raise ValueError('Expected [N,36] state/action matrix')
        z=self.input_scaler.transform(features[:,self.input_indices])
        theta=np.c_[np.ones(len(z)),self.library_scaler.transform(self.library.transform(z))]
        dx=np.zeros((len(z),36))
        dx[:,:20]=(theta@self.coef_.T)*self.target_scale
        # Known observation identities: target is static within an episode.
        dx[:,23:26]=dx[:,17:20]-dx[:,14:17]
        dx[:,26:29]=-dx[:,17:20]
        return dx
