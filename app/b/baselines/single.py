"""Compile a read-only one-snapshot forward path from a fitted RUL checkpoint."""
import numpy as np
from .harmonics import adjustment

def network(model):
    weights=model.params['w1']
    intercept=model.params['b1']
    out=model.params['w2'][:,0]
    output_bias=model.params['b2'][0]
    center=model.mean
    scale=model.scale
    target_scale=model.meta['target_scale']
    target_mean=model.meta['target_mean']
    log_eps=model.meta.get('rul_log_eps')
    # The encoded monotone curve has one input per hidden unit (or a zero unit).
    column=None
    if np.all(np.count_nonzero(weights,axis=0)<=1):
        column=np.argmax(abs(weights),axis=0)
        gain=weights[column,np.arange(len(column))]
    def evaluate(x):
        normalized=(x-center)/scale
        np.clip(normalized,-10.,10.,out=normalized)
        h=normalized@weights if column is None else normalized[column]*gain
        h+=intercept
        np.tanh(h,out=h)
        value=float((h@out+output_bias)*target_scale+target_mean)
        if log_eps:
            # Same inverse transform as Predictor.network_output.
            return max(0.,float(np.exp(min(value,50.)))-float(log_eps))
        return max(0.,value)
    return evaluate

def build(model):
    base_network=network(model.parent)
    parent_network=network(model.base) if model.base is not None else None
    anchor_network=network(model.anchor) if model.anchor is not None else None
    anchor_weight=model.parent.meta.get('rul_anchor_weight',0.)
    curve_network=network(model.curve) if model.curve is not None else None
    weight=model.parent.meta.get('rul_aux_weight',0.)
    prior=model.parent.meta.get('rul_prior',0.)
    cfg=model.parent.meta.get('rul_harmonic')
    stages=model.stages
    def predict_one(values):
        x=np.asarray(values,dtype=np.float64)
        if x.ndim!=1 or len(x)!=len(model.parent.mean) or not np.isfinite(x).all():
            raise ValueError('Invalid B snapshot')
        base=base_network(x)
        if weight:
            aux=curve_network(x) if curve_network is not None else prior
            base=(1-weight)*base+weight*aux
        if stages is not None:
            # Same terminal correction as Stages.correct, evaluated for one row.
            scores=stages.probabilities(x[None,:])[0]
            for i,horizon in enumerate(stages.horizons):
                damping=float(np.maximum(0.,2*scores[i]-1))
                base-=damping*max(base-(horizon-1)/2,0.)
        if cfg:
            base*=float(np.asarray(adjustment(x[None,:],cfg)).reshape(-1)[0])
        if anchor_network is not None:
            base=(1-anchor_weight)*base+anchor_weight*anchor_network(x)
        if parent_network is not None:
            reference=parent_network(x)
            if base>400. and reference>1200. and reference>1.15*base:
                base=reference
        return base
    return predict_one
