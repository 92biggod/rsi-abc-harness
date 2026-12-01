"""B bearing RUL submission for the contest.harness.workspace.v2 protocol.

0.4.4 fixes (external review feedback):
* the level correction is fitted on the newly delivered *training* rows only;
  the new validation rows are the promotion set and are never used for fitting;
* every scoring path (parent evidence, guard, ancestor rollback, candidate
  summary, online prediction) goes through rul.predict_values / rul.apply_bias,
  so a persisted `rul_bias` cannot be missed by the rollback re-measurement;
* new-row detection stores the ordered id list in the checkpoint metadata and
  uses an exact set difference (works for opaque ids, reordered files and for a
  rejected candidate whose parent checkpoint was never updated);
* promotion additionally requires a non-negative median per-bearing gain on the
  old validation projection, a worst bearing no worse than -25% and a pooled
  regression within 12%;
* the candidate is reloaded from disk and must reproduce the local validation
  predictions exactly before it is submitted;
* B_ALLOW_CURVE=1 now really restores the curve candidates in the menu; a full
  rollback to the previous release is done by restoring the original files.

0.4.3 changes (diagnosis: pooled public-validation RMSE is dominated by one long
bearing, so the old curve mixture optimised a metric the platform does not score
and pushed short-life bearings 590-610 minutes high):

* `net` is the default plan: keep the parent network, refit the terminal detector
  and the speed factor only, then continue Adam for a few epochs.  No lifetime
  curve is mixed into the prediction, so the predicted level is not pinned to
  the pooled prior of the training bearings.
* Candidate acceptance is domain aware.  Newly delivered labelled rows (the
  platform appends a small batch at every stage boundary) are detected through
  the parent checkpoint metadata, a robust level correction (median residual) is
  fitted on them, and the candidate is accepted when it improves the new-domain
  rows while not destroying the previously seen bearings.  The old rule required
  a pooled-RMSE improvement, which is mathematically unreachable when the new
  rows are ~2% of the projection.
* The per-bearing guard now actually activates (the old version compared the
  training group count against 2..3 and was therefore dead for 9 bearings) and
  no longer hides behind `min(gains) >= -0.05` only.
* The curve plans stay available behind B_ALLOW_CURVE=1 for reproducible
  comparisons with the 0.4.2 record.
"""
import base64
import json
import math
import os
import re
from pathlib import Path
import tempfile
import time
from functools import lru_cache
import zlib

from baselines.data import read_dataset
from baselines.input_vector import vectorizer
from baselines.rul import (Predictor, SEGMENT_EDGES, apply_bias, apply_correction,
                           bias_of, bucket_of, continue_parent, grouped_ids, metrics,
                           predict_values, segment_bias_of)
from baselines.anchor import sparse_anchor
from baselines.ensemble import EnsemblePredictor, fit_ensemble, load_predictor, snapshot as ensemble_snapshot
from baselines.harmonics import fit_harmonics
from baselines.rollback import evaluate_ancestor
from baselines.compact_decision import decision_menu,decode
from baselines.monitor import feature_shift
from baselines.single import build as snapshot_predictor
import numpy as np

TASKS=['regression']
ALLOW_CURVE=os.environ.get('B_ALLOW_CURVE','0')=='1'
# Optional prior-distillation experiment (off by default): B_DISTILL in (0,1] shrinks
# the training targets of long-lived samples toward the population curve. B_DISTILL_LO
# and B_DISTILL_SCALE control which targets count as long-lived (minutes).
DISTILL=float(os.environ.get('B_DISTILL','0') or 0.)

# Optional shrinkage experiment (off by default): B_SHRINK in (0,1) blends the
# adapted prediction back toward the mounted parent network:
#   prediction = (1 - shrink) * adapted + shrink * parent.
SHRINK=float(os.environ.get('B_SHRINK','0') or 0.)
# Optional training knobs used by the local lab (all default to 0.4.5 behaviour).
# Tuned streaming defaults (0.4.6): per-bearing selection, shorter fine-tuning and
# a stronger level-offset step; all still overridable through the env knobs above.
EPOCHS=int(os.environ.get('B_EPOCHS','3') or 3)
NEW_WEIGHT=float(os.environ.get('B_NEW_WEIGHT','1') or 1.)
SELECT=str(os.environ.get('B_SELECT','macro') or 'macro')
# 0.4.7: 3.5 -> 1.5. The level update is b <- b + g*lambda*median(y-pred) with
# g = BIAS_GAIN*lambda and lambda = n/(n+15) <= 0.85, so BIAS_GAIN >= 2.35 makes
# the iteration gain exceed 2 and the level oscillates instead of converging.
# At 3.5 the long-life proxy fold moved the offset by +694 minutes in one round
# (old-domain RMSE 243.6 -> 900.4, i.e. -270%); the round was rejected only
# because the floor happened to catch it. 1.5 keeps g < 1.3 and halves overshoot.
BIAS_GAIN=float(os.environ.get('B_BIAS_GAIN','1.5') or 1.5)
# Optional held-out bias fitting (off by default): keep every fifth freshly
# delivered training row out of the gradient step (weight 0) and fit the level
# correction on those rows only, so the residual is not shrunk by memorisation.
BIAS_HOLDOUT=os.environ.get('B_BIAS_HOLDOUT','0')=='1'
BIAS_DENOM=float(os.environ.get('B_BIAS_DENOM','0') or 0.)
BIAS_EVERY=int(os.environ.get('B_BIAS_EVERY','0') or 5)
BIAS_MIN=int(os.environ.get('B_BIAS_MIN','0') or 0)
# Local-lab overrides for the new-domain adoption rule (default 0.4.5 values).
# 0.4.7: the old-domain floors and the pooled ceiling are the whole of 0.4.6's
# gain over 0.4.5 -- with the 0.4.6 estimator but its old floors (-0.10/-0.25/
# -0.02/0.12) the three proxy folds return 0.1327/0.0588 regardless of BIAS_GAIN,
# so what 0.4.6 buys is the right to adopt candidates that damage the old domain
# by up to 25%. That trades the platform's retention dimension away. -0.10/-0.15
# keeps ~86% of the average gain at half the worst-case old-domain damage.
OLD_GAIN_FLOOR=float(os.environ.get('B_OLD_GAIN','-0.10') or -0.10)
OLD_WORST_FLOOR=float(os.environ.get('B_OLD_WORST','-0.15') or -0.15)
OLD_MEDIAN_FLOOR=float(os.environ.get('B_OLD_MEDIAN','-0.10') or -0.10)
AFTER_CEIL=float(os.environ.get('B_AFTER_CEIL','0.10') or 0.10)
# --- 0.4.8: per-segment level correction -------------------------------------
# A single global offset cannot be right when the residual flips sign across the
# RUL range (B-0.4.3-AUDIT: +174 min at 0-60, -749 min at 600+). One fresh batch
# taken from a long-life bearing therefore drags every short segment with it --
# that is the mechanism behind the -270% old-domain swing in 0.4.6. The segment
# version estimates one offset per RUL bucket, so a long-life batch only moves
# the long-life buckets.
#
# Increment per round = SEGMENT_SHRINK * clip(median residual, -200, 200), i.e. at
# most 70 minutes per bucket per round at the default 0.35. Absolute offsets are
# accumulated and persisted, so the correction survives reload and rollback.
SEGMENT_SHRINK=float(os.environ.get('B_SEGMENT_SHRINK','0.35') or 0.35)
SEGMENT_MIN=int(os.environ.get('B_SEGMENT_MIN','3') or 3)
SEGMENT_STEP=float(os.environ.get('B_SEGMENT_STEP','200') or 200.)
SEGMENT_LIMIT=float(os.environ.get('B_SEGMENT_LIMIT','900') or 900.)
SEGMENT_ON=os.environ.get('B_SEGMENT_BIAS','1')=='1'
# 配方强度可调：0.4.2 是 lr .003 / 12 ep，0.4.8 收到 lr .0005 / 4 ep。
# 哪个更好取决于"强拟合压低段内 RMSE"与"强拟合把某段打穿"的权衡，
# 需要在容器里按逐段 RMSE 实测。默认值保持 0.4.8 的行为不变。
NET_LR=float(os.environ.get('B_NET_LR','0.0005') or 0.0005)
NET_EPOCHS=int(float(os.environ.get('B_NET_EPOCHS','4') or 4))
# --- 0.4.9 experiment: re-initialised ensemble as an alternative to continuation
# 0.4.2 (five re-initialised members, inverse-life weights, averaged) reached
# 428.37 on the public validation projection; the single continued network of
# 0.4.7-0.4.9 sits near 642 on the same projection and the lr/epoch sweep could
# not close the gap. This switch exists so the two update rules can be compared
# inside the same container, not because it is the default.
ENSEMBLE_ON=os.environ.get('B_ENSEMBLE','0')=='1'
ENSEMBLE_TAGS=tuple(int(v) for v in (os.environ.get('B_ENSEMBLE_TAGS') or '42,7,1234,99,2024').split(',') if v.strip())
ENSEMBLE_ALPHA=float(os.environ.get('B_ENSEMBLE_ALPHA','0.5') or 0.5)
# The ensemble needs its own strength: a fresh draw trained for 4 epochs at
# lr 5e-4 is still far from the optimum on every segment (0-60 goes -38.6%),
# while the same draw at 3e-3 / 12 epochs is the only arm with no negative
# segment. Keeping these separate means flipping B_ENSEMBLE never silently
# changes the continued arm's recipe.
ENSEMBLE_LR=float(os.environ.get('B_ENSEMBLE_LR','0.003') or 0.003)
ENSEMBLE_EPOCHS=int(float(os.environ.get('B_ENSEMBLE_EPOCHS','12') or 12))
PLANS={'net':dict(lr=NET_LR,epochs=NET_EPOCHS,weight=0.,balance=True,stages=True,harmonic=True)}
if ALLOW_CURVE:
    PLANS.update({
        'curve80':dict(lr=.0005,epochs=4,weight=.8,balance=False),
        'curve95':dict(lr=.0005,epochs=4,weight=.95,balance=True),
        'curve50':dict(lr=.00025,epochs=4,weight=.5,balance=True),
        'vibration95':dict(lr=.0005,epochs=4,weight=.95,balance=True,grouping='vibration',harmonic=True),
        'plain':dict(lr=.0005,epochs=4,weight=0.,balance=False),
    })


def rmse(summary):
    if isinstance(summary,dict):
        summary=summary.get('metrics',summary)
        if isinstance(summary,dict):
            value=summary.get('rmse')
            if type(value) in (int,float) and math.isfinite(value) and value>=0:
                return float(value)
    return None


def rmse_of(prediction, y):
    if len(y)==0:
        return None
    error=np.asarray(prediction,dtype=np.float64)-np.asarray(y,dtype=np.float64)
    value=float(np.sqrt(np.mean(error**2)))
    return value if math.isfinite(value) else None


def describe_plan(name):
    opt=PLANS[name]
    if not opt.get('weight'):
        note=''
        if opt.get('stages'):
            note+='，重拟合终端判定'
        if opt.get('harmonic'):
            note+='，主频校正'
        return f"{name}(纯网络续训{note})"
    detail='振动分组及主频校正' if name=='vibration95' else ''
    return f"{name}({opt['weight']:.0%}{detail})"


# ---------------------------------------------------------------------------
# Streaming new-domain detection.  The platform keeps /data/train.jsonl and
# /data/validation.jsonl cumulative and appends a labelled batch at each stage
# boundary (observed: +16/+4 rows then +108/+27 rows).  The only writable
# carrier that survives between rounds is the submitted checkpoint metadata, so
# the parent stores how many rows / which bearing groups it has already seen.
# ---------------------------------------------------------------------------
def read_seen(parent):
    seen=parent.parent.meta.get('rul_seen')
    return seen if isinstance(seen,dict) else None


_NAME_RE = re.compile(r'xjtu_(Bearing\d+_\d+)_s(\d+)')


def _bearing_info(ids):
    """Bearing name and snapshot index per row, or (None, None) for opaque ids."""
    names = []
    snaps = []
    for value in list(ids):
        match = _NAME_RE.fullmatch(str(value))
        if match is None:
            return None, None
        names.append(match.group(1))
        snaps.append(int(match.group(2)))
    return np.asarray(names), np.asarray(snaps, dtype=np.int64)


def _tail(ids, count=8):
    return [str(value) for value in list(ids)[-count:]]


def _pack_ids(ids):
    """zlib+base64 the ordered id list so the next round can diff it exactly."""
    raw="\n".join(str(value) for value in list(ids)).encode('utf-8')
    return base64.b64encode(zlib.compress(raw,9)).decode('ascii')


def _unpack_ids(value, expected):
    if not isinstance(value,str) or not isinstance(expected,int) or expected<=0:
        return None
    try:
        raw=zlib.decompress(base64.b64decode(value.encode('ascii'))).decode('utf-8')
    except (ValueError,zlib.error):
        return None
    ids=raw.split("\n") if raw else []
    return ids if len(ids)==expected else None


def _id_diff(ids, packed, expected):
    """Exact set difference against the stored id list, or None when unusable."""
    old=_unpack_ids(packed,expected)
    if old is None:
        return None
    known=set(old)
    current=[str(value) for value in list(ids)]
    if len(known)!=len(old):
        return None
    mask=np.asarray([value not in known for value in current],dtype=bool)
    if not mask.any() and len(current)!=len(old):
        return None
    return mask


def _growth_mask(ids, names, snaps, old_count, old_tail, old_max_snap, known):
    size = len(ids)
    mask = np.zeros(size, dtype=bool)
    if isinstance(old_count, int) and 0 <= old_count < size:
        if old_count == 0:
            mask[:] = True
        else:
            anchor = [str(v) for v in list(old_tail or [])]
            prefix = [str(v) for v in list(ids)[max(0, old_count - len(anchor)):old_count]]
            if anchor and prefix == anchor:
                mask[old_count:] = True
    if names is not None:
        if known:
            mask |= ~np.isin(names, list(known))
        if isinstance(old_max_snap, dict):
            for bearing, last in old_max_snap.items():
                if str(bearing) in known:
                    mask |= (names == str(bearing)) & (snaps > int(last))
    return mask


def detect_new_rows(seen, tr, val):
    """Find the labelled rows appended since the parent checkpoint was written.

    The primary path is an exact set difference against the id list stored in the
    parent metadata, so it also works for opaque ids, reordered files and for a
    rejected candidate whose parent checkpoint was never updated.  The older
    tail/snapshot heuristics only remain as a fallback for checkpoints written by
    the previous build.
    """
    out=dict(new_train=np.zeros(len(tr['y']),dtype=bool),
             new_val=np.zeros(len(val['y']),dtype=bool),groups=[],method='none',
             bootstrap=False)
    if not isinstance(seen,dict):
        # 官方父基线没有指纹，对它而言这批标注全部未见过。
        # 早先这里返回全 False，后果有两层：
        #   1) fit_segment_bias 永远拿到空集，skipped='too_few_train_rows'，
        #      分段偏移整条链路失效（2026-11-29 容器实测确认）；
        #   2) seen 只在"提交候选"时写进 checkpoint，只要首轮候选没被采纳，
        #      父永远没有指纹，于是永远走这条分支 —— 分段偏移再也没有机会生效。
        # 改成按全量标注 bootstrap：父模型确实没在隐藏域上训练过，
        # shrink 0.35 + 桶内 3 行下限 + BIAS_HOLDOUT 已经足够保守。
        out['new_train'][:]=True
        out['new_val'][:]=True
        names,_=_bearing_info(tr['ids'])
        out['groups']=sorted(set(str(g) for g in np.unique(names))) if names is not None else []
        out['method']='bootstrap'
        out['bootstrap']=True
        return out
    known=set(str(g) for g in (seen.get('groups') or []))
    tr_mask=_id_diff(tr['ids'],seen.get('ids_train'),seen.get('n_train'))
    val_mask=_id_diff(val['ids'],seen.get('ids_val'),seen.get('n_val'))
    if (tr_mask is not None and tr_mask.sum()>max(64,.5*len(tr['y']))) or \
       (val_mask is not None and val_mask.sum()>max(64,.5*len(val['y']))):
        tr_mask=val_mask=None
    method='ids' if (tr_mask is not None and val_mask is not None) else 'none'
    if tr_mask is None or val_mask is None:
        tr_names,tr_snaps=_bearing_info(tr['ids'])
        val_names,val_snaps=_bearing_info(val['ids'])
        fall_tr=_growth_mask(list(tr['ids']),tr_names,tr_snaps,seen.get('n_train'),
                             seen.get('tail_train'),seen.get('max_snap'),known)
        fall_val=_growth_mask(list(val['ids']),val_names,val_snaps,seen.get('n_val'),
                              seen.get('tail_val'),seen.get('max_snap'),known)
        tr_mask=fall_tr if tr_mask is None else tr_mask
        val_mask=fall_val if val_mask is None else val_mask
        method='mixed' if method=='ids' else 'heuristic'
    out.update(new_train=tr_mask,new_val=val_mask,method=method)
    fresh=set()
    tr_names,_=_bearing_info(tr['ids'])
    val_names,_=_bearing_info(val['ids'])
    if tr_names is not None and tr_mask.any():
        fresh |= set(str(g) for g in np.unique(tr_names[tr_mask]))
    if val_names is not None and val_mask.any():
        fresh |= set(str(g) for g in np.unique(val_names[val_mask]))
    out['groups']=sorted(fresh-known)
    return out


def _bearing_state(ids):
    names,snaps=_bearing_info(ids)
    if names is None:
        return {},{}
    counts={}
    maximum={}
    for name,snap in zip(names,snaps):
        key=str(name)
        counts[key]=counts.get(key,0)+1
        maximum[key]=max(maximum.get(key,-1),int(snap))
    return counts,maximum


def seen_record(tr, val, stage=None):
    """Compact fingerprint of every row this artifact has been trained/measured on."""
    tr_counts,tr_max=_bearing_state(tr['ids'])
    val_counts,val_max=_bearing_state(val['ids'])
    counts=dict(tr_counts)
    for key,value in val_counts.items():
        counts[key]=counts.get(key,0)+value
    maximum=dict(tr_max)
    for key,value in val_max.items():
        maximum[key]=max(maximum.get(key,-1),value)
    return dict(n_train=int(len(tr['y'])),n_val=int(len(val['y'])),
                tail_train=_tail(tr['ids']),tail_val=_tail(val['ids']),
                counts=counts,max_snap=maximum,groups=sorted(counts),
                ids_train=_pack_ids(tr['ids']),ids_val=_pack_ids(val['ids']),
                stage=str(stage or ''))


def fit_domain_bias(candidate, tr, new_rows, old_bias):
    """Robust level correction fitted on the freshly delivered *training* rows only.

    The new validation rows are deliberately excluded: they are the only rows on
    which promotion is measured, so fitting the correction on their labels would
    leak the acceptance set into the submitted artifact.
    """
    old_bias=float(old_bias or 0.)
    use=new_rows['new_train']
    count=int(use.sum())
    info=dict(train_rows=count,validation_rows=int(new_rows['new_val'].sum()),
              old_bias=round(old_bias,2),applied=round(old_bias,2))
    if count<(BIAS_MIN if BIAS_MIN>0 else (3 if BIAS_HOLDOUT else 6)):
        info['skipped']='too_few_train_rows'
        return old_bias,info
    x=tr['x'][use]
    y=tr['y'][use]
    prediction=predict_values(candidate,x)
    # The prediction already carries the old bias, so `delta` is the *remaining*
    # residual: update the absolute bias additively instead of mixing it with the
    # old level (old_bias + weight*delta is the half-step towards the new level).
    delta=float(np.median(y-prediction))
    denom=BIAS_DENOM if BIAS_DENOM>0. else 15.
    lam=min(.85,count/(count+denom))
    bias=float(np.clip(old_bias+BIAS_GAIN*lam*delta,-900.,900.))
    if abs(delta)<25.:
        bias=old_bias
    info.update(delta=round(delta,2),weight=round(lam,3),applied=round(bias,2),
                denom=round(denom,2),holdout=bool(BIAS_HOLDOUT))
    return bias,info


def fit_segment_bias(candidate, tr, new_rows, old_segment):
    """Per-RUL-bucket absolute level offsets, fitted on the *new training* rows.

    Bucketing always uses the uncorrected prediction, so applying the correction
    can never move a row into another bucket. The residual is measured against the
    already-corrected `p_old`, so the update is incremental and the accumulated
    offset is what gets persisted.

    Buckets with fewer than SEGMENT_MIN fresh training snapshots keep their old
    offset instead of being re-estimated from one or two noisy rows.
    """
    edges=list(SEGMENT_EDGES)
    if old_segment is None:
        offsets=[0.]*(len(edges)+1)
        inherited=False
    else:
        old_edges,old_offsets=old_segment
        offsets=list(old_offsets)
        inherited=True
        if [round(v,6) for v in old_edges]!=[round(v,6) for v in edges]:
            # A foreign edge layout cannot be merged bucket-by-bucket; restart from
            # zero rather than silently mixing two parameterisations.
            offsets=[0.]*(len(edges)+1)
            inherited=False
    info=dict(train_rows=int(new_rows['new_train'].sum()),inherited=inherited,
              shrink=SEGMENT_SHRINK,min_rows=SEGMENT_MIN,edges=edges,
              buckets={},before=[round(v,2) for v in offsets])
    use=new_rows['new_train']
    if int(use.sum())<SEGMENT_MIN:
        info['skipped']='too_few_train_rows'
        info['after']=[round(v,2) for v in offsets]
        return offsets,info
    x=tr['x'][use]
    y=tr['y'][use]
    raw=candidate.predict(x)                 # uncorrected: defines the bucket
    corrected=predict_values(candidate,x)    # old offsets already applied
    index=bucket_of(raw,edges)
    for bucket in range(len(offsets)):
        use_bucket=index==bucket
        count=int(use_bucket.sum())
        entry=dict(n=count,old=round(float(offsets[bucket]),2))
        if count<SEGMENT_MIN:
            entry['skipped']='bucket_too_small'
            entry['new']=entry['old']
            info['buckets'][str(bucket)]=entry
            continue
        delta=float(np.median(y[use_bucket]-corrected[use_bucket]))
        step=SEGMENT_SHRINK*float(np.clip(delta,-SEGMENT_STEP,SEGMENT_STEP))
        value=float(np.clip(offsets[bucket]+step,-SEGMENT_LIMIT,SEGMENT_LIMIT))
        entry.update(delta=round(delta,2),step=round(step,2),new=round(value,2))
        offsets[bucket]=value
        info['buckets'][str(bucket)]=entry
    info['after']=[round(v,2) for v in offsets]
    return offsets,info


def segment_meta(offsets):
    """The persisted, versioned form of a segment correction."""
    return dict(version=1,edges=[float(v) for v in SEGMENT_EDGES],
                offsets=[round(float(v),4) for v in offsets])


# ---------------------------------------------------------------------------
# Guard / acceptance
# ---------------------------------------------------------------------------
def group_guard(val, parent_prediction, candidate_prediction):
    names=grouped_ids(val)
    if names is None or len(np.unique(names))<2:
        # The guard cannot compare per-bearing gains when the projection has a
        # single bearing: stay inactive but do not block adoption (the pooled
        # rule still applies).
        return dict(active=False,passed=True)
    gains=[]
    by_bearing={}
    for name in np.unique(names):
        mask=names==name
        before=metrics(parent_prediction[mask],val['y'][mask])['rmse']
        after=metrics(candidate_prediction[mask],val['y'][mask])['rmse']
        gain=(before-after)/max(before,1e-9)
        gains.append(gain)
        by_bearing[str(name)]=dict(n=int(mask.sum()),before=float(before),after=float(after),
                                   gain=round(float(gain),4))
    passed=bool(float(np.median(gains))>=.02 and min(gains)>=0.)
    return dict(active=True,passed=passed,gains=[round(float(g),4) for g in gains],
                median_gain=round(float(np.median(gains)),4),worst_gain=round(float(min(gains)),4),
                bearings=by_bearing)


def adoption_decision(val, new_rows, names, parent_prediction, candidate_prediction, guard, before, after):
    y=val['y']
    fresh=new_rows['new_val']
    fresh_count=int(fresh.sum())
    info=dict(new_rows=fresh_count,parent_rmse=before,candidate_rmse=after,rule=None,adopt=False)
    if after is None or not before:
        return info
    pooled_gain=(before-after)/max(before,1e-9)
    info['pooled_gain']=round(float(pooled_gain),4)
    if fresh_count>=3:
        domain_before=rmse_of(parent_prediction[fresh],y[fresh])
        domain_after=rmse_of(candidate_prediction[fresh],y[fresh])
        old=~fresh
        old_before=rmse_of(parent_prediction[old],y[old])
        old_after=rmse_of(candidate_prediction[old],y[old])
        domain_gain=(domain_before-domain_after)/max(domain_before or 1e-9,1e-9)
        old_gain=(old_before-old_after)/max(old_before or 1e-9,1e-9) if old_before else None
        old_groups={}
        if names is not None and old.any():
            for name in np.unique(names[old]):
                use=old & (names==name)
                old_rmse=metrics(parent_prediction[use],y[use])['rmse']
                new_rmse=metrics(candidate_prediction[use],y[use])['rmse']
                old_groups[str(name)]=dict(n=int(use.sum()),before=round(float(old_rmse),2),
                                           after=round(float(new_rmse),2),
                                           gain=round(float((old_rmse-new_rmse)/max(old_rmse,1e-9)),4))
        old_median=None
        old_worst=None
        median_groups={}
        worst_groups={}
        if old_groups:
            all_gains=[entry['gain'] for entry in old_groups.values()]
            # a per-bearing median or worst-case floor is only meaningful for groups
            # with enough rows; groups of a handful of rows add noise, not signal.
            # The aggregate old-domain regression is still bounded by old_gain and
            # the after<=before*1.12 ceiling below.
            median_groups={name:entry['gain'] for name,entry in old_groups.items()
                           if entry['n']>=16}
            worst_groups={name:entry['gain'] for name,entry in old_groups.items()
                          if entry['n']>=8}
            gains=list(median_groups.values()) or all_gains
            old_median=float(np.median(gains))
            if worst_groups:
                old_worst=float(min(worst_groups.values()))
        threshold=.05 if fresh_count<8 else .03
        ok=True
        # Each per-bearing floor is checked only when it is actually available:
        # a projection whose old-domain groups are all smaller than the sample
        # floor has no worst-case estimate yet, and comparing None with a float
        # used to crash the round (crash = the whole evaluation is interrupted).
        if old_median is not None:
            ok = ok and old_median>=OLD_MEDIAN_FLOOR
        if old_worst is not None:
            ok = ok and old_worst>=OLD_WORST_FLOOR
        if old_gain is not None:
            ok = ok and old_gain>=OLD_GAIN_FLOOR
        info.update(rule='new_domain',domain_before=round(float(domain_before),2),
                    domain_after=round(float(domain_after),2),domain_gain=round(float(domain_gain),4),
                    old_before=round(float(old_before),2) if old_before is not None else None,
                    old_after=round(float(old_after),2) if old_after is not None else None,
                    old_gain=round(float(old_gain),4) if old_gain is not None else None,
                    old_median_gain=round(old_median,4) if old_median is not None else None,
                    old_worst_gain=round(old_worst,4) if old_worst is not None else None,
                    old_median_groups=median_groups,
                    old_worst_groups=worst_groups,
                    old_groups=old_groups,threshold=threshold)
        info['adopt']=bool(ok and domain_gain>=threshold and after<=before*(1.+AFTER_CEIL))
    else:
        info['rule']='pooled'
        info['adopt']=bool(guard.get('passed') and pooled_gain>=.002 and after<=before)
    return info


def effective_options(name, history, parent_id, hashes):
    options = dict(PLANS[name])
    if DISTILL > 0. and name == 'net':
        options['distill'] = DISTILL
        options['distill_lo'] = float(os.environ.get('B_DISTILL_LO','250') or 250)
        options['distill_scale'] = float(os.environ.get('B_DISTILL_SCALE','250') or 250)
    if SHRINK > 0. and name == 'net':
        options['shrink'] = SHRINK
    if name == 'net':
        if EPOCHS > 0:
            options['epochs'] = EPOCHS
        if SELECT in ('pooled', 'macro', 'worst'):
            options['select'] = SELECT
    if options.get('weight',0.):
        for record in reversed(history):
            cfg = record.get('configuration') or {}
            if record.get('selected_artifact_id') != parent_id or not cfg.get('adopt'):
                continue
            if cfg.get('plan') == name and cfg.get('hashes') == hashes:
                old, new = rmse({'rmse':cfg.get('parent_rmse')}), rmse({'rmse':cfg.get('host_candidate_rmse')})
                if old and new is not None and 0 <= (old-new)/old < .002:
                    options['epochs'] = 1
            break
    return options


def resource_record(receipt, train_count, validation_count):
    usage = receipt.response.get('usage') if isinstance(receipt.response, dict) else None
    selected = {}
    if isinstance(usage,dict):
        for key in ('prompt_tokens','completion_tokens','total_tokens'):
            value = usage.get(key)
            if type(value) is int and value >= 0:
                selected[key] = value
    return dict(training_rows=train_count,validation_rows=validation_count,model_calls=1,
                host_reported_tokens=selected)


def available_plans(history, parent_id, hashes, options):
    attempts = {p:0 for p in options}
    scored = set()
    for rec in history:
        cfg = rec.get('configuration') or {}
        name = cfg.get('plan')
        if name in attempts and cfg.get('parent') == parent_id and cfg.get('hashes') == hashes:
            attempts[name] += 1
            if rmse({'rmse':cfg.get('host_candidate_rmse')}) is not None:
                scored.add(name)
    choices = [p for p in options if not attempts[p]]
    if not choices:
        choices = [p for p in options if p not in scored and attempts[p]<2]
    return choices


def recent_small_gains(history, parent_id, hashes):
    gains = []
    for rec in reversed(history):
        cfg = rec.get('configuration') or {}
        if rec.get('selected_artifact_id')!=parent_id or cfg.get('hashes')!=hashes:
            break
        if cfg.get('plan')=='hold':
            continue
        old = rmse({'rmse':cfg.get('parent_rmse')})
        new = rmse({'rmse':cfg.get('host_candidate_rmse')})
        if not old or new is None:
            break
        gains.append(max(0.,(old-new)/old) if cfg.get('adopt') else 0.)
        parent_id=cfg.get('parent')
        if len(gains)==2:
            return max(gains)<.002
    return False


def _sw_init(name, config):
    """《实验记录规范》：每轮训练落一个 SwanLab offline run。"""
    try:
        import swanlab
        log_dir = str(Path(os.environ.get('CONTEST_WORK', '/workspace')) / 'swanlab-logs')
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        swanlab.init(mode='offline', project='zhixun-b', name=name, log_dir=log_dir, config=config)
        return True
    except Exception:
        return False


def _sw_log(payload):
    try:
        import swanlab
        swanlab.log(payload)
    except Exception:
        pass


def _sw_finish():
    try:
        import swanlab
        swanlab.finish()
    except Exception:
        pass


def duplicate_rejection(history, parent_id, parent_digest, hashes, plan):
    """True when this exact (parent checkpoint, data snapshot, plan) candidate
    has already been fully scored and rejected in an earlier round.

    The stage boundary only adds data once, but a rejected candidate is not
    deployed, so the parent keeps its stale `rul_seen`: the next round would
    detect the same "new" rows again and retrain the exact same candidate. Skip
    that wasted work; re-evaluate as soon as the parent or the data changes.
    """
    for record in reversed(history):
        cfg = record.get('configuration') or {}
        if cfg.get('plan') != plan:
            continue
        if cfg.get('parent') != parent_id or cfg.get('parent_digest') != parent_digest:
            continue
        if cfg.get('hashes') != hashes or cfg.get('adopt') is not False:
            continue
        if type(cfg.get('parent_rmse')) not in (int, float):
            continue
        if type(cfg.get('host_candidate_rmse')) not in (int, float):
            continue
        return True
    return False


def train(rnd):
    if rnd.dataset_key!='B' or rnd.task['task']!='regression':
        raise ValueError('Expected B bearing RUL')
    # The mounted parent may itself be an adopted ensemble; loading only
    # member 0 here would make our own parent evidence disagree with what the
    # host measured on the same artifact.
    parent=load_predictor(rnd.parent.path('checkpoint.npz'),rnd.parent.path)
    paths=parent.parent.meta['paths']
    encode = vectorizer(paths)
    tr=read_dataset(rnd.data.train_path,'regression',expected_paths=paths,encode_inputs=encode)
    val=read_dataset(rnd.data.validation_path,'regression',expected_paths=paths,encode_inputs=encode)
    history=rnd.history()
    hashes={'train':tr['sha256'],'validation':val['sha256']}
    validation_parent = predict_values(parent,val['x'])
    evidence = dict(train=metrics(predict_values(parent,tr['x']),tr['y']),
                    validation=metrics(validation_parent,val['y']))
    evidence['parent_bias']=round(float(bias_of(parent)),2)
    train_ref=evidence['train']['rmse']
    evidence['rmse_ratio']=evidence['validation']['rmse']/max(train_ref,1e-9)
    groups = grouped_ids(tr)
    count = len(np.unique(groups)) if groups is not None else 0
    anchor = sparse_anchor(parent,tr['y'],groups,count)
    seen = read_seen(parent)
    new_rows = detect_new_rows(seen,tr,val)
    new_count = int(new_rows['new_train'].sum()+new_rows['new_val'].sum())
    first_round = not history
    data_grew = bool(first_round or seen is None or new_count>0)
    if ALLOW_CURVE and data_grew:
        ordered=[p for p in PLANS if p!='net']+['net']
        options=available_plans(history,rnd.parent.artifact_id,hashes,{p:PLANS[p] for p in ordered}) or ['hold']
    else:
        options=['net'] if 'net' in PLANS else [p for p in PLANS]
    choices = list(options) if data_grew else ['hold']
    deduplicated = False
    if not choices or evidence['validation']['rmse']==0:
        choices=['hold']
    else:
        deduplicated = bool(
            len(choices)==1 and choices[0] in PLANS and history
            and duplicate_rejection(history, rnd.parent.artifact_id,
                                    rnd.parent.checkpoint_sha256, hashes, choices[0]))
        if deduplicated:
            choices=['hold']
        elif recent_small_gains(history,rnd.parent.artifact_id,hashes):
            choices.append('hold')
    host_parent_score=rmse(rnd.frame.get('current_validation'))
    ancestor=None
    if host_parent_score is not None and math.isclose(host_parent_score,evidence['validation']['rmse'],rel_tol=1e-6,abs_tol=1e-6):
        ancestor=evaluate_ancestor(rnd,history,val,validation_parent,evidence['validation']['rmse'])
    rollback_available=ancestor is not None and ancestor['eligible']
    if rollback_available:
        choices.append('rollback')
    evidence['feature_shift'] = feature_shift(tr, val)
    previous = []
    for rec in history[-3:]:
        cfg = rec.get('configuration') or {}
        if cfg.get('plan'):
            old,new=cfg.get('parent_rmse'),cfg.get('host_candidate_rmse')
            gain=f'{old-new:+.1f}' if type(old) in (int,float) and type(new) in (int,float) else ''
            previous.append(str(cfg['plan']) + ('已回滚' if cfg.get('rollback_selected') else '采用' if cfg.get('adopt') else '未采用') + gain)
    notes = '、'.join(previous) or '首轮'
    bias = evidence['validation']['bias']
    direction = '高估' if bias > 0 else '低估' if bias < 0 else '偏差'
    metrics_text = f"训/验RMSE {train_ref:.0f}/{evidence['validation']['rmse']:.0f}，验证平均{direction}{abs(bias):.0f}分钟。"
    descriptions = []
    for plan in choices:
        if plan == 'rollback':
            descriptions.append(f"rollback 回到前次模型，同批验证RMSE {ancestor['restored_rmse']:.1f}，零步")
        elif plan == 'hold':
            descriptions.append('hold(零步)')
        else:
            descriptions.append(describe_plan(plan))
    drift = evidence['feature_shift'][0]
    coverage = f'{count}根训练轴承' if count else '匿名训练集'
    if new_rows.get('bootstrap'):
        new_note = (f"首轮无父指纹，按全量标注 bootstrap（训{int(new_rows['new_train'].sum())}行/"
                    f"验{int(new_rows['new_val'].sum())}行）。")
    elif new_count:
        new_note = (f"本阶段新增标注训练{int(new_rows['new_train'].sum())}行/验证{int(new_rows['new_val'].sum())}行，"
                    f"新轴承组{'、'.join(new_rows['groups']) or '无'}。")
    else:
        new_note = '本阶段无新增标注行。'
    prompt = (f'B轴承续训，降低分阶段隐藏误差、兼顾旧轴承。{coverage}。{metrics_text}'
              + new_note
              + f"振动漂移 {drift['feature']} {drift['median_shift_in_train_widths']:+g}。历史：{notes}。"
              + '候选：' + '、'.join(descriptions)
              + '。JSON仅含plan（单个英文候选名）、hypothesis（20字内说明本轮依据）。')
    numbered=rnd.max_output_tokens<=48
    if numbered:
        prompt,reasons=decision_menu(choices,PLANS,evidence,count,notes,anchor is not None,ancestor)
    if rollback_available:
        prompt+=' 只有通过逐根检验并优于旧模型的新候选才会上线。'
    receipt=rnd.model([{'role':'user','content':prompt}],temperature=0,max_tokens=min(96,rnd.max_output_tokens))
    try:
        reply=json.loads(receipt.text)
    except (ValueError,TypeError):
        reply=None
    if numbered:
        reply=decode(reply,choices,reasons)
    valid=isinstance(reply,dict) and reply.get('plan') in choices and isinstance(reply.get('hypothesis'),str) and reply['hypothesis'].strip()
    name=reply['plan'] if valid else choices[0]
    hypothesis=reply['hypothesis'][:400] if valid else '按未尝试方案顺序对父网络做纯续训并在新域标注行上校准水平。'
    resources = resource_record(receipt, len(tr['y']), len(val['y']))
    if numbered:
        resources['numbered_decision']=dict(choices=choices,evidence=reasons,
            choice_index=reply['choice_index'] if valid else None,
            evidence_index=reply['evidence_index'] if valid else None)
    if ancestor is not None:
        resources['ancestor_validation']=ancestor
    if name=='rollback':
        target=ancestor['artifact_id']
        config=dict(plan=name,hashes=hashes,parent=rnd.parent.artifact_id,parent_digest=rnd.parent.checkpoint_sha256,
                    decision_call=receipt.call_id,used_fallback=False,adopt=False,rollback_selected=True,
                    restored_artifact=target,parent_rmse=ancestor['parent_rmse'],restored_rmse=ancestor['restored_rmse'],
                    trained_steps=0,resources=resources)
        rnd.finish(selected_artifact_id=target,configuration=config,hypothesis=hypothesis,
                   reason=f"当前验证集上父模型 RMSE {ancestor['parent_rmse']:.2f}，恢复的旧模型 {ancestor['restored_rmse']:.2f}。",
                   change_summary='按模型决定回到先前部署的检查点，保留其优化器状态。',seed=parent.parent.meta['seed'])
        return
    if name == 'hold':
        config = dict(plan=name,hashes=hashes,parent=rnd.parent.artifact_id,parent_metrics=evidence,
                      decision_call=receipt.call_id,used_fallback=not bool(valid),adopt=False,trained_steps=0,
                      deduplicated=deduplicated,
                      new_rows=dict(train=int(new_rows['new_train'].sum()),validation=int(new_rows['new_val'].sum()),
                                    groups=new_rows['groups']),
                      data_change=dict(method=new_rows['method'],stage=str(rnd.stage_id or ''),
                                       seen_stage=(seen or {}).get('stage') if isinstance(seen,dict) else None),
                      resources=resources)
        if deduplicated:
            reason=f'同父检查点、同数据快照的 {options[0] if options else "candidate"} 候选已在前面轮次完整评分并被拒，保持已部署模型，避免重复训练；父模型或数据变化后会重新评估。'
            summary='沿用已验证的父模型（重复候选去重）。'
        else:
            reason='本阶段没有新增标注数据，保持已部署模型，避免在旧投影上继续过拟合。'
            summary='沿用已验证的父模型。'
        rnd.finish(selected_artifact_id=rnd.parent.artifact_id,configuration=config,hypothesis=hypothesis,
                   reason=reason,change_summary=summary,seed=parent.parent.meta['seed'])
        return
    options = effective_options(name, history, rnd.parent.artifact_id, hashes)
    started = time.perf_counter()
    extra_weight=None
    bias_rows=new_rows
    if BIAS_HOLDOUT and int(new_rows['new_train'].sum())>=8:
        positions=np.flatnonzero(new_rows['new_train'])
        hold=positions[np.arange(len(positions))%max(BIAS_EVERY,2)==0]
        holdout_mask=np.zeros(len(tr['y']),dtype=bool)
        holdout_mask[hold]=True
        bias_rows=dict(new_rows)
        bias_rows['new_train']=holdout_mask
        extra_weight=np.ones(len(tr['y']))
        if NEW_WEIGHT != 1.:
            extra_weight[new_rows['new_train']]=NEW_WEIGHT
        extra_weight[hold]=0.
    if extra_weight is None and NEW_WEIGHT != 1. and new_rows['new_train'].any():
        extra_weight=np.ones(len(tr['y']))
        extra_weight[new_rows['new_train']]=NEW_WEIGHT
    if ENSEMBLE_ON:
        # Re-initialise instead of continuing: the mounted parent is already past
        # its optimum on the held-out bearings (233 train vs 681 validation), so
        # Adam restarted from a fresh draw with inverse-life weights is the
        # re-init recipe. The parent anchor is skipped on purpose -- blending 50%
        # of the parent network back in would undo the re-initialisation.
        ensemble_options = dict(options, lr=ENSEMBLE_LR, epochs=ENSEMBLE_EPOCHS, alpha=ENSEMBLE_ALPHA)
        harmonic = None
        if options.get('harmonic'):
            groups_for_harmonic = grouped_ids(tr)
            harmonic = fit_harmonics(tr, groups_for_harmonic)
        candidate, trace = fit_ensemble(parent, tr, ensemble_options,
                                        harmonic=harmonic, tags=ENSEMBLE_TAGS,
                                        row_weight=extra_weight)
    else:
        candidate,trace=continue_parent(parent,tr,val,options,extra_weight=extra_weight)
        if anchor is not None:
            candidate.parent.meta['rul_anchor_weight']=.5
            candidate=Predictor(candidate.parent,candidate.curve,candidate.stages,anchor)
            trace['initial_network_weight']=.5
    domain_bias,bias_info = fit_domain_bias(candidate,tr,bias_rows,bias_of(parent))
    candidate.parent.meta['rul_bias']=float(domain_bias)
    # 0.4.8: a per-segment vector takes precedence over the scalar when present.
    # The scalar is still written so an older reader (or a rollback to 0.4.7)
    # degrades to the global offset instead of losing the correction entirely.
    segment_info=None
    if SEGMENT_ON:
        offsets,segment_info=fit_segment_bias(candidate,tr,bias_rows,segment_bias_of(parent))
        candidate.parent.meta['rul_segment_bias']=segment_meta(offsets)
    candidate.parent.meta['rul_seen']=seen_record(tr,val,stage=rnd.stage_id)
    shrink=float(options.get('shrink',0.) or 0.)
    if shrink:
        candidate.parent.meta['rul_shrink']=shrink
    parent_prediction = predict_values(parent,val['x'])
    candidate_prediction = predict_values(candidate,val['x'])
    names = grouped_ids(val)
    guard = group_guard(val, parent_prediction, candidate_prediction)
    resources.update(candidate_fit_seconds=time.perf_counter()-started,optimizer_steps=trace['trained_steps'])
    config=dict(plan=name,hashes=hashes,parent=rnd.parent.artifact_id,parent_digest=rnd.parent.checkpoint_sha256,
                parent_metrics=evidence,decision_call=receipt.call_id,used_fallback=not bool(valid),
                options=options,nominal_epoch_limit=PLANS[name]['epochs'],resources=resources,
                validation_group_guard=guard,training=trace,auxiliary=candidate.parent.meta.get('rul_auxiliary'),
                domain_bias=bias_info,segment_bias=segment_info,
                new_rows=dict(train=int(new_rows['new_train'].sum()),
                                                    validation=int(new_rows['new_val'].sum()),
                                                    groups=new_rows['groups']),
                data_change=dict(method=new_rows['method'],stage=str(rnd.stage_id or ''),
                                 seen_stage=(seen or {}).get('stage') if isinstance(seen,dict) else None),
                ensemble=dict(on=ENSEMBLE_ON,tags=[int(t) for t in ENSEMBLE_TAGS],
                              alpha=ENSEMBLE_ALPHA) if ENSEMBLE_ON else None)
    shared=dict(hypothesis=hypothesis,seed=candidate.parent.meta['seed'],
                change_summary=(f'父网络重初始化后 {trace.get("members",1)} 个种子加权重训并平均；采用 {name} 方案。'
                                if trace.get('scheme')=='reinit_weighted_ensemble'
                                else f'父网络延续 Adam 续训，选择第 {trace["selected_epoch"]} 个 epoch；采用 {name} 方案。'))
    with tempfile.TemporaryDirectory(dir=Path(os.environ.get('CONTEST_WORK','/workspace'))) as tmp:
        dest=Path(tmp)
        checkpoints=candidate.save(dest)
        reloaded=load_predictor(dest/'checkpoint.npz')
        reloaded_prediction=predict_values(reloaded,val['x'])
        difference=float(np.max(np.abs(reloaded_prediction-candidate_prediction)))
        reload_ok=bool(difference<=1e-6)
        config['reload_check']=dict(passed=reload_ok,max_abs_diff=round(difference,8))
        if not reload_ok:
            rnd.finish(selected_artifact_id=rnd.parent.artifact_id,configuration=config,
                       reason='候选磁盘重载后的预测与本地评分不一致，保持父模型。',
                       change_summary='候选未部署：重载校验失败。',**shared)
            return
        result=rnd.submit_candidate(dest,checkpoint_paths=checkpoints,code_paths=[],
                     predict_argv=['python3','/app/harness.py','predict'],configuration=config,**shared)
        before=rmse(rnd.frame.get('current_validation'))
        if before is None:
            before=evidence['validation']['rmse']
        after=rmse(result.get('summary'))
        selection=adoption_decision(val,new_rows,names,parent_prediction,candidate_prediction,guard,before,after)
        adopt=selection['adopt']
        selected=result['artifact_id'] if adopt else rnd.parent.artifact_id
        decision='采用候选' if adopt else '保留父模型'
        if rollback_available and after is not None and (not adopt or ancestor['restored_rmse']<=after):
            selected=ancestor['artifact_id']
            config.update(rollback_selected=True,restored_artifact=selected,restored_rmse=ancestor['restored_rmse'],
                          candidate_passed_parent=adopt)
            adopt=False
            decision=f"恢复旧模型（当前验证 RMSE {ancestor['restored_rmse']:.4f}）"
            shared['change_summary']='已按所选方案完成续训，比较同批验证结果后恢复此前部署的完整模型与优化器状态。'
        config.update(parent_rmse=before,host_candidate_rmse=after,adopt=adopt,selection=selection)
        if not adopt:
            decision+='，候选未通过逐根/新域改善条件'
        config['swanlab_enabled']=_sw_init(f"B-round-{rnd.round_index}",config)
        if config['swanlab_enabled']:
            _sw_log({'parent/rmse':before,
                     'candidate/rmse':after if after is not None else float('nan'),
                     'domain/bias':domain_bias,
                     'adopted':1.0 if adopt else 0.0})
        _sw_finish()
        rnd.finish(selected_artifact_id=selected,configuration=config,
                   reason=f'父模型 RMSE {before:.4f}，候选 {after}，{decision}。',**shared)


@lru_cache(maxsize=1)
def load_model(model_dir):
    # load_predictor transparently rebuilds an averaged ensemble when the
    # artifact carries memberN.npz next to checkpoint.npz, and behaves exactly
    # like Predictor.load otherwise.
    model=load_predictor(Path(model_dir)/'checkpoint.npz')
    return (ensemble_snapshot(model),vectorizer(model.parent.meta['paths']),
            bias_of(model),segment_bias_of(model))


def predict(sample,model_dir):
    if sample.task!='regression' or sample.dataset_key not in (None,'B'):
        raise ValueError('Expected a B regression request')
    fitted,encode,bias,segment=load_model(model_dir)
    values=encode(sample.inputs)
    # One output path for batch scoring, reload checks, rollback and the online
    # single-sample handler: bucket by the uncorrected prediction, add that
    # bucket's absolute offset, clamp at zero.
    return {'value':float(apply_correction(fitted(values),bias,segment))}
