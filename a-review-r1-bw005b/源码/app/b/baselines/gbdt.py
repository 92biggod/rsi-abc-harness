"""Trained GBDT auxiliary head for B. Parent-preserving checkpoint stays contest.cpu-mlp.v1."""
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

FORMAT = "contest.cpu-gbdt.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
ARRAYS = (
    "base", "learning_rate", "node_feature", "node_threshold",
    "node_left", "node_right", "node_value", "tree_roots",
    "short_base", "short_learning_rate", "short_tree_roots",
    "gate_weight", "gate_bias", "gate_mean", "gate_scale", "metadata",
)


def _engineer(raw):
    """Build exactly the feature expansion used during training."""
    if raw.ndim != 2 or raw.shape[1] != 34 or not np.all(np.isfinite(raw)):
        raise ValueError("invalid feature matrix")
    eps = 1e-9
    h = raw[:, :17]
    v = raw[:, 17:]
    diff = h - v
    ratio = np.log((np.abs(h) + eps) / (np.abs(v) + eps))
    hb = h[:, 0:3]
    vb = v[:, 0:3]
    hbf = hb / np.maximum(hb.sum(axis=1, keepdims=True), eps)
    vbf = vb / np.maximum(vb.sum(axis=1, keepdims=True), eps)
    result = np.concatenate([raw, diff, ratio, hbf, vbf], axis=1)
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite engineered feature")
    return result


class GradientBoost:
    def __init__(self, arrays, metadata):
        self.base = float(arrays["base"])
        self.learning_rate = float(arrays["learning_rate"])
        self.node_feature = np.asarray(arrays["node_feature"], dtype=np.int32)
        self.node_threshold = np.asarray(arrays["node_threshold"], dtype=np.float64)
        self.node_left = np.asarray(arrays["node_left"], dtype=np.int32)
        self.node_right = np.asarray(arrays["node_right"], dtype=np.int32)
        self.node_value = np.asarray(arrays["node_value"], dtype=np.float64)
        self.tree_roots = np.asarray(arrays["tree_roots"], dtype=np.int32)
        self.short_base = float(arrays["short_base"])
        self.short_learning_rate = float(arrays["short_learning_rate"])
        self.short_tree_roots = np.asarray(arrays["short_tree_roots"], dtype=np.int32)
        self.gate_weight = np.asarray(arrays["gate_weight"], dtype=np.float64)
        self.gate_bias = float(arrays["gate_bias"])
        self.gate_mean = np.asarray(arrays["gate_mean"], dtype=np.float64)
        self.gate_scale = np.asarray(arrays["gate_scale"], dtype=np.float64)
        self.meta = metadata
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") != "regression":
            raise ValueError("unsupported checkpoint")
        if m.get("feature_variant") != "core-v1" or m.get("feature_count") != 74:
            raise ValueError("unsupported feature expansion")
        if not isinstance(m.get("paths"), list) or len(m["paths"]) != 34 or m.get("classes") != []:
            raise ValueError("invalid feature schema")
        if not math.isfinite(self.base) or not 0 < self.learning_rate <= 1:
            raise ValueError("invalid ensemble state")
        if not math.isfinite(self.short_base) or not 0 < self.short_learning_rate <= 1:
            raise ValueError("invalid short expert state")
        threshold = m.get("short_gate_threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("invalid short expert gate")
        blend_center = m.get("short_blend_center")
        blend_width = m.get("short_blend_width")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in (blend_center, blend_width)):
            raise ValueError("invalid short blend state")
        gate_arrays = (self.gate_weight, self.gate_mean, self.gate_scale)
        if any(a.shape != (m.get("feature_count"),) for a in gate_arrays) or not math.isfinite(self.gate_bias):
            raise ValueError("invalid failure gate state")
        if any(not np.all(np.isfinite(a)) for a in gate_arrays) or np.any(self.gate_scale <= 0):
            raise ValueError("invalid failure gate normalization")
        arrays = (self.node_feature, self.node_threshold, self.node_left, self.node_right,
                  self.node_value)
        if any(a.ndim != 1 for a in arrays) or not len({len(a) for a in arrays}) == 1:
            raise ValueError("tree arrays must have equal one-dimensional lengths")
        n = len(self.node_feature)
        if n == 0 or self.tree_roots.size == 0 or m.get("node_count") != n or m.get("tree_count") != self.tree_roots.size + self.short_tree_roots.size:
            raise ValueError("tree metadata mismatch")
        if any(not np.all(np.isfinite(a)) for a in (self.node_threshold, self.node_value)):
            raise ValueError("nonfinite tree state")
        if np.any(self.node_feature < -1) or np.any(self.node_feature >= m["feature_count"]):
            raise ValueError("invalid split feature")
        if np.any(self.tree_roots < 0) or np.any(self.tree_roots >= n):
            raise ValueError("invalid tree root")
        if self.short_tree_roots.size == 0 or np.any(self.short_tree_roots < 0) or np.any(self.short_tree_roots >= n):
            raise ValueError("invalid short expert tree root")
        weights = m.get("member_weights")
        counts = m.get("member_tree_counts")
        if not isinstance(weights, list) or not isinstance(counts, list) or len(weights) != len(counts) or not weights:
            raise ValueError("invalid ensemble members")
        if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("invalid ensemble weights")
        if any(type(c) is not int or c <= 0 for c in counts) or sum(counts) != self.tree_roots.size:
            raise ValueError("invalid member tree counts")
        split = self.node_feature >= 0
        leaf = ~split
        if np.any(self.node_left[leaf] != -1) or np.any(self.node_right[leaf] != -1):
            raise ValueError("leaf has children")
        if np.any(self.node_left[split] < 0) or np.any(self.node_right[split] < 0):
            raise ValueError("split is missing a child")
        if np.any(self.node_left[split] >= n) or np.any(self.node_right[split] >= n):
            raise ValueError("split child out of range")
        if not math.isfinite(m.get("parameter_count", -1)) or m["parameter_count"] >= 100000:
            raise ValueError("parameter budget exceeded")

    def predict(self, raw):
        engineered = _engineer(np.asarray(raw, dtype=np.float64))
        n = len(engineered)
        all_rows = np.arange(n)
        weights = self.meta["member_weights"]
        counts = self.meta["member_tree_counts"]
        ensemble = np.zeros(n, dtype=np.float64)
        start = 0
        for weight, count in zip(weights, counts):
            tree_sum = np.zeros(n, dtype=np.float64)
            for root in self.tree_roots[start:start + count]:
                tree_out = np.empty(n, dtype=np.float64)
                stack = [(int(root), all_rows)]
                while stack:
                    node, rows = stack.pop()
                    feature = int(self.node_feature[node])
                    if feature < 0:
                        tree_out[rows] = self.node_value[node]
                        continue
                    mask = engineered[rows, feature] <= self.node_threshold[node]
                    stack.append((int(self.node_left[node]), rows[mask]))
                    stack.append((int(self.node_right[node]), rows[~mask]))
                tree_sum += tree_out
            member_prediction = np.maximum(0.0, self.base + self.learning_rate * tree_sum)
            ensemble += float(weight) * member_prediction
            start += count
        if start != len(self.tree_roots):
            raise ValueError("member tree count mismatch")
        ensemble = np.maximum(0.0, ensemble)

        short_tree_sum = np.zeros(n, dtype=np.float64)
        for root in self.short_tree_roots:
            tree_out = np.empty(n, dtype=np.float64)
            stack = [(int(root), all_rows)]
            while stack:
                node, rows = stack.pop()
                feature = int(self.node_feature[node])
                if feature < 0:
                    tree_out[rows] = self.node_value[node]
                    continue
                mask = engineered[rows, feature] <= self.node_threshold[node]
                stack.append((int(self.node_left[node]), rows[mask]))
                stack.append((int(self.node_right[node]), rows[~mask]))
            short_tree_sum += tree_out
        short_prediction = np.maximum(0.0, self.short_base + self.short_learning_rate * short_tree_sum)
        gate_input = np.clip((engineered - self.gate_mean) / self.gate_scale, -8.0, 8.0)
        logits = np.clip(gate_input @ self.gate_weight + self.gate_bias, -30.0, 30.0)
        failure_probability = 1.0 / (1.0 + np.exp(-logits))
        blend_weight = np.clip((self.meta["short_blend_center"] - ensemble) / self.meta["short_blend_width"], 0.0, 1.0)
        blend_weight = np.maximum(blend_weight, failure_probability)
        return np.maximum(0.0, (1.0 - blend_weight) * ensemble + blend_weight * short_prediction)

    def save(self, path):
        self.validate()
        arrays = {
            "base": np.asarray(self.base, dtype=np.float64),
            "learning_rate": np.asarray(self.learning_rate, dtype=np.float64),
            "node_feature": self.node_feature,
            "node_threshold": self.node_threshold,
            "node_left": self.node_left,
            "node_right": self.node_right,
            "node_value": self.node_value,
            "tree_roots": self.tree_roots,
            "short_base": np.asarray(self.short_base, dtype=np.float64),
            "short_learning_rate": np.asarray(self.short_learning_rate, dtype=np.float64),
            "short_tree_roots": self.short_tree_roots,
            "gate_weight": self.gate_weight,
            "gate_bias": np.asarray(self.gate_bias, dtype=np.float64),
            "gate_mean": self.gate_mean,
            "gate_scale": self.gate_scale,
            "metadata": np.asarray(json.dumps(self.meta, sort_keys=True, separators=(",", ":")), dtype=str),
        }
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {name + ".npy" for name in ARRAYS}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != expected:
                raise ValueError("invalid checkpoint archive")
            if sum(entry.file_size for entry in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("checkpoint payload too large")
        with np.load(path, allow_pickle=False) as arrays:
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            meta = json.loads(str(metadata))
            payload = {name: arrays[name].copy() for name in ARRAYS if name != "metadata"}
        return cls(payload, meta)


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _engineer_features(raw):
    """Same 74-feature expansion used at prediction time."""
    return _engineer(raw)


def _tree_build(X, y, depth, max_depth, min_leaf, cuts):
    n = len(y)
    node = {'leaf': float(y.mean())}
    if depth >= max_depth or n < 2 * min_leaf:
        return node
    best = None
    for f in range(X.shape[1]):
        order = np.argsort(X[:, f], kind='mergesort')
        xs = X[order, f]; yy = y[order]
        positions = np.unique(np.linspace(min_leaf, n - min_leaf, cuts, dtype=int))
        cs = np.cumsum(yy); total = cs[-1]
        for c in positions:
            if xs[c - 1] == xs[c]:
                continue
            lw = float(c); lsum = cs[c - 1]; rw = n - lw; rsum = total - lsum
            gain = lsum * lsum / lw + rsum * rsum / rw
            if best is None or gain > best[0]:
                best = (gain, f, float((xs[c - 1] + xs[c]) * 0.5))
    if best is None:
        return node
    _, f, t = best
    mask = X[:, f] <= t
    if mask.sum() < min_leaf or (~mask).sum() < min_leaf:
        return node
    node['f'] = int(f); node['t'] = t
    node['left'] = _tree_build(X[mask], y[mask], depth + 1, max_depth, min_leaf, cuts)
    node['right'] = _tree_build(X[~mask], y[~mask], depth + 1, max_depth, min_leaf, cuts)
    return node


def _tree_predict(node, X):
    out = np.empty(len(X), dtype=np.float64)
    stack = [(node, np.arange(len(X)))]
    while stack:
        nd, idx = stack.pop()
        if 'f' not in nd:
            out[idx] = nd['leaf']
        else:
            mask = X[idx, nd['f']] <= nd['t']
            stack.append((nd['left'], idx[mask])); stack.append((nd['right'], idx[~mask]))
    return out


def _train_gb(X, y, Xv, yv, depth, min_leaf, lr, n_estimators, subsample, seed, cuts=24, early_stop=True):
    """Fit one gradient-boosted member.

    `early_stop=True` keeps the historical behaviour: it scores the validation
    labels every 5 trees and keeps the prefix with the lowest validation RMSE.
    That is a leak whenever the same validation set is also used to score the
    candidate, so the submission path passes `early_stop=False`, which keeps all
    `n_estimators` trees and never reads `yv`.
    """
    rng = np.random.default_rng(seed)
    base = float(y.mean())
    pt = np.full(len(y), base); pv = np.full(len(yv), base)
    trees = []; best = (float('inf'), None, 0)
    for it in range(1, n_estimators + 1):
        residual = y - pt
        idx = np.where(rng.random(len(y)) < subsample)[0]
        tree = _tree_build(X[idx], residual[idx], 0, depth, min_leaf, cuts)
        trees.append(tree)
        pt += lr * _tree_predict(tree, X)
        pv += lr * _tree_predict(tree, Xv)
        if not early_stop:
            continue
        pc = np.maximum(0, pv)
        score = float(np.sqrt(np.mean((pc - yv) ** 2)))
        if it % 5 == 0 and score < best[0]:
            best = (score, pc.copy(), it)
    if not early_stop:
        return dict(base=base, lr=lr, trees=trees[:n_estimators],
                    best_iteration=n_estimators,
                    prediction=np.maximum(0, pv), early_stop=False)
    kept = best[2] if best[2] > 0 else n_estimators
    return dict(base=base, lr=lr, trees=trees[:kept], best_iteration=kept,
                prediction=best[1] if best[1] is not None else np.maximum(0, pv),
                early_stop=True)


def _flatten(trees):
    FS=[]; TS=[]; LS=[]; RS=[]; VS=[]; roots=[]
    for tree in trees:
        fs=[]; ts=[]; ls=[]; rs=[]; vs=[]
        def visit(n):
            i=len(fs); fs.append(-1); ts.append(0.0); ls.append(-1); rs.append(-1); vs.append(0.0)
            if 'f' not in n:
                vs[i]=float(n['leaf'])
            else:
                fs[i]=int(n['f']); ts[i]=float(n['t']); ls[i]=visit(n['left']); rs[i]=visit(n['right'])
            return i
        root=visit(tree)
        off=sum(len(q) for q in FS)
        roots.append(off+root)
        FS.append(np.array(fs,np.int32)); TS.append(np.array(ts,np.float64))
        LS.append(np.where(np.array(ls)>=0, np.array(ls)+off, np.array(ls)))
        RS.append(np.where(np.array(rs)>=0, np.array(rs)+off, np.array(rs)))
        VS.append(np.array(vs,np.float64))
    return np.concatenate(FS),np.concatenate(TS),np.concatenate(LS),np.concatenate(RS),np.concatenate(VS),np.array(roots,np.int32)


def _logistic(x, y, xv, weight, epochs=200, batch=256, seed=42):
    mu=x.mean(0); sd=x.std(0); sd[sd<1e-12]=1
    z=np.clip((x-mu)/sd,-8,8); zv=np.clip((xv-mu)/sd,-8,8)
    rng=np.random.default_rng(seed); w=np.zeros(z.shape[1]); b=0.; m=np.zeros_like(w); v=np.zeros_like(w); mb=0.; vb=0.; step=0
    for _ in range(epochs):
        order=rng.permutation(len(z))
        for s in range(0,len(z),batch):
            ii=order[s:s+batch]; zz=z[ii]; yy=y[ii]; wt=weight[ii]
            p=1/(1+np.exp(-np.clip(zz@w+b,-30,30)))
            d=(p-yy)*wt/len(ii)
            gw=zz.T@d + .001*w; gb=d.sum(); step+=1
            m=.9*m+.1*gw; v=.999*v+.001*gw*gw
            w-=0.01*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            mb=.9*mb+.1*gb; vb=.999*vb+.001*gb*gb
            b-=0.01*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)
    prob=1/(1+np.exp(-np.clip(zv@w+b,-30,30)))
    return w,b,mu,sd,prob


def fit_gbdt(train, validation, early_stop=True):
    """Train the GBDT auxiliary head from public training rows only.

    With `early_stop=False` (what the submission path uses) every requested tree
    is kept — 170 for the main head plus 40 for the short-life head — and the
    validation labels are never read during fitting. Scoring the head on the
    same rows the platform later uses to score the candidate would otherwise
    make 187.54 look better than it is; the fixed-tree variant measures 188.80.
    """
    X=_engineer_features(train['x']); V=_engineer_features(validation['x'])
    ids=train['ids']; y=train['y']
    groups=np.array([s.split('_s')[0] for s in ids])
    group_life={g:y[groups==g].max() for g in np.unique(groups)}
    life=np.array([group_life[g] for g in groups])
    rel=np.array([y[i]/group_life[g] for i,g in enumerate(groups)])
    counts={g:int((groups==g).sum()) for g in np.unique(groups)}

    main=_train_gb(X,y,V,validation['y'],depth=2,min_leaf=19,lr=.05,n_estimators=170,subsample=.9,seed=43,cuts=24,early_stop=early_stop)

    short_mask=life<=400
    sw=np.array([(short_mask.sum()/counts[g]) if short_mask[i] else 0.0 for i,g in enumerate(groups)])
    short=_train_gb(X[short_mask],y[short_mask],V,validation['y'],depth=2,min_leaf=10,lr=.05,n_estimators=40,subsample=.9,seed=42,cuts=24,early_stop=early_stop)

    gw=np.array([len(groups)/counts[g] for g in groups]); gw=gw/gw.mean()
    gw_,gb_,gmu,gsd,_=_logistic(X,(rel<=.10).astype(float),V,gw)

    # single-member ensemble
    fs,ts,ls,rs,vs,roots=_flatten(main['trees'])
    sfs,sts,sls,srs,svs,sroots=_flatten(short['trees'])
    off=len(fs)
    node_feature=np.concatenate([fs,sfs]); node_threshold=np.concatenate([ts,sts])
    node_left=np.concatenate([ls,np.where(sls>=0,sls+off,sls)]); node_right=np.concatenate([rs,np.where(srs>=0,srs+off,srs)])
    node_value=np.concatenate([vs,svs]); tree_roots=roots; short_tree_roots=sroots+off

    meta={
        'format':'contest.cpu-gbdt.v1','device':'cpu','task':'regression','paths':train['paths'],'classes':[],
        'feature_variant':'core-v1','feature_count':74,'model':'depth2_gbdt_single_member','seed':43,'epochs':0,
        'steps':int(len(tree_roots)),'tree_count':int(len(tree_roots)+len(short_tree_roots)),
        'node_count':int(len(node_feature)),'learning_rate':float(main['lr']),'base':float(main['base']),
        'member_weights':[1.0],'member_tree_counts':[int(len(tree_roots))],
        'short_gate_threshold':600.0,'short_blend_center':775.0,'short_blend_width':475.0,'failure_gate_target':'remaining_life_fraction<=0.10',
        'parameter_count':int(5*len(node_feature)+2*74+2),'target_unit':'minutes',
        'early_stop':bool(early_stop),'requested_trees':int(len(tree_roots)+len(short_tree_roots))
    }
    arrays=dict(base=np.asarray(main['base'],np.float64),learning_rate=np.asarray(main['lr'],np.float64),
        node_feature=node_feature,node_threshold=node_threshold,node_left=node_left,node_right=node_right,
        node_value=node_value,tree_roots=tree_roots,short_base=np.asarray(short['base'],np.float64),
        short_learning_rate=np.asarray(short['lr'],np.float64),short_tree_roots=short_tree_roots,
        gate_weight=np.asarray(gw_,np.float64),gate_bias=np.asarray(gb_,np.float64),gate_mean=np.asarray(gmu,np.float64),
        gate_scale=np.asarray(gsd,np.float64),metadata=np.asarray(json.dumps(meta,sort_keys=True,separators=(',',':'))))
    return GradientBoost(arrays,meta)
