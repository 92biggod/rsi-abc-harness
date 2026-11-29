"""B bearing RUL submission for the contest.harness.workspace.v2 protocol."""
import json
import math
import os
from pathlib import Path
import tempfile
import time
from functools import lru_cache

from baselines.data import read_dataset
from baselines.input_vector import vectorizer
from baselines.rul import Predictor, continue_parent, grouped_ids, metrics
from baselines.anchor import sparse_anchor
from baselines.rollback import evaluate_ancestor
from baselines.compact_decision import decision_menu,decode
from baselines.monitor import feature_shift
from baselines.single import build as snapshot_predictor
import numpy as np

TASKS=['regression']
# Locally measured on the real projection (7,032 train / 1,679 validation rows,
# 9+3 bearings). The published 95% curve wins the snapshot-weighted RMSE only
# because one bearing supplies 90.2% of the validation rows; ranked per bearing
# it is 23% worse than the parent. 0.2 is the weight that improves both views.
#   weight  snapshot-RMSE  per-bearing-RMSE
#   0.00        657            470
#   0.10        620            462
#   0.20        588            462   <- chosen
#   0.50        507            491
#   0.95        452            603
PLANS={
    # Two phases in one candidate. Phase one fits log(RUL+eps); phase two returns
    # to minutes but keeps the log-scale statistics, which restarts the output
    # layer (the official parent holds it near a constant) and then fine-tunes
    # at the small learning rate. Measured on bearings the network never saw
    # (3 validation + 9 leave-one-out training bearings, ten seeds, through the
    # production continue_parent; bench/b_groupcurve.py):
    #   candidate            unseen short-life (9)   unseen long-life (3)   public slice
    #   parent (official)            287                   452            681 / 489
    #   log25                         208                   783            657 / 438
    #   logkick                       127                   646            637 / 415
    # "Long-life" is the 1,514-minute validation bearing and the two held-out
    # 2,500-minute training bearings. Against a parent that has seen them, logkick
    # wins 9 of 9 unseen short-life bearings (Bearing2_3 only 127 against 128) and
    # is 2-3 times worse on the two 2,500-minute ones (796 against 253, 420 against
    # 210); on the 1,514-minute validation bearing it is slightly better (668 / 711).
    # The public twelve bearings are the first four of each XJTU-SY condition; the
    # remaining three live 52 / 339 / 114 minutes. XJTU-SY: Wang et al., JME 2019.
    'logkick':dict(lr=.0005,epochs=8,weight=.05,balance=True,log_eps=25.,
                   restart=dict(lr=.0005,epochs=8,weight=.5)),
    # Relative-error objective: fits log(RUL+eps) so a bearing that fails early
    # is not drowned out by long-life snapshots. Leave-one-bearing-out on the
    # nine training bearings it wins 7/9 folds (mean -23.5% RMSE, worst fold
    # -57% on a 1,268-minute bearing), so it is offered as a candidate the
    # per-bearing guard can accept or reject rather than as a fixed policy.
    'log25':dict(lr=.0005,epochs=8,weight=.05,balance=True,log_eps=25.),
    'log10':dict(lr=.0005,epochs=8,weight=.05,balance=True,log_eps=10.),
    'curve20':dict(lr=.0005,epochs=8,weight=.2,balance=True),
    'vibration20':dict(lr=.0005,epochs=8,weight=.2,balance=True,grouping='vibration',harmonic=True),
    'plain':dict(lr=.0005,epochs=8,weight=0.,balance=True),
    'curve10':dict(lr=.0005,epochs=8,weight=.1,balance=True),
    'curve50':dict(lr=.00025,epochs=8,weight=.5,balance=True),
    'curve95':dict(lr=.0005,epochs=8,weight=.95,balance=True),
}


def rmse(summary):
    if isinstance(summary,dict):
        summary=summary.get('metrics',summary)
        if isinstance(summary,dict):
            value=summary.get('rmse')
            if type(value) in (int,float) and math.isfinite(value) and value>=0:
                return float(value)
    return None


def effective_options(name, history, parent_id, hashes):
    options = dict(PLANS[name])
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


def group_guard(val, groups, old_prediction, candidate):
    """Reject a candidate that buys the dominant bearing with another one's loss.

    The old activation test was `2 <= bearings <= 3`, so every projection with
    seven or more bearings -- the case this guard exists for -- skipped it and
    reported active=False, passed=True for all ten rounds.
    """
    names = grouped_ids(val)
    if names is None or groups is None or len(np.unique(groups)) < 2 or len(np.unique(names)) < 2:
        return dict(active=False, passed=True, reason='bearings not identifiable')
    new_prediction = candidate.predict(val['x'])
    gains = []
    by_bearing = {}
    for name in np.unique(names):
        mask = names == name
        before = metrics(old_prediction[mask], val['y'][mask])['rmse']
        after = metrics(new_prediction[mask], val['y'][mask])['rmse']
        gains.append((before-after)/max(before,1e-9))
        by_bearing[str(name)] = dict(n=int(mask.sum()),before=before,after=after)
    balanced_before = float(np.sqrt(np.mean([v['before']**2 for v in by_bearing.values()])))
    balanced_after = float(np.sqrt(np.mean([v['after']**2 for v in by_bearing.values()])))
    balanced_gain = (balanced_before-balanced_after)/max(balanced_before,1e-9)
    # Require a real per-bearing gain and cap how much one bearing may pay for it.
    # The published 95% curve paid -202% on one bearing for +43% on another and
    # still shipped, because the old guard never ran. 10% is the bound the
    # adopted plans respect (log25 improves every validation bearing).
    passed = balanced_gain >= .02 and min(gains) >= -.10
    return dict(active=True, passed=passed, bearings=by_bearing,
                balanced_before=balanced_before, balanced_after=balanced_after,
                balanced_gain=balanced_gain, worst_bearing_gain=min(gains))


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
    """《实验记录规范》：每轮训练落一个 SwanLab offline run（0.3.0 漏装依赖，全程零记录）。"""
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


def train(rnd):
    if rnd.dataset_key!='B' or rnd.task['task']!='regression':
        raise ValueError('Expected B bearing RUL')
    parent=Predictor.load(rnd.parent.path('checkpoint.npz'),rnd.parent.path)
    paths=parent.parent.meta['paths']
    encode = vectorizer(paths)
    tr=read_dataset(rnd.data.train_path,'regression',expected_paths=paths,encode_inputs=encode)
    val=read_dataset(rnd.data.validation_path,'regression',expected_paths=paths,encode_inputs=encode)
    history=rnd.history()
    hashes={'train':tr['sha256'],'validation':val['sha256']}
    validation_parent = parent.predict(val['x'])
    evidence = dict(train=metrics(parent.predict(tr['x']),tr['y']),
                    validation=metrics(validation_parent,val['y']))
    train_ref=evidence['train']['rmse']
    evidence['rmse_ratio']=evidence['validation']['rmse']/max(train_ref,1e-9)
    groups = grouped_ids(tr)
    count = len(np.unique(groups)) if groups is not None else 0
    anchor = sparse_anchor(parent,tr['y'],groups,count)
    options = [p for p in PLANS if p != 'vibration20']
    if count >= 7:
        options.insert(1,'vibration20')
    choices = available_plans(history,rnd.parent.artifact_id,hashes,options)
    if not choices or evidence['validation']['rmse']==0:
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
    if count >= 7:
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
                opt = PLANS[plan]
                if opt.get('restart'):
                    descriptions.append(f"{plan}(相对误差后续训分钟并重启输出层)")
                elif opt.get('log_eps'):
                    descriptions.append(f"{plan}(相对误差目标)")
                    continue
                detail = '，振动分组及主频校正' if plan == 'vibration20' else ''
                descriptions.append(f"{plan}({opt['weight']:.0%}{detail})")
        drift = evidence['feature_shift'][0]
        coverage = f'{count}根训练轴承'
        prompt = (f'B轴承续训，降低验证RMSE，兼顾步数。{coverage}。{metrics_text}'
                  + f"振动漂移 {drift['feature']} {drift['median_shift_in_train_widths']:+g}。历史：{notes}。"
                  + '候选（括号内为曲线混合权重）：' + '、'.join(descriptions)
                  + '。JSON仅含plan（单个英文候选名）、hypothesis（20字内说明本轮依据）。')
    else:
        metrics_text = (f"训练/验证RMSE {train_ref:.1f}/{evidence['validation']['rmse']:.1f}，"
                        f"验证偏差{evidence['validation']['bias']:+.1f}。")
        descriptions = []
        for plan in choices:
            if plan == 'rollback':
                descriptions.append(f"rollback 回到前次模型，同批验证RMSE {ancestor['restored_rmse']:.1f}，零步")
            elif plan == 'hold':
                descriptions.append('hold 保留父模型，本轮零训练步')
            else:
                opt = PLANS[plan]
                if opt.get('restart'):
                    descriptions.append(f"{plan} 相对误差目标后再按分钟续训并重启输出层，曲线{opt['restart']['weight']:.0%}"
                                        f" 最多{opt['epochs'] + opt['restart']['epochs']}轮")
                elif opt.get('log_eps'):
                    descriptions.append(f"{plan} 相对误差目标(拟合对数剩余寿命) 最多{opt['epochs']}轮")
                    continue
                group_note = ' 振动分组及主频修正' if plan == 'vibration20' else ''
                if not opt.get('grouping') and groups is None:
                    group_note = ' 振动分组'
                descriptions.append(f"{plan} 曲线{opt['weight']:.0%} 最多{opt['epochs']}轮{group_note}")
        drift = evidence['feature_shift'][0]
        coverage = f'{count}根训练轴承' if count else '匿名训练集'
        if 0 < count < 3:
            coverage += '，曲线退回寿命先验'
        if anchor is not None:
            coverage += '，标签稀疏，各续训方案预测与初始网络各占一半'
        prompt = ('B轴承续训，降低验证RMSE，兼顾训练步数。' + coverage + '。' + metrics_text
                  + f"振动中位数偏移较大项 {drift['feature']} {drift['median_shift_in_train_widths']:+g} 个训练分位宽。"
                  + '历史：'+notes+'。可选：'+'；'.join(descriptions)+'。仅答JSON，plan选其一，hypothesis写一句短理由。')
    numbered=rnd.max_output_tokens<=48
    if numbered:
        prompt,reasons=decision_menu(choices,PLANS,evidence,count,notes,anchor is not None,ancestor)
    if rollback_available:
        prompt+=' 已复测旧模型。选择续训时，只有通过逐根检验并优于旧模型的新候选才会上线，否则恢复旧模型。'
    receipt=rnd.model([{'role':'user','content':prompt}],temperature=0,max_tokens=min(96,rnd.max_output_tokens))
    try:
        reply=json.loads(receipt.text)
    except (ValueError,TypeError):
        reply=None
    if numbered:
        reply=decode(reply,choices,reasons)
    valid=isinstance(reply,dict) and reply.get('plan') in choices and isinstance(reply.get('hypothesis'),str) and reply['hypothesis'].strip()
    name=reply['plan'] if valid else choices[0]
    hypothesis=reply['hypothesis'][:400] if valid else '按未尝试方案顺序检验父模型续训与振动曲线组合。'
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
                      decision_call=receipt.call_id,used_fallback=not bool(valid),adopt=False,trained_steps=0,resources=resources)
        rnd.finish(selected_artifact_id=rnd.parent.artifact_id,configuration=config,hypothesis=hypothesis,
                   reason='根据模型决定与同投影实验历史保留父模型，本轮优化步数为零。',
                   change_summary='沿用已验证的父模型。',seed=parent.parent.meta['seed'])
        return
    options = effective_options(name, history, rnd.parent.artifact_id, hashes)
    started = time.perf_counter()
    candidate,trace=continue_parent(parent,tr,val,options)
    if anchor is not None:
        candidate.parent.meta['rul_anchor_weight']=.5
        candidate=Predictor(candidate.parent,candidate.curve,candidate.stages,anchor,candidate.base)
        trace['initial_network_weight']=.5
    guard = group_guard(val, groups, validation_parent, candidate)
    resources.update(candidate_fit_seconds=time.perf_counter()-started,optimizer_steps=trace['trained_steps'])
    config=dict(plan=name,hashes=hashes,parent=rnd.parent.artifact_id,parent_digest=rnd.parent.checkpoint_sha256,
                parent_metrics=evidence,decision_call=receipt.call_id,used_fallback=not bool(valid),
                options=options,nominal_epoch_limit=PLANS[name]['epochs']+(PLANS[name].get('restart') or {}).get('epochs',0),resources=resources,validation_group_guard=guard,training=trace,auxiliary=candidate.parent.meta['rul_auxiliary'])
    shared=dict(hypothesis=hypothesis,seed=candidate.parent.meta['seed'],
                change_summary=(f'父网络延续 Adam 续训，选择第 {trace["selected_epoch"]} 个 epoch'
                                +(f'（第 {trace["selected_phase"]} 阶段）' if trace.get('phases',1)>1 else '')
                                +f'；采用 {name} 方案。'))
    with tempfile.TemporaryDirectory(dir=Path(os.environ.get('CONTEST_WORK','/workspace'))) as tmp:
        dest=Path(tmp)
        checkpoints=candidate.save(dest)
        result=rnd.submit_candidate(dest,checkpoint_paths=checkpoints,code_paths=[],
                     predict_argv=['python3','/app/harness.py','predict'],configuration=config,**shared)
        before=rmse(rnd.frame.get('current_validation'))
        if before is None:
            before=evidence['validation']['rmse']
        after=rmse(result.get('summary'))
        adopt=after is not None and after<before and guard['passed']
        selected=result['artifact_id'] if adopt else rnd.parent.artifact_id
        decision='采用候选' if adopt else '保留父模型'
        if rollback_available and after is not None and (not adopt or ancestor['restored_rmse']<=after):
            selected=ancestor['artifact_id']
            config.update(rollback_selected=True,restored_artifact=selected,restored_rmse=ancestor['restored_rmse'],
                          candidate_passed_parent=adopt)
            adopt=False
            decision=f"恢复旧模型（当前验证 RMSE {ancestor['restored_rmse']:.4f}）"
            shared['change_summary']='已按所选方案完成续训，比较同批验证结果后恢复此前部署的完整模型与优化器状态。'
        config.update(parent_rmse=before,host_candidate_rmse=after,adopt=adopt)
        if not guard['passed']:
            if guard['active']:
                decision+=(f"，未通过逐根改善条件（等权 {guard['balanced_before']:.1f}→"
                           f"{guard['balanced_after']:.1f}，最差一根 {guard['worst_bearing_gain']:+.0%}）")
            else:
                decision+='，轴承不可识别，未做逐根校验'
        config['swanlab_enabled']=_sw_init(f"B-round-{rnd.round_index}",config)
        if config['swanlab_enabled']:
            _sw_log({'parent/rmse':before,
                     'candidate/rmse':after if after is not None else float('nan'),
                     'adopted':1.0 if adopt else 0.0})
        _sw_finish()
        rnd.finish(selected_artifact_id=selected,configuration=config,
                   reason=f'父模型 RMSE {before:.4f}，候选 {after}，{decision}。',**shared)


@lru_cache(maxsize=1)
def load_model(model_dir):
    model=Predictor.load(Path(model_dir)/'checkpoint.npz')
    return snapshot_predictor(model),vectorizer(model.parent.meta['paths'])


def predict(sample,model_dir):
    if sample.task!='regression' or sample.dataset_key not in (None,'B'):
        raise ValueError('Expected a B regression request')
    fitted,encode=load_model(model_dir)
    values=encode(sample.inputs)
    return {'value':fitted(values)}
