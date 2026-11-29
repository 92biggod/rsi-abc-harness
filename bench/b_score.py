#!/usr/bin/env python3
"""正式计分口径复算 + B 补丁的分数敏感性。

规则来源：平台漂移流 / 资源效率计分说明（A、B、C 各自对本包所有阶段的标准化增益取平均，
负值保留参与平均；漂移分按包截到 [0, 1] 再乘 5；资源效率 = 正的综合增益 / 成本）。

    成本 = CPU 核秒 / 3600 + GPU 秒 / 3600 + 已结算 Token / 1e6 + 已释放标签数 / 1000

已知输入：第 5 次（基线对照）与第 7 次（0.4.2）试运行回执、正式 v3 的汇总数字。
缺：官方逐阶段参考 RMSE / Macro F1、正式评测的计费标签数、逐阶段实测值。
所以这里只做两件事：(1) 用已知数字验证实现与平台一致；(2) 把 B 的包平均增益当作自变量，算敏感性。

    python3 bench/b_score.py [--json bench/b_score.json]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---- 已知输入（正式 v3，wcoee） ------------------------------------------------
FORMAL_GAIN = dict(A=0.449421, B=-0.092741, C=1.292268)   # 各包对全部阶段的标准化增益平均（未截断）
FORMAL_MIN = dict(A=0.291094, B=-0.818482, C=1.043819)    # 各包阶段最小增益（未截断）
FORMAL_OTHER = dict(recovery=3.730, stability=4.940, resource=5.000, total=23.069051)
B_STAGES = 3
FORMAL_COST = dict(cpu_core_seconds=3558.030, gpu_seconds=0.0, tokens=43952)
LABEL_SCENARIOS = dict(train_only=7699, train_and_validation=7699 + 1929)

# 回执里的数字，用来交叉核对
RECEIPTS = dict(
    trial5=dict(cpu=2082.562, tokens=12517, A=0.406823, B=720.065935, C=56.225925),
    trial7=dict(cpu=3585.148, tokens=43897, A=0.775265, B=489.166058, C=52.668797),
)

# 公开验证集逐轴承 RMSE（B-FIX.md 第一节），用来做「把轴承当阶段」的示意
PUBLIC = dict(
    parent=[242.0, 390.8, 710.8],
    v042=[613.9, 670.7, 400.7],
    v052=[194.3, 181.1, 667.6],
)


# ---- 规则实现 -----------------------------------------------------------------
def stage_gain(task, baseline, measured, reference):
    if task == 'A':
        return (measured - baseline) / (reference - baseline)
    return (baseline - measured) / (baseline - reference)


def pack_gain(gains):
    """包内算术平均，负值保留。"""
    return sum(gains) / len(gains)


def clip01(value):
    return min(1.0, max(0.0, value))


def drift_score(gains):
    """5 × Σ clip(包均值, 0, 1)。"""
    return 5.0 * sum(clip01(g) for g in gains)


def worst_score(mins):
    """(5/3) × Σ clip(包内阶段最小增益, 0, 1)。"""
    return 5.0 * sum(clip01(g) for g in mins) / 3.0


def total_score(drift, worst, recovery=FORMAL_OTHER['recovery'],
                stability=FORMAL_OTHER['stability'], resource=FORMAL_OTHER['resource']):
    """五项相加；恢复/稳定性的公式平台尚未公布，这里只做已知值的情景。"""
    return drift + worst + recovery + stability + resource



# ---- 2026-11-29 官方公告新增：恢复速度 / 稳定性 --------------------------------
def recovery_event_points(stages_after_drift, pre_drift, task):
    """Official event score: first k with A>=0.9*pre or B/C<=pre/0.9 -> 5/k."""
    for k, value in enumerate(stages_after_drift, 1):
        if task == 'A':
            recovered = value >= 0.9 * pre_drift
        else:
            recovered = value <= pre_drift / 0.9
        if recovered:
            return 5.0 / k
    return 0.0


def recovery_package(event_scores):
    """Each package: average its events; a package with no event gets 5."""
    return sum(event_scores) / len(event_scores) if event_scores else 5.0


def recovery_total(package_events):
    """package_events: list of lists (A, B, C); equal weight over three packages."""
    return sum(recovery_package(p) for p in package_events) / 3.0


def stability_batch_points(retention):
    """5 * clip(retention / 0.95)."""
    return 5.0 * clip01(retention / 0.95)


def stability_package(batch_scores):
    return sum(batch_scores) / len(batch_scores) if batch_scores else 5.0


def stability_total(package_batches):
    """package_batches: list of lists of per-batch 0..5 scores (A, B, C)."""
    return sum(stability_package(p) for p in package_batches) / 3.0


def composite_gain(gains):
    """三包等权，保留负值。"""
    return sum(gains) / 3.0


def cost(cpu_core_seconds, gpu_seconds=0.0, tokens=0, labels=0):
    return cpu_core_seconds / 3600.0 + gpu_seconds / 3600.0 + tokens / 1e6 + labels / 1000.0


def efficiency(gains, c):
    g = composite_gain(gains)
    if abs(g) <= 1e-12:
        g = 0.0
    return (g / c) if g > 0 else 0.0


def rank_points(rank, teams):
    """并列取平均名次；正收益且只有一队时得 5 分。"""
    if teams <= 1:
        return 5.0
    return float(max(1, 5 - math.floor(5 * (rank - 1) / (teams - 1))))


def subtotal(cpu, tokens, labels=0):
    return cost(cpu, 0.0, tokens, labels)


# ---- 自检 ---------------------------------------------------------------------
def self_check():
    g = [FORMAL_GAIN['A'], FORMAL_GAIN['B'], FORMAL_GAIN['C']]
    m = [FORMAL_MIN['A'], FORMAL_MIN['B'], FORMAL_MIN['C']]
    d = drift_score(g)
    w = worst_score(m)
    cg = composite_gain(g)
    other_two = (B_STAGES * FORMAL_GAIN['B'] - FORMAL_MIN['B']) / (B_STAGES - 1)
    c = cost(**FORMAL_COST)
    checks = [
        ('drift', round(d, 6), 7.247105),
        ('worst', round(w, 6), 2.151823),
        ('b_other_two_avg', round(other_two, 6), 0.270130),
        ('composite', round(cg, 9), 0.549649333),
        ('cost', round(c, 6), 1.032294),
        ('trial5_subtotal', round(subtotal(RECEIPTS['trial5']['cpu'], RECEIPTS['trial5']['tokens']), 6), 0.591006),
        ('trial7_subtotal', round(subtotal(RECEIPTS['trial7']['cpu'], RECEIPTS['trial7']['tokens']), 6), 1.039771),
        ('B_hidden_drop_pct', round(100 * (1 - RECEIPTS['trial7']['B'] / RECEIPTS['trial5']['B']), 2), 32.07),
    ]
    for name, known in (('train_only', 0.062952), ('train_and_validation', 0.051560)):
        eff = efficiency(g, c + LABEL_SCENARIOS[name] / 1000.0)
        checks.append(('eff_' + name, round(eff, 6), known))
    bad = [(n, a, b) for n, a, b in checks if abs(a - b) > 1e-6]
    return checks, bad


def sensitivity(label_scenario='train_and_validation', extra_cost=0.0):
    ref_cost = cost(**FORMAL_COST) + LABEL_SCENARIOS[label_scenario] / 1000.0
    base_cost = ref_cost + extra_cost
    a, c = FORMAL_GAIN['A'], FORMAL_GAIN['C']
    ref = efficiency([a, FORMAL_GAIN['B'], c], ref_cost)          # 0.4.2 的 B 均值，用 0.4.2 的成本
    rows = []
    for gb in [-0.30, -0.20, -0.092741, 0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.00]:
        gains = [a, gb, c]
        cg = composite_gain(gains)
        row = dict(B_gain=gb, drift=round(drift_score(gains), 6), composite=round(cg, 6),
                   efficiency=round(efficiency(gains, base_cost), 6))
        row['drift_delta'] = round(row['drift'] - 7.247105, 6)
        row['efficiency_ratio_vs_042'] = round(row['efficiency'] / ref, 4)
        rows.append(row)
    return base_cost, rows


def b_min_sensitivity(label_scenario='train_and_validation', extra_cost=0.0):
    """B 只有三个阶段：固定另外两段的平均，扫最差阶段。

    已知 0.4.2 的 B 均值 −0.092741、最差 −0.818482，所以另外两段的平均是
    (3×均值 − 最差)/2 = +0.270130。这里问的是：如果 0.5.2 只把最差那段抬到 g，
    漂移分、最差阶段分和总分各怎么变。恢复/稳定/资源按正式 v3 的值不变。
    """
    base_cost = cost(**FORMAL_COST) + LABEL_SCENARIOS[label_scenario] / 1000.0 + extra_cost
    ref_cost = base_cost - extra_cost
    a, c = FORMAL_GAIN['A'], FORMAL_GAIN['C']
    other_two = (B_STAGES * FORMAL_GAIN['B'] - FORMAL_MIN['B']) / (B_STAGES - 1)
    ref_eff = efficiency([a, FORMAL_GAIN['B'], c], ref_cost)
    rows = []
    for worst_gain in [-0.818482, -0.50, -0.20, 0.0, 0.10, other_two, 0.50, 1.00]:
        b_mean = (worst_gain + (B_STAGES - 1) * other_two) / B_STAGES
        gains = [a, b_mean, c]
        mins = [FORMAL_MIN['A'], worst_gain, FORMAL_MIN['C']]
        d = drift_score(gains)
        w = worst_score(mins)
        # 总分采用正式回执原值，只叠加漂移与最差阶段的增量；恢复/稳定/资源不变。
        t = FORMAL_OTHER['total'] + (d - 7.247105) + (w - 2.151823)
        row = dict(
            b_worst_stage=round(worst_gain, 6),
            b_mean=round(b_mean, 6),
            drift=round(d, 6),
            worst=round(w, 6),
            total=round(t, 6),
            drift_delta=round(d - 7.247105, 6),
            worst_delta=round(w - 2.151823, 6),
            total_delta=round((d - 7.247105) + (w - 2.151823), 6),
            composite=round(composite_gain(gains), 6),
            efficiency=round(efficiency(gains, base_cost), 6),
            efficiency_ratio_vs_042=round(efficiency(gains, base_cost) / ref_eff, 4),
        )
        rows.append(row)
    return other_two, base_cost, rows


def mock_stages():
    """把公开验证集的三根轴承当作三个阶段，参考值取基线的 ρ 倍（ρ 为假设，不是平台数据）。"""
    out = []
    for rho in (0.0, 0.3, 0.5, 0.7):
        row = dict(reference_is_baseline_times=rho)
        for name, m in (('v042', PUBLIC['v042']), ('v052', PUBLIC['v052'])):
            gs = [stage_gain('B', b, x, rho * b) for b, x in zip(PUBLIC['parent'], m)]
            row[name] = dict(stages=[round(x, 4) for x in gs], mean=round(pack_gain(gs), 4))
        out.append(row)
    return out


def cost_estimate_052():
    """0.5.2 的成本只能估：B 的优化器步数按回执等比放大，Token 与标签不变。"""
    rec = os.path.join(ROOT, 'evidence', 'receipts', 'trial-fb2c2573.json')
    try:
        with open(rec, encoding='utf-8') as f:
            r = json.load(f)
        b = [d for d in r['report']['workspace_report']['datasets'] if d['key'] == 'B'][0]
        steps042 = sum((rd['configuration'].get('resources') or {}).get('optimizer_steps', 0) for rd in b['rounds'])
        per_epoch = b['rounds'][0]['configuration']['resources']['optimizer_steps'] / 3.0   # 第 1 轮跑了 3 个 epoch
        steps052 = 16 * per_epoch + 9 * 8 * per_epoch                                      # logkick 16 + 其后九轮各 8
        cpu042 = b['cpu_seconds']
        cpu052 = cpu042 * steps052 / steps042
        return dict(steps042=steps042, steps_per_epoch=per_epoch, steps052=steps052,
                    cpu042=round(cpu042, 3), cpu052_est=round(cpu052, 1), extra_cost_est=round((cpu052 - cpu042) / 3600.0, 4))
    except (OSError, KeyError, IndexError, TypeError) as e:
        return dict(error=repr(e), extra_cost_est=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='')
    args = ap.parse_args()
    checks, bad = self_check()
    print('== 自检（与平台已知数字对照）')
    for n, a, b in checks:
        print(f'  {n:22s} 复算 {a:<14} 已知 {b:<12} {"OK" if abs(a - b) <= 1e-6 else "MISMATCH"}')
    gains = [FORMAL_GAIN['A'], FORMAL_GAIN['B'], FORMAL_GAIN['C']]
    mins = [FORMAL_MIN['A'], FORMAL_MIN['B'], FORMAL_MIN['C']]
    formal_drift = drift_score(gains)
    formal_worst = worst_score(mins)
    rounded_sum = total_score(formal_drift, formal_worst)
    print(f'  正式 v3 总分 {FORMAL_OTHER["total"]:.6f}；五项舍入和 {rounded_sum:.6f}'
          f'（差 {FORMAL_OTHER["total"] - rounded_sum:+.6f} 来自界面舍入）')
    est = cost_estimate_052()
    result = dict(self_check=[dict(name=n, recomputed=a, known=b) for n, a, b in checks], mismatch=bad,
                  formal=dict(drift=round(formal_drift, 6), worst=round(formal_worst, 6),
                              rounded_sum=round(rounded_sum, 6), total=FORMAL_OTHER['total']),
                  cost_estimate_052=est, sensitivity={}, worst_stage_sensitivity={},
                  mock_stages=mock_stages())
    extra = est.get('extra_cost_est', 0.0)
    for scen in LABEL_SCENARIOS:
        base_cost, rows = sensitivity(scen, extra_cost=extra)
        result['sensitivity'][scen] = dict(base_cost_with_labels=round(base_cost, 6), rows=rows)
        other_two, cost_with_labels, worst_rows = b_min_sensitivity(scen, extra_cost=extra)
        result['worst_stage_sensitivity'][scen] = dict(
            other_two_b_stages=round(other_two, 6),
            base_cost_with_labels=round(cost_with_labels, 6), rows=worst_rows)
    print('\n== 0.5.2 成本估算', est)
    for scen in LABEL_SCENARIOS:
        base_cost, rows = sensitivity(scen, extra_cost=extra)
        print(f'\n== 敏感性（标签情景 {scen}，成本 {base_cost + extra:.4f}；A、C 取正式 v3 的值，只动 B）')
        print('   B 包平均增益   漂移分/15   综合增益   资源效率   效率相对 0.4.2')
        for r in rows:
            print(f'   {r["B_gain"]:>+12.6f}   {r["drift"]:>8.4f}   {r["composite"]:>7.4f}   {r["efficiency"]:>8.5f}   ×{r["efficiency_ratio_vs_042"]:.3f}')
    other_two, _, worst_rows = b_min_sensitivity('train_and_validation', extra_cost=extra)
    print(f'\n== 最差阶段情景（B 另外两段固定 +{other_two:.6f}；总分按恢复/稳定/资源不变）')
    print('   最差段/3   B 均值/3   漂移分/15  最差阶段/5   总分      Δ总分    效率×0.4.2')
    for r in worst_rows:
        print(f'   {r["b_worst_stage"]:>+9.4f}  {r["b_mean"]:>+9.4f}  {r["drift"]:>9.4f}  {r["worst"]:>9.4f}  '
              f'{r["total"]:>8.4f}  {r["total_delta"]:>+7.4f}   ×{r["efficiency_ratio_vs_042"]:.3f}')
    print('\n== 名次分（示例）：10 队无并列', [rank_points(r, 10) for r in range(1, 11)])
    print('\n== 示意：把公开验证集三根轴承当三个阶段，参考值 = ρ × 基线（ρ 是假设）')
    for row in result['mock_stages']:
        print(f'   ρ={row["reference_is_baseline_times"]:.1f}  0.4.2 均值 {row["v042"]["mean"]:+.3f} {row["v042"]["stages"]}   '
              f'0.5.2 均值 {row["v052"]["mean"]:+.3f} {row["v052"]["stages"]}')
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        print('\n写入', args.json)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
