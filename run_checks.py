# -*- coding: utf-8 -*-
"""按改动范围运行物理与软件回归。

默认 `--smoke`（主干，<1 min）；`--core` 更宽；`--fast` 提交前；`--all` 常规全量；
`--slow` 加第一性原理慢基准。`--cascade` 先跑 smoke，通过即停、失败展开 core；
`--changed` 按工作区改动路径选判据（取不到 git 时退回 smoke）。
`--only NAME` 不限制档位；`--list` 查看范围。文档维护、迁移词汇不属于门禁。
"""
import argparse
import os
import re
import subprocess
import sys
import time

# 判据一律 in-process（v2：GUI 判据自建 V2Bridge，不连活实例）。
sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.dirname(os.path.abspath(__file__))

# 支撑模块（不是判据，不单独跑）
SUPPORT = {'checklib.py', 'pair_evolve.py', 'mb_benchlib.py'}
RELEASE = set()          # 个人路径扫描已删（值不值得一条判据，见 docs/判据裁剪-2026-11-21.md）
#: 内循环档（默认档之上一档）：解析解、跨引擎对拍、论文复现，以及新增引擎能力的
#  契约/结构不变式（例：高斯混合初态的外部表接口、权重归一与解析矩自检）。
#  纯代码形状/接线/网页/GUI 判据不进这里——改了哪块用 --changed 或 --only 跑。
CORE = {
    'engine_contract_selfcheck.py',
    'equibench_basics_selfcheck.py',
    'equibench_analytic_thermo_selfcheck.py',
    'equibench_engine_ed_selfcheck.py',
    'equibench_gs_solvers_selfcheck.py',
    'equibench_heisenberg2d_selfcheck.py',
    'equibench_qmc_selfcheck.py',
    'equibench_kpm_selfcheck.py',
    'equibench_dmrg_selfcheck.py',
    'equibench_dmrg_cluster_selfcheck.py',
    'equibench_dmrg_general_selfcheck.py',
    'equibench_dispatch_selfcheck.py',
    'equibench_product_selfcheck.py',
    'equibench_router_selfcheck.py',
    'core_selfcheck.py',
    'evolve_exact_selfcheck.py',
    'evolve_exact_pair_selfcheck.py',
    'evolve_dissipative_selfcheck.py',
    'tn_fast_paths_selfcheck.py',
    'two_field_pair_selfcheck.py',
    'pair_evolve_selfcheck.py',
    'mixed_nolight_selfcheck.py',
    'mixed_arb_mw_selfcheck.py',
    'field_loss_selfcheck.py',
    'field_loss_engine_selfcheck.py',
    'check_grid2_gaussian_mixture.py',
    'hard_dedup_selfcheck.py',
    'hard_vdd_pack_selfcheck.py',
    'mw_pair_keep_selfcheck.py',
    'narrow_pulse_env_selfcheck.py',
    'drive_wave_selfcheck.py',
    'levels_twopage_selfcheck.py',
    'static_ai_selfcheck.py',
    'manybody_contract_selfcheck.py',
    'manybody_m0_selfcheck.py',
    'manybody_m1_ed_selfcheck.py',
    'manybody_channel_selfcheck.py',
    'manybody_initial_state_selfcheck.py',
    'manybody_quench_selfcheck.py',
    'manybody_prepare_selfcheck.py',
    'manybody_source_spectrum_selfcheck.py',
    'manybody_pauli_string_selfcheck.py',
    'manybody_pauli_mps_selfcheck.py',
    'manybody_pauli_approx_selfcheck.py',
    'manybody_thermal_corr_selfcheck.py',
    'manybody_mps_selfcheck.py',
    'manybody_mps_analysis_selfcheck.py',
    'manybody_mps_symmetry_selfcheck.py',
    'manybody_timeevolution_crosscheck.py',
    'manybody_link_observable_selfcheck.py',
    'manybody_mpo_tdvp_selfcheck.py',
    'manybody_tdvp_dense_selfcheck.py',
    'manybody_state_solver_selfcheck.py',
    'manybody_topology_selfcheck.py',
    'manybody_periodic_geometry_selfcheck.py',
    'manybody_plan_selfcheck.py',
    'manybody_dmrg_excited_selfcheck.py',
    'manybody_checkpoint_selfcheck.py',
    'manybody_sector_scan_selfcheck.py',
    'manybody_ensemble_selfcheck.py',
}
# 慢基准：默认跳过（约 18 分钟），--slow 才跑
SLOW = {'mw_bench_firstprinciples.py'}

#: 提交前：CORE + 重物理（GPU/CUDA/长 DMRG/iDMRG/论文复现）。量级十几分钟，未逐项计时。
FAST = CORE | {
    'manybody_u1_charge_selfcheck.py',
    'manybody_tdvp_cuda_selfcheck.py',
    'manybody_mps_gpu_selfcheck.py',
    'manybody_pauli_gpu_selfcheck.py',
    'manybody_gpu_memory_selfcheck.py',
    'manybody_idmrg_selfcheck.py',
    'manybody_idmrg_mpo_selfcheck.py',
    'manybody_idmrg_measure_selfcheck.py',
    'manybody_idmrg_convergence_selfcheck.py',
    'manybody_lattice_symmetry_selfcheck.py',
    'manybody_fixed_charge_selfcheck.py',
    'manybody_dmrg_warmstart_selfcheck.py',
    'manybody_dmrg_measurement_selfcheck.py',
    'manybody_sampled_scan_selfcheck.py',
    'manybody_disorder_selfcheck.py',
    'manybody_pump_selfcheck.py',
    'manybody_generic_input_selfcheck.py',
    'equibench_gpu_batched_selfcheck.py',
    'equibench_gpu_backends_selfcheck.py',
    'fci_rydberg_selfcheck.py',
}

#: 主干：默认档。只放“一坏就必坏全局”的契约与最小物理锚，目标 < 1 min。
#: 主干：默认档。**只放几条最便宜的物理锚**，目标 <90 s。
#  形状/接线/网页一律不在这里：那些"跑得通就算"。
SMOKE = {
    'engine_contract_selfcheck.py',
    'equibench_basics_selfcheck.py',
    'equibench_analytic_thermo_selfcheck.py',
    'manybody_m1_ed_selfcheck.py',
    'manybody_channel_selfcheck.py',
    'manybody_mps_selfcheck.py',
    'manybody_thermal_corr_selfcheck.py',
    'manybody_timeevolution_crosscheck.py',
}

#: 改动路径 → 需要展开的判据（前缀匹配）。命中不到就退回 SMOKE。
AFFECTED = (
    ('src/core/tn/', ('tn_fast_paths',)),
    ('src/core/manybody/results.py',
     ('manybody_integration', 'run_visualization', 'manybody_tdvp_dense')),
    ('src/core/manybody/runtime.py',
     ('manybody_tdvp_dense', 'run_monitor', 'run_visualization',
      'manybody_integration')),
    ('src/core/runspec.py',
     ('run_layer', 'manybody_integration', 'run_visualization', 'mcp_entry_smoke')),
    ('src/core/run_model.py', ('run_layer', 'run_visualization')),
    ('src/core/result_schema.py', ('run_layer', 'run_visualization')),
    ('mecha_v2/card_projection.py', ('run_layer', 'run_visualization', 'run_monitor')),
    ('src/core/protocol.py',
     ('manybody_integration', 'mcp_entry_smoke', 'hub_mcp_e2e')),
    ('web/run_monitor/',
     ('run_visualization', 'run_monitor')),
    ('src/core/manybody/idmrg.py', ('manybody_idmrg', 'manybody_idmrg_convergence',
                                    'manybody_periodic_geometry', 'manybody_pump')),
    ('src/core/manybody/idmrg_mpo.py', ('manybody_idmrg_mpo', 'manybody_idmrg')),
    ('src/core/manybody/idmrg_measure.py', ('manybody_idmrg_measure', 'manybody_idmrg')),
    ('src/core/manybody/pump.py', ('manybody_pump', 'manybody_idmrg')),
    ('src/core/manybody/periodic_geometry.py', ('manybody_periodic_geometry', 'manybody_pump')),
    ('src/core/manybody/eq_engine.py', ('manybody_idmrg', 'manybody_integration')),
    ('src/core/manybody/state.py', ('manybody_idmrg', 'manybody_checkpoint')),
    ('src/core/manybody/fixed_charge.py', ('manybody_fixed_charge', 'equibench_sector_matrixfree')),
    ('src/core/manybody/topology.py', ('manybody_topology',)),
    ('src/core/manybody/translation_symmetry.py', ('manybody_lattice_symmetry',)),
    ('src/core/manybody/gauge.py', ('manybody_lattice_symmetry',)),
    ('src/core/manybody/research/fci.py', ('manybody_lattice_symmetry',)),
    ('src/core/manybody/disorder.py', ('manybody_disorder', 'manybody_sampled_scan')),
    ('src/core/manybody/equilibrium_observables.py', ('manybody_sampled_scan',)),
    ('src/sweep/sampled.py', ('manybody_sampled_scan',)),
    ('src/core/manybody/mpo_tdvp.py',
     ('manybody_mpo_tdvp', 'manybody_contract')),
    ('src/core/manybody/engine_ed.py',
     ('manybody_integration', 'manybody_thermal_corr', 'manybody_contract')),
    ('src/core/manybody/engine_mps.py',
     ('manybody_mps', 'manybody_integration', 'manybody_contract')),
    ('src/core/manybody/channels.py',
     ('manybody_channel', 'manybody_m1_ed', 'equibench_engine_ed')),
    ('src/core/manybody/assemble.py',
     ('manybody_channel', 'manybody_m1_ed', 'equibench_engine_ed',
      'equibench_heisenberg2d', 'manybody_periodic_geometry')),
    ('src/core/manybody/tdvp_dense.py',
     ('manybody_tdvp_dense', 'manybody_contract',
      'manybody_initial_state', 'manybody_checkpoint')),
    ('src/core/manybody/local_expm.py',
     ('manybody_tdvp_dense', 'manybody_tdvp_cuda',
      'manybody_timeevolution_crosscheck')),
    ('src/core/manybody/backends.py',
     ('manybody_contract', 'manybody_build', 'engine_contract',
      'manybody_tdvp_dense', 'manybody_mpo_tdvp')),
    ('src/core/manybody/run_policy.py',
     ('manybody_tdvp_dense', 'manybody_tdvp_cuda', 'manybody_checkpoint')),
    ('src/core/manybody/dense_state.py',
     ('manybody_tdvp_dense', 'manybody_tdvp_cuda', 'manybody_checkpoint')),
    ('src/core/manybody/matrix_free.py',
     ('manybody_channel', 'equibench_gs_solvers')),
    ('src/core/manybody/observables.py',
     ('manybody_pauli_string', 'manybody_link_observable',
      'manybody_state_solver', 'manybody_contract')),
    ('src/core/manybody/engine_ed.py',
     ('manybody_m1_ed', 'manybody_timeevolution', 'manybody_pauli_string')),
    ('src/core/manybody/engine_mps.py',
     ('manybody_mps', 'manybody_mps_analysis', 'manybody_pauli_mps',
      'manybody_initial_state', 'manybody_checkpoint')),
    ('src/core/manybody/equilibrium.py',
     ('manybody_thermal_corr', 'equibench_analytic_thermo',
      'manybody_state_solver')),
    ('src/core/manybody/ensemble.py',
     ('manybody_ensemble',)),
    ('src/core/manybody/idmrg.py',
     ('manybody_idmrg', 'manybody_contract')),
    ('src/core/manybody/state.py',
     ('manybody_ensemble', 'manybody_source_spectrum',
      'manybody_initial_state', 'manybody_checkpoint')),
    ('src/core/manybody/engine_mps_gpu.py',
     ('manybody_mps_gpu', 'manybody_pauli_gpu', 'manybody_gpu_memory')),
    ('src/core/manybody/gpu_memory.py',
     ('manybody_gpu_memory',)),
    ('src/core/manybody/tdvp_cuda.py',
     ('manybody_tdvp_cuda', 'manybody_gpu_memory')),
    ('src/core/manybody/tdvp_cuda_kernel.py',
     ('manybody_tdvp_cuda', 'manybody_gpu_memory')),
    ('src/core/manybody/mps_torch.py',
     ('manybody_mps_gpu', 'manybody_pauli_gpu')),
    ('src/core/manybody/dmrg.py',
     ('equibench_dmrg', 'manybody_state_solver', 'manybody_mps',
      'manybody_dmrg_warmstart', 'manybody_dmrg_excited')),
    ('src/core/manybody/eq_route.py',
     ('manybody_contract', 'manybody_thermal_corr', 'manybody_source_spectrum',
      'equibench_router', 'manybody_state_solver', 'manybody_dmrg_excited')),
    ('src/core/manybody/eq_engine.py',
     ('manybody_contract', 'equibench_router', 'manybody_build',
      'manybody_dmrg_excited')),
    ('src/core/manybody/runspec_mb.py',
     ('manybody_contract', 'manybody_build', 'manybody_plan',
      'manybody_checkpoint', 'manybody_initial_state')),
    ('src/core/manybody/schema_mb.py',
     ('manybody_contract', 'manybody_build', 'manybody_dmrg_excited',
      'manybody_checkpoint')),
    ('mecha_v2/', ('hub_mcp_e2e', 'run_monitor', 'control_channel',
                   'manybody_integration', 'mcp_entry_smoke')),
    ('src/ui/', ('gui_bind', 'gui_run_flow', 'gui_manybody')),
)


CANDIDATE_DIRS = ['checks', 'old/checks']


def find_dir(explicit=None):
    """取**第一个**命中的判据目录（不合并）。

    ⚠ 别改成"全部候选目录都跑"：本仓 `checks/` 与 `old/checks/` 是**同一批
    判据的两份拷贝**（沙盒被重排过），同时跑会各跑一遍、且 `old/` 那份的
    `sys.path` 前缀不同 → 一堆假 FAIL（实测 29 个跑出 14 个 FAIL）。
    """
    cands = [explicit] if explicit else list(CANDIDATE_DIRS)
    for c in cands:
        p = os.path.join(ROOT, c.replace('/', os.sep))
        if os.path.isdir(p) and any(f.endswith('.py') for f in os.listdir(p)):
            return p
    return None

RE_SUM = re.compile(r'\[(\w+)\]\s+PASS=(\d+)\s+FAIL=(\d+)\s+SKIP=(\d+)'
                    r'(?:\s+SUB=(\d+))?')
RE_NN = re.compile(r'(\d+)/(\d+)\s+PASS')
RE_OK = re.compile(r'\[PASS\]|\[ ok \]|^\s*OK\b', re.M)
RE_BAD = re.compile(r'\[FAIL\]|FAIL=[1-9]', re.M)


def counts(text):
    m = RE_SUM.search(text)
    if m:
        return int(m.group(2)), int(m.group(3)), int(m.group(4))
    nn = RE_NN.findall(text)
    if nn:
        p, t = max(((int(a), int(b)) for a, b in nn), key=lambda x: x[1])
        return p, max(0, t - p), 0
    return len(RE_OK.findall(text)), len(RE_BAD.findall(text)), 0


def changed_paths():
    """工作区改动路径（含未跟踪）；取不到 git 时返回空。"""
    try:
        out = subprocess.check_output(
            ['git', 'diff', '--name-only', 'HEAD'], cwd=ROOT,
            stderr=subprocess.DEVNULL).decode('utf-8', 'replace')
        untracked = subprocess.check_output(
            ['git', 'ls-files', '--others', '--exclude-standard'], cwd=ROOT,
            stderr=subprocess.DEVNULL).decode('utf-8', 'replace')
        return [x.strip() for x in (out + '\n' + untracked).splitlines() if x.strip()]
    except Exception:                                      # noqa: BLE001
        return []


def affected_names(files):
    """改动路径 → 判据名片段（去重）；命中不到返回空。"""
    hits = []
    for path in files:
        norm = path.replace('\\', '/')
        for prefix, names in AFFECTED:
            if norm.startswith(prefix):
                hits.extend(names)
    return sorted(set(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--all', action='store_true', help='常规全量，不含慢基准与发布扫描')
    ap.add_argument('--release', action='store_true', help='发布前个人路径扫描')
    ap.add_argument('--smoke', action='store_true', help='主干最小档（默认）')
    ap.add_argument('--core', action='store_true',
                    help='核心契约与小尺寸物理结果（比 smoke 宽）')
    ap.add_argument('--fast', action='store_true',
                    help='较宽的快速场景，按受影响范围选择')
    ap.add_argument('--changed', action='store_true',
                    help='只跑与工作区改动相关的判据（取不到 git 时退回 smoke）')
    ap.add_argument('--cascade', action='store_true',
                    help='先跑 smoke；通过即停，失败再展开 core')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--slow', action='store_true',
                    help='含慢基准（mw_bench_firstprinciples，约 18 分钟）')
    ap.add_argument('--timeout', type=float, default=300.0,
                    help='单个判据墙钟上限（秒，默认 300）；超时记 FAIL，不挂整条基线')
    ap.add_argument('--dir', default=None, help='判据目录（默认自动找 checks/ 或 old/checks/）')
    a = ap.parse_args()

    if a.cascade:
        base = [sys.executable, __file__]
        if a.dir:
            base += ['--dir', a.dir]
        quick = subprocess.call(base + ['--smoke', '--timeout', str(a.timeout)])
        if quick == 0:
            print('\n主干通过：未展开 core（需要更宽覆盖时显式 --core/--fast/--all）。')
            return 0
        print('\n主干失败：展开 core 以定位分叉。')
        return subprocess.call(base + ['--core', '--timeout', str(a.timeout)])

    CHECKS = find_dir(a.dir)
    if CHECKS is None:
        print('找不到判据目录：试过 %s。用 --dir 指定。'
              % '、'.join(CANDIDATE_DIRS))
        return 2

    scripts = [f for f in sorted(os.listdir(CHECKS))
               if f.endswith('.py') and f not in SUPPORT]
    if a.timeout <= 0:
        ap.error("--timeout 必须大于 0")
    if not a.slow and not a.only:
        scripts = [s for s in scripts if s not in SLOW]
    if not a.release and not a.only:
        scripts = [s for s in scripts if s not in RELEASE]
    if a.release:
        scripts = [s for s in scripts if s in RELEASE]
    elif a.changed:
        names = affected_names(changed_paths())
        if names:
            scripts = [s for s in scripts if any(n in s for n in names)]
            print('按改动选择：%s' % ', '.join(names))
        else:
            scripts = [s for s in scripts if s in SMOKE]
            print('改动无法映射到判据 → 退回 smoke。')
    elif a.smoke or not (a.all or a.fast or a.core or a.slow or a.only):
        a.smoke = True
        scripts = [s for s in scripts if s in SMOKE]
    elif a.core:
        scripts = [s for s in scripts if s in CORE]
    elif a.fast:
        scripts = [s for s in scripts if s in FAST]
    if a.only:
        scripts = [s for s in scripts if a.only in s]
    if not scripts:
        ap.error("没有匹配的验证项")
    if a.list:
        for s in scripts:
            print(' ', s)
        return 0

    env = dict(os.environ)
    env.setdefault('PYTHONPATH', '')
    env.setdefault('QT_QPA_PLATFORM', 'offscreen')
    env.setdefault('EL_NO_AI_SERVER', '1')
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    # v2 判据的 GUI 装配（MainWindow→make_v2_bridge）写临时数据根，
    # 不污染仓内权威 journal（v1 时代 RE0_GUI_INPROC+临时 root 的同款纪律）。
    if not env.get('RE0_V2_DATA_ROOT'):
        import tempfile
        env['RE0_V2_DATA_ROOT'] = tempfile.mkdtemp(prefix='re0v2-checks-')

    print('判据目录：%s' % CHECKS)
    _tier = ('（主干档 --smoke）' if a.smoke else
             '（内循环档 --core）' if a.core else
             '（提交前档 --fast）' if a.fast else '')
    print('跑 %d 个判据%s%s\n' % (len(scripts), _tier,
                                  '' if a.slow else '（已跳过慢基准）'))
    t_all = time.perf_counter()
    rows, fail = [], 0
    for s in scripts:
        t0 = time.perf_counter()
        timed_out = False
        try:
            p = subprocess.run([sys.executable, '-u', os.path.join(CHECKS, s)],
                               cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding='utf-8', errors='replace', timeout=a.timeout)
            rc, out = p.returncode, (p.stdout or '') + (p.stderr or '')
        except subprocess.TimeoutExpired as e:
            # 单判据挂死不该拖垮整条基线（实测踩过：一个判据卡到 843s）。
            rc = -9
            timed_out = True
            out = ((e.stdout or b'').decode('utf-8', 'replace') if isinstance(e.stdout, bytes)
                   else (e.stdout or '')) or ''
        sec = time.perf_counter() - t0
        ok, bad, skip = counts(out)
        if timed_out:
            bad = max(bad, 1)
        elif rc != 0 and bad == 0:
            bad = 1
        fail += 1 if bad else 0
        rows.append((s, rc, ok, bad, skip, sec))
        print('  %-40s rc=%-3d PASS=%-4d FAIL=%-3d SKIP=%-3d %5.1fs%s'
              % (s, rc, ok, bad, skip, sec,
                 '  ⏱ TIMEOUT>%.0fs' % a.timeout if timed_out else ''))
        if bad:
            print(out.rstrip(), flush=True)
            if timed_out:
                print('        该判据超过 %.0fs 未结束，已按 FAIL 记账并继续（'
                      '排查：单独跑它，或用 --only 缩小范围）' % a.timeout)

    print('\n%s' % ('-' * 72))
    print('##RE0_SUMMARY scripts=%d fail=%d seconds=%.0f'
          % (len(rows), fail, time.perf_counter() - t_all))
    print('%s' % ('全部通过 ✅' if fail == 0 else '有 %d 个未过 ❌' % fail))
    return fail


if __name__ == '__main__':
    sys.exit(main())


