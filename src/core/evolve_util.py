# -*- coding: utf-8 -*-
"""演化公用工具层（t74）：全引擎共享的衰变/初态/耗散率/包络取值工具的唯一家园。

历史：原散落在 evolve_rwa.py 并经已删除的 evolve.py shim 被全库借用，
t74 归位本模块。

单位约定（与各引擎一致）：Γ 用 MHz；时间 ns；速率 = Γ×1e-3 /ns
（Lindblad 跳变算符不乘 2π，与 scripts/tmp 的 2π 修复一致）。
"""
import numpy as np

CONV = 2 * np.pi * 1e-3

_POL_Q = {'π': 0, 'σ+': +1, 'σ-': -1}


def env_at(wf, t):
    """标量包络取值——收敛各引擎反复出现的
    float(np.asarray(wf(np.atleast_1d(t))[, float]).flat[0]) 惯用式。"""
    return 1. if wf is None else float(np.asarray(wf(np.atleast_1d(t)), float).flat[0])


def _onehot(N, i):
    v = np.zeros(N, complex)
    v[i] = 1.0
    return v


def as_vector(states, psi0):
    """初态 → 复向量。

    psi0 支持：索引 | (n,l,j,m) | dict(n,l,j,m) | 复数组 |
    **叠加态** `['sup', [分量, …]]`（2026-09-12 加）。

    分量两种写法（**都要支持**，2026-09-12 修格式错配）：
      · 规范形态 `[n, l, j, m, re, im]` —— `SimState.build_sup_spec` 的产出，
        也是存进 `dynamic.psi_*` 的形态；
      · 旧形态 `[spec, amp]`（spec 可为 (n,l,j,m)/索引/dict）；
      · 简写 `[n, l, j, m]`（幅度默认 1）。
    ⚠ 修前只认旧形态：规范形态的 `item[0]` 是主量子数 n（如 60）→ 被当成
    **索引** → IndexError。即"叠加态初态"在引擎侧从未真正跑通过
    （GUI 侧另有一处 pending 通道丢失，见 #3）——两处都修了才有 Option A。

    结果按 Σ|amp|² = 1 **归一化**（零范数报错）。这样一处改动即可让
    全部引擎（mixed/sambe/hard，单体与两体）与两条通道同时支持叠加初态。
    """
    N = len(states)
    if isinstance(psi0, (tuple, list)) and psi0 and psi0[0] == 'sup':
        if len(psi0) < 2 or not psi0[1]:
            raise ValueError("叠加态写法：['sup', [[n,l,j,m,re,im], …]]"
                             "（或 [[spec, amp], …]），分量不能为空")
        v = np.zeros(N, complex)

        def _isnum(x):
            return (isinstance(x, (int, float, np.integer, np.floating))
                    and not isinstance(x, bool))

        for item in psi0[1]:
            if not isinstance(item, (list, tuple)):
                raise ValueError('叠加态分量应为 list/tuple；收到 %r' % (item,))
            if len(item) == 6 and _isnum(item[0]):
                spec = (int(item[0]), int(item[1]), float(item[2]),
                        float(item[3]))
                amp = complex(float(item[4]), float(item[5]))
            elif len(item) == 2:
                spec, amp = item[0], item[1]
            elif len(item) == 4 and _isnum(item[0]):
                spec, amp = tuple(item), 1.0
            else:
                raise ValueError(
                    '叠加态分量写法：[[n,l,j,m,re,im], …] 或 [[spec, amp], …]'
                    '；收到 %r' % (item,))
            if isinstance(amp, (list, tuple)) and len(amp) == 2:
                amp = complex(float(amp[0]), float(amp[1]))   # amp 写 [re,im]
            v = v + complex(amp) * as_vector(states, spec)
        nrm = float(np.linalg.norm(v))
        if nrm <= 0.0:
            raise ValueError('叠加态各分量幅度全为零')
        return v / nrm
    if isinstance(psi0, np.ndarray):
        v = np.asarray(psi0, complex)
        if v.shape != (N,):
            raise ValueError(f'初态向量形状应为 ({N},)，实际 {v.shape}')
        return v
    if isinstance(psi0, (int, np.integer)):
        return _onehot(N, int(psi0))
    if isinstance(psi0, dict):
        psi0 = (psi0['n'], psi0['l'], psi0['j'], psi0['m'])
    if isinstance(psi0, (tuple, list)):
        if len(psi0) == N:
            return np.asarray(psi0, complex)
        if len(psi0) == 4:
            n, l, j, m = psi0
            for i, s in enumerate(states):
                if (abs(s['n'] - n) < 1e-9 and abs(s['l'] - l) < 1e-9
                        and abs(s['j'] - j) < 1e-9 and abs(s['m'] - m) < 1e-9):
                    return _onehot(N, i)
            raise ValueError(f'初态 (n,l,j,m)={psi0} 不在能级列表中')
        raise ValueError(f'无法解析初态 psi0: {psi0}')
    raise ValueError(f'无法解析初态 psi0: {psi0}')


def _resolve_level_idx(states, quad):
    """(n,l,j,m) → 基组下标；不在基组 → ValueError（消息里点名该项）。

    与 `SimState.set_initial_state` 同一语义（kind='F' 态的 s['m'] 是 m_F），
    因此两体初态的"身份"在 B 漂移/能量漂移后仍稳定——**不用索引存**。
    """
    n, l, j, m = (int(quad[0]), int(quad[1]), float(quad[2]), float(quad[3]))
    for i, s in enumerate(states):
        if (int(s['n']) == n and int(s['l']) == l
                and abs(float(s['j']) - j) < 1e-9
                and abs(float(s['m']) - m) < 1e-9):
            return i
    raise ValueError('能级 (n,l,j,m)=(%d,%d,%g,%g) 不在当前基组内'
                     % (n, l, j, m))


def as_pair_vector(states, spec):
    """**两体初态 spec** → N² 复向量（索引 k = iA*N + iB，与 states 一致）。

    spec = ``['pair_sup', [[nA,lA,jA,mA, nB,lB,jB,mB, re, im], …]]``
    （`SimState.build_pair_sup_spec` 产出）。逐分量按 (n,l,j,m) 在当前
    states 里解析——所以 spec 跨 B/基组重排稳定（不是索引）。
    结果按 Σ|amp|² = 1 归一；缺项/零范数 → ValueError（不许静默丢项：
    A2 那次"猜能量键静默落到别的能级"的教训）。

    为什么需要它：`|60P_A,60S_B⟩ ↔ |60S_A,60P_B⟩` 的交换结果是**纠缠态**，
    逐原子直积 |ψ_A⟩⊗|ψ_B⟩ 表达不出来（见 docs/叠加态初态-接口设计.md §2.2）。
    """
    if not (isinstance(spec, (tuple, list)) and spec and spec[0] == 'pair_sup'):
        raise ValueError("两体叠加初态写法：['pair_sup', [[nA,lA,jA,mA,"
                         "nB,lB,jB,mB, re, im], …]]；收到 %r" % (spec,))
    rows = spec[1] if len(spec) > 1 else []
    if not rows:
        raise ValueError('两体叠加初态的分量不能为空'
                         '（要回到逐原子直积请把 dynamic.psi_pair 设为 None）')
    N = len(states)
    v = np.zeros(N * N, complex)
    for row in rows:
        if len(row) != 10:
            raise ValueError('两体分量应为 10 个数（nA,lA,jA,mA, nB,lB,jB,mB,'
                             ' re, im）；收到 %r' % (row,))
        ia = _resolve_level_idx(states, row[0:4])
        ib = _resolve_level_idx(states, row[4:8])
        v[ia * N + ib] += complex(float(row[8]), float(row[9]))
    nrm = float(np.linalg.norm(v))
    if nrm <= 0.0:
        raise ValueError('两体叠加初态各分量幅度全为零')
    return v / nrm


def pair_psi0_vector(states, psi0_A=None, psi0_B=None, psi0_pair=None):
    """两体初态 → N² 复向量：**psi0_pair 优先**，否则逐原子直积。

    psi0_pair（两体 spec）非 None 时完全取代 psi0_A/psi0_B——因为一旦
    指定了纠缠态，"逐原子初态"就没有意义。AI 面 `set_initial_state` /
    `set_superposition` 会把 `dynamic.psi_pair` 清掉，避免这条优先级变成
    **静默覆盖**（P1：不许沉默改物理）。
    """
    if psi0_pair is not None:
        return as_pair_vector(states, psi0_pair)
    if psi0_A is None or psi0_B is None:
        raise ValueError('两体初态：要么给 psi0_pair（两体 spec），'
                         '要么同时给 psi0_A 与 psi0_B')
    a = as_vector(states, psi0_A)
    b = as_vector(states, psi0_B)
    return np.kron(a, b)          # k = iA*N + iB（与 tensor._as_product_psi 同）


def decay(g, gamma_mhz, e=None):
    """衰变通道工厂 → {'from': g, 'to': e, 'gamma_mhz': Γ}。

    物理：跳变算符 L = √Γ |e⟩⟨g|（Lindblad），Γ 单位 MHz；时间单位 ns，
    速率 = Γ×1e-3 /ns（与 scripts/tmp 的 2π 修复一致，L 不需乘 2π）。
    g  ：衰变态（states 索引 | (n,l,j,m) | dict(n,l,j,m)）
    e  ：落点（同上；None → 丢失：布居离开建模空间，累积为结果 loss）
    g==e：纯退相（|g⟩⟨g| 型测量算符，相干衰减速率 Γ/2，布居不变）
    """
    return {'from': g, 'to': e, 'gamma_mhz': float(gamma_mhz)}


def auto_decays(cache, states, tau_max_s=1e-4, temperature=0.0):
    """按 ARC 权威寿命自动配置自发辐射（Γ = 1/τ，落点 = 丢失）。

    对基组里每个态查 ARC `getStateLifetime(n,l,j,temperature)`——权威数据
    （由偶极矩阵元对全部下能级求和得到），比逐通道算 A 系数更精准便捷。
    只含寿命 τ ≤ tau_max_s 的态（默认 100 µs：5P/6S/6P/4D 等低激发态；
    排除里德堡 ~0.1 ms+ 的慢自发衰变——需要里德堡/黑体辐射时请用自定义）。
    每组 (n,l,j) 的每个子能级各一条通道（自发辐射率对 F/mJ 子能级相同）。
    temperature=0 → 纯自发辐射（不含黑体）；返回 decay() 列表。
    """
    out = []
    for i, s in enumerate(states):
        try:
            tau = cache.atom.getStateLifetime(int(s['n']), int(s['l']),
                                              float(s['j']),
                                              temperature=float(temperature))
        except Exception:
            continue                                   # 查不到 → 跳过
        if tau is None or not np.isfinite(float(tau)) \
                or float(tau) > tau_max_s:
            continue
        gam = 1e-6 / float(tau)                        # s⁻¹ → MHz
        if gam >= 1e-6:
            out.append(decay(i, gam, None))
    return out


def resolve_state_idx(states, key):
    """能级定位：索引 | (n,l,j,m) | dict(n,l,j,m) → 下标；None → None。"""
    if key is None:
        return None
    if isinstance(key, (int, np.integer)):
        i = int(key)
        if not (0 <= i < len(states)):
            raise ValueError(f'能级索引 {i} 越界（N={len(states)}）')
        return i
    if isinstance(key, dict):
        key = (key['n'], key['l'], key['j'], key['m'])
    n, l, j, m = key
    for i, s in enumerate(states):
        if (abs(s['n'] - n) < 1e-9 and abs(s['l'] - l) < 1e-9
                and abs(s['j'] - j) < 1e-9 and abs(s['m'] - m) < 1e-9):
            return i
    raise ValueError(f'衰变端点 {key} 不在能级列表中')


def decay_ops(decays, states):
    """衰变通道 → (Ls, N_eff)。L = √Γ|to⟩⟨from|（Γ MHz → √(Γ×1e-3)/ns）。

    to=None → 汇入虚拟 loss 态（下标 N）：H 不耦合它，trace 守恒，
    布居只进不出 → loss = ρ[N,N]。返回 (Ls, N_eff)。
    """
    N = len(states)
    has_loss = any(d.get('to') is None for d in decays)
    N_eff = N + (1 if has_loss else 0)
    Ls = []
    for d in decays:
        fi = resolve_state_idx(states, d['from'])
        if fi is None:
            raise ValueError('衰变通道 from 不能为 None（必须指定衰变态）')
        ti = resolve_state_idx(states, d['to'])
        gam = float(d.get('gamma_mhz', 0.0))
        if gam < 0 or not np.isfinite(gam):
            raise ValueError(f'衰变率非法: {gam}（须 ≥0 有限值）')
        if ti is None:
            ti = N
        L = np.zeros((N_eff, N_eff), complex)
        L[ti, fi] = np.sqrt(gam * 1e-3)
        Ls.append(L)
    return Ls, N_eff


def _single_loss_rates(states, decays):
    """单原子寿命通道 → 每态耗散率向量 Gamma_ns（/ns，落点=丢失）。

    与两体 _pair_loss_vectors 同语义：from 解析到索引，Γ（MHz）×1e-3
    = 速率 /ns；显式落点（to 在空间）/纯退相 → NotImplementedError
    （落点=丢失的确定性 NonHermitian 演化；其他请用 lindblad 引擎）。
    """
    Gamma = np.zeros(len(states))
    for ch in decays or []:
        g_idx = resolve_state_idx(states, ch['from'])
        if g_idx is None:
            raise ValueError(
                f'hard 耗散：通道 from 无法解析到基组 ({ch["from"]!r})')
        to = ch.get('to')
        if to is not None and resolve_state_idx(states, to) is not None:
            raise NotImplementedError(
                'hard 耗散仅支持落点=丢失（寿命通道）；显式落点 / 纯退相'
                '请改用 sambe 档（含耗散时自动走 Lindblad 主方程），'
                '或脚本 evolve_rwa.evolve(method="lindblad")')
        gam_ns = float(ch['gamma_mhz']) * 1e-3          # MHz → /ns
        if gam_ns <= 0:
            continue
        Gamma[g_idx] += gam_ns
    return Gamma


def _loss_and_norm(pops, Gamma_ns, t):
    """从布居 + 耗散率（/ns）× 时间数组 → loss 数组 + 含 loss 范数偏差。

    loss(t) = ∫₀ᵗ pops(τ)·Gamma_ns dτ（梯形积分），
    norm_dev = max|Σpops(t) + loss(t) − 1|（无耗散时 Σpops≡1）。
    """
    if not np.any(Gamma_ns):
        return np.zeros(len(t)), float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    rate = pops @ Gamma_ns
    dt = np.diff(t)
    loss = np.zeros(len(t))
    loss[1:] = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * dt)
    norm_dev = float(np.max(np.abs(pops.sum(axis=1) + loss - 1.0)))
    return loss, norm_dev


def _cumtrapz(rate, t):
    """0 锚定的累积梯形积分（与 _loss_and_norm 同口径）。"""
    out = np.zeros(len(t))
    if len(t) > 1:
        dt = np.diff(t)
        out[1:] = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * dt)
    return out


def split_field_loss(t, pops, Gamma_ns, field_loss=None, trap=None):
    """分项 loss 记账：spont / scatter / photoion / escape（budget），与内核 ODE 同源。

    - spont：常数 Γ_ns（自发辐射，落点=丢失），∫pops·Γ_ns。
    - scatter/photoion：逐通道 ∫pops[:,src]·env(t)²·out_mhz·1e-3（与内核 loss_base
      同一 env²×逐态口径；out_mhz 为 env=1 峰值 /MHz）。
    - escape（可选·budget 档）：N_sc=∫pops[:,src]·env²·tot_mhz·1e-3（总散射事件），
      loss_esc=1−exp(−N_sc/n_crit)。**报告性**——budget 逃逸不回灌 ψ（精确回灌属
      增广态那一层），故不计入 pops.sum+spont+scatter+photoion=1 的守恒式。
    返回 dict(spont, scatter, photoion, escape, n_sc)，各为长度 len(t) 的数组。
    """
    n_t = len(t)
    spont = (_cumtrapz(pops @ Gamma_ns, t) if np.any(Gamma_ns)
             else np.zeros(n_t))
    scatter = np.zeros(n_t)
    photoion = np.zeros(n_t)
    n_sc = np.zeros(n_t)
    if field_loss is not None:
        for ch in field_loss.channels:
            rate_pk = float(ch['out_mhz']) * 1e-3          # /ns @ env=1
            e = np.asarray(ch['env_fn'](np.atleast_1d(np.asarray(t, float))),
                           float)
            env_sq = e * e
            contrib = pops[:, ch['src']] * env_sq * rate_pk
            if ch['kind'] == 'photoion':
                photoion = photoion + _cumtrapz(contrib, t)
            else:
                scatter = scatter + _cumtrapz(contrib, t)
                tot_pk = float(ch['tot_mhz']) * 1e-3
                n_sc = n_sc + _cumtrapz(pops[:, ch['src']] * env_sq * tot_pk, t)
    escape = np.zeros(n_t)
    if trap is not None and getattr(trap, 'enabled', False) \
            and trap.mode == 'budget' and np.any(n_sc):
        escape = 1.0 - np.exp(-n_sc / trap.n_crit)
    return dict(spont=spont, scatter=scatter, photoion=photoion,
                escape=escape, n_sc=n_sc)
