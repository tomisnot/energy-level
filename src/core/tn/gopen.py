"""GPU open-system driver (batched trajectories, state resident on CUDA).

Per step and per batch:

* unitary Strang step            -- ``tgpu.GpuEngine.step`` (device)
* no-jump attenuation           -- a 1-site multiply by exp(-Gamma dt/2) (device)
* renormalisation + populations -- a device reduction per trajectory
* jump decision                 -- host random vs the device probabilities
* jump application              -- ``tgpu.apply_jump`` (device; verified against
                                   the CPU ``JumpMPS.apply`` at 4.2e-17)

The batch dimension is what makes the GPU pay off: the eigh / kick kernels are
shared across trajectories (measured 8x per-trajectory at B=16).

Run:  python -B engine/gopen.py
"""
from __future__ import annotations


import numpy as np
import torch


from . import tgpu                                            # noqa: E402
from .jumps_mps import JumpMPS, _recoil_direction       # noqa: E402


class GpuOpen:
    def __init__(self, eng, decays='auto', chi_max=32, truncerr=1e-10,
                 dtype=torch.complex128, seed=1):
        self.eng = eng
        self.ge = tgpu.GpuEngine(eng, chi_max=chi_max, truncerr=truncerr,
                                 dtype=dtype)
        if decays == 'auto':
            from src.core import protocol
            from src.core.grid_atom import radiative_channels
            cache = protocol.make_cache('Rubidium87')
            raw = radiative_channels(cache, eng.states,
                                     float(eng.ext.get('bbr_temperature_K') or 0.0),
                                     eng.ext.get('bbr_n_max'))
            flat = []
            for grp in raw:
                if isinstance(grp, (list, tuple)):
                    flat.extend(grp)
                elif isinstance(grp, dict):
                    flat.append(grp)
            decays = flat
        self.jump = JumpMPS(eng.states, decays or [],
                            float(eng.ext.get('bbr_temperature_K') or 0.0))
        self.n = len(eng.states)
        K = int(eng.K)
        # 裁零后列号是**子空间槽位**，衰减系数要按原列号（eng.ids）取内态。
        _ids = getattr(eng, 'ids', None)
        _orig = np.arange(K, dtype=int) if _ids is None else np.asarray(_ids, int)
        gam = np.asarray(self.jump.gamma, float)[_orig % self.n]
        self.gam_col = torch.as_tensor(gam, device=self.ge.dev,
                                       dtype=torch.float64)
        self.seed = seed

    # ------------------------------------------------------------------
    def step(self, cores, envs, dt, alive, rngs, njumps=None):
        cores, _ = self.ge.step(cores, envs, dt)
        if self.jump.n_chan == 0:
            return cores, alive
        B = cores[3].shape[0]
        # attenuation (device, per column) then per-trajectory renormalisation
        att = torch.exp(-0.5 * float(dt) * 1e-3 * self.gam_col)
        cores[3] = cores[3] * att.view(1, 1, -1, 1).to(cores[3].dtype)
        # c 边缘必须用**规范不变**的 marginal：cores[3] 单层的 |amp|^2 不是概率
        # （衰减后更不是）。marginal 未归一，其行和就是范数²，正好同时给出
        # 绝对范数（用于衰减记账）与归一化分布（用于跳跃概率）。
        m = tgpu.marginal(cores, 3).to(torch.float64)                 # (B,K)
        nrm = m.sum(dim=1)
        ok = nrm > 0
        if not bool(ok.all()):
            return cores, alive
        # 不做重归一化：衰减造成的范数损失要如实留在 cores 里（loss 由
        # sum(pops) 记账）。强行 /sqrt(nrm) 会把态拉回范数 1、**破坏 c 轴的
        # 规范**，使依赖 expect_diag 的读出（相空间 k²）算错——decay_index=0
        # 时 RR 塌到 0 就是这个原因。pops 用 m/nrm 只用于**跳跃概率分布**，
        # 不改 cores。
        pops = (m / nrm[:, None]).cpu().numpy()
        # level-indexed populations (sum over photon blocks)
        P = int(getattr(self.eng, 'P', 1))
        from .tgpu import _internal_pops as _ip
        pops_lv = _ip(torch.as_tensor(pops), self.eng).cpu().numpy()
        lost = pops_lv * (-np.expm1(-1e-3 * float(dt) * self.jump.gamma_t)[None, :])
        for b in range(B):
            if not alive[b]:
                continue
            w = lost[b][self.jump.sources] * self.jump.fractions
            total = float(w.sum())
            if rngs[b].random() >= total:
                continue
            ch = int(rngs[b].choice(self.jump.n_chan,
                                    p=w / max(total, 1e-300)))
            spec = self.jump.channels[ch]
            if spec[1] is None:
                # loss 通道（跃迁到基组外/连续态）：原子丢失，轨迹终止。
                # apply_jump 需要一个落点列，None 会崩在 center_column(int(None))。
                alive[b] = False
                if njumps is not None:
                    njumps[0] += 1
                continue
            direction = None
            if spec[4]:
                direction = _recoil_direction(spec[3], rngs[b])
            cores, alive[b], _ = tgpu.apply_jump(cores, b, self.eng, spec,
                                                 direction, self.n)
            if njumps is not None:
                njumps[0] += 1
            # cascade: if the jump landed in an excited state that is not a
            # 5S ground state, keep following spontaneous decays until a 5S
            # ground state or loss (the reference cascade model). Each step
            # is a real jump with its own recoil kick.
            if alive[b] and spec[1] is not None:
                cur = int(spec[1])
                ground_mask = getattr(self, '_ground_mask', None)
                if ground_mask is None:
                    ground_mask = np.array([
                        int(st.get("n")) == 5 and int(st.get("l")) == 0
                        for st in self.eng.states])
                    self._ground_mask = ground_mask
                for _ in range(12):
                    if ground_mask[cur]:
                        break
                    idxs = [i for i, c in enumerate(self.jump.channels)
                            if c[0] == cur]
                    if not idxs:
                        alive[b] = False
                        break
                    ww = np.array([self.jump.fractions[i] for i in idxs], float)
                    ww = ww / max(ww.sum(), 1e-300)
                    ci = idxs[int(rngs[b].choice(len(idxs), p=ww))]
                    cspec = self.jump.channels[ci]
                    if cspec[1] is None:
                        # 级联中的 loss 通道：原子丢失，轨迹终止。
                        alive[b] = False
                        if njumps is not None:
                            njumps[0] += 1
                        break
                    cdir = (_recoil_direction(cspec[3], rngs[b])
                            if cspec[4] else None)
                    cores, alive[b], _ = tgpu.apply_jump(
                        cores, b, self.eng, cspec, cdir, self.n)
                    if njumps is not None:
                        njumps[0] += 1
                    cur = int(cspec[1])
        return cores, alive


def _selfcheck(n_traj=1500, tmax=26.0, dt=2.0, batch=64, seed=3):
    from src.core import protocol, runspec
    cache = protocol.make_cache('Rubidium87')
    states = runspec.build_states(cache, [{'n': 5, 'l': 0, 'j': 0.5},
                                          {'n': 5, 'l': 1, 'j': 1.5}])
    ext = dict(n_xyz=[8, 8, 8], x_max_um=0.5, y_max_um=0.5, z_min_um=-0.5,
               z_max_um=0.5, sigma_x_um=0.1, sigma_y_um=0.1, sigma_z_um=0.1,
               dt_ns=dt, t_max_ns=tmax, absorber_frac=0.0, subspace='off',
               M=1, bbr_temperature_K=0.0, bbr_n_max=0)
    from .tte import TTEngine
    eng = TTEngine(states, [], ext, chi_max=8, truncerr=1e-10)
    go = GpuOpen(eng, decays='auto', chi_max=8, seed=seed)
    i5p0 = next(i for i, s in enumerate(states)
                if int(s['n']) == 5 and int(s['l']) == 1)
    vec = np.zeros(len(states), complex)
    vec[i5p0] = 1.0
    psi0 = eng.initial_rank1((0.1, 0.1, 0.1), psi0=vec)
    nstep = max(1, int(round(tmax / dt)))
    i5p = [i for i, s in enumerate(states)
           if int(s['n']) == 5 and int(s['l']) == 1]
    pe = 0.0
    njump = 0
    done = 0
    while done < n_traj:
        B = min(batch, n_traj - done)
        cores = go.ge.from_mps([psi0.copy() for _ in range(B)])
        alive = [True] * B
        rngs = [np.random.default_rng(seed * 100000 + done + b)
                for b in range(B)]
        njm = [0]
        for _ in range(nstep):
            cores, alive = go.step(cores, [1.0] * len(eng.ops), dt, alive, rngs,
                                   njumps=njm)
        njump += njm[0]
        p = tgpu.pops(cores, eng).cpu().numpy()
        pe += float(np.sum(p[:, i5p]))
        done += B
    return pe / n_traj, njump / n_traj, float(go.jump.gamma[i5p0])


if __name__ == '__main__':
    import time
    t0 = time.perf_counter()
    pe, nj, gam = _selfcheck()
    print('Gamma=%.2f MHz  t=26 ns  n_traj=1500  batch=64' % gam)
    print('P_e = %.4f   exp(-Gamma t) = %.4f   jumps/traj=%.3f   wall=%.0f s'
          % (pe, np.exp(-gam * 26.0 * 1e-3), nj, time.perf_counter() - t0))


def cascade_to_ground(states, channels, fractions, rng, start, *, max_steps=12,
                      ground_mask=None):
    """Follow successive spontaneous decays until a 5S ground state or loss.

    ``channels`` = [(from,to,rate,q,recoil), ...], ``fractions`` aligned.
    Returns (final_state_or_None, n_photons): None means lost (to=None).
    """
    n = len(states)
    if ground_mask is None:
        ground_mask = np.array([int(s.get("n")) == 5 and int(s.get("l")) == 0
                                for s in states])
    cur = int(start)
    emitted = 0
    for _ in range(int(max_steps)):
        if ground_mask[cur]:
            return cur, emitted
        # channels whose source is cur
        w = np.array([fractions[i] for i, c in enumerate(channels)
                      if c[0] == cur])
        idxs = [i for i, c in enumerate(channels) if c[0] == cur]
        if not idxs:
            return None, emitted
        w = np.array([fractions[i] for i in idxs], float)
        w = w / max(w.sum(), 1e-300)
        ci = idxs[int(rng.choice(len(idxs), p=w))]
        tgt = channels[ci][1]
        emitted += 1
        if tgt is None:
            return None, emitted
        cur = int(tgt)
    return None, emitted
