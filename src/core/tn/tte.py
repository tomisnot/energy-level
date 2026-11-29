"""Compiled Sambe layout and the low-rank split step, shared by CPU and CUDA."""
from dataclasses import dataclass
from math import ceil

import numpy as np
import torch

from src.core.evolve_util import CONV, env_at
from src.core.grid_fields import _assemble_grid_fields
from src.core.grid_geometry import absorber_layer
from src.core.grid_subspace import ReachableBlocks

from . import tn
from .acize import acize


def _array(value, device, dtype=tn.COMPLEX):
    return torch.as_tensor(value, dtype=dtype, device=device)


def _is_active(field, duration):
    owner = getattr(field.get('waveform'), '__self__', None)
    return (not hasattr(owner, 'span')
            or owner.span(np.nextafter(0., duration), np.nextafter(duration, 0.)) != (0., 0.))


class Columns:
    """Packed Sambe columns and their laboratory reconstruction."""

    def __init__(self, geo, shift, ids, coordinates, n, device):
        self.ids = ids
        self.recoil = _array(shift[ids], device, tn.REAL)
        photons, levels = np.divmod(ids, n)
        self.levels = _array(levels, device, torch.long)
        self.center = np.full(n, -1, dtype=int)
        central = np.flatnonzero(photons == geo['p_center'])
        self.center[levels[central]] = central
        self.n = n
        self.groups = []
        for photon in np.unique(photons):
            slots = np.flatnonzero(photons == photon)
            recoil = shift[ids[slots[0]]]
            phase = geo['nphase'][photon] - geo['nphase'][geo['p_center']]
            factors = tuple(torch.exp(1j * axis * float(k)) if k else None
                            for axis, k in zip(coordinates, recoil))
            slot_index = _array(slots, device, torch.long)
            self.groups.append((slot_index, self.levels.index_select(0, slot_index),
                                float(phase), factors))

    def initial(self, vector):
        support = np.flatnonzero(vector)
        core = np.zeros(len(self.ids), complex)
        core[self.center[support]] = vector[support]
        return core

    def laboratory(self, cores, time_ns, compress):
        """Rephase each block in x, then sum amplitudes belonging to the same level."""
        position = tn.fft(cores, inverse=True)
        c = position[3]
        combined = None
        for slots, levels, frequency, factors in self.groups:
            part = [core if factor is None else core * factor[None, None, :, None]
                    for core, factor in zip(position[:3], factors)]
            right = c.new_zeros(c.shape[:2] + (self.n, 1))
            right.index_copy_(2, levels, c.index_select(2, slots)
                              * np.exp(-1j * frequency * time_ns))
            part.append(right)
            combined = part if combined is None else compress(tn.add(combined, part))
        return combined


@dataclass(frozen=True)
class _Term:
    wave: int
    power: int
    matrix: torch.Tensor
    profile: tuple | None = None
    profile_bound: float = 1.


class TTEngine:
    """One Hamiltonian and stepper for the entire interval."""

    def __init__(self, states, fields, duration, g, ext, initial, channels,
                 device, compression):
        self.g = g
        self.shape = tuple(g['n' + a] for a in 'xyz')
        self.device = device
        self.compress = compression
        self.coordinates = tuple(_array(g[a], device, tn.REAL) for a in 'xyz')
        self.k = tuple(_array(g['k' + a], device, tn.REAL) for a in 'xyz')
        self.coeff = g['kinetic_coefficient']
        self.energies = np.array([float(state['E_mhz']) for state in states])
        self.energies -= self.energies.min()
        self.M = ext.get('M')
        if isinstance(self.M, (list, tuple, np.ndarray)):
            carriers = list(dict.fromkeys(float(f['omega_L_mhz']) for f in fields))
            if len(carriers) != len(self.M):
                raise ValueError('external.M 列表长度须与载频数一致')
            self.M = dict(zip(carriers, self.M))
        self.fields = [field for field in fields if _is_active(field, duration)]
        use_ac = bool(ext.get('use_ac', True))
        self.ac_r_crit = float(ext.get('ac_r_crit', 0.0)) or None
        if use_ac:
            self.fields, shifts, self.ac_report = acize(
                self.energies, self.fields, T_ns=duration, r_crit=self.ac_r_crit)
        else:
            shifts = [np.zeros(len(states)) for _ in self.fields]
            self.ac_report = []
        options = dict(ext, M=self.order_for(self.fields), t_max_ns=duration)
        compact = ext.get('subspace', 'exact') == 'exact'
        starts = np.unique(np.r_[np.flatnonzero(initial),
                                 [ch[1] for ch in channels if ch[1] is not None]]).astype(int)
        guard_initial = np.zeros_like(initial)
        guard_initial[starts] = 1.
        geo, recoil, ops = _assemble_grid_fields(
            self.fields, self.energies, options, g, compact=compact, psi0=guard_initial)
        self.geo = geo
        ids = np.arange(geo['dim'])
        if compact:
            required = geo['p_center'] * len(states) + starts
            ids, _ = ReachableBlocks(ops, geo['dim']).close(required, tuple(range(len(ops))))
            ids = np.sort(ids)
        self.columns = Columns(geo, recoil, ids, self.coordinates, len(states), device)
        self.diag = _array(geo['diag'][ids], device, tn.REAL)
        self.recoil_groups = [torch.unique(column, sorted=True, return_inverse=True)
                              for column in self.columns.recoil.T]
        shift_by_field = {id(f): shift for f, shift in zip(self.fields, shifts)}
        self.fields = [f for f, _, _ in ops]
        self.terms = self._terms(ops, shift_by_field)
        self.absorber = None
        rates = absorber_layer(g, ext)
        if rates is not None:
            if not np.all(np.isfinite(rates)) or np.any(rates < 0):
                raise ValueError('tn 吸收层速率须有限且非负')
            i, j, k = (d // 2 for d in self.shape)
            base = rates[i, j, k]
            self.absorber = tuple(_array(axis, device, tn.REAL) for axis in
                                  (rates[:, j, k], rates[i, :, k] - base,
                                   rates[i, j, :] - base))
        self._kick_cache = None
        self._local_cache = None
        self.kick_discarded = self.diag.new_zeros(())
        self.used_spatial_step = False

    def order_for(self, fields):
        if not isinstance(self.M, dict):
            return self.M
        carriers = list(dict.fromkeys(float(f['omega_L_mhz']) for f in fields))
        if len(carriers) == 1 and carriers[0] not in self.M:
            # An independent readout trap has its own automatic order.
            return None
        return [self.M[f] for f in carriers]

    def _terms(self, ops, shifts):
        terms = []
        self.profile_discarded = self.diag.new_zeros(())

        def append(wave, power, matrix, profile):
            factors, bound = None, 1.
            if profile is not None:
                values = np.broadcast_to(profile, self.shape).copy()
                factors, loss = tn.profile_factors(
                    _array(values, self.device),
                    self.compress.tolerance, self.compress.chi_max)
                self.profile_discarded = torch.maximum(self.profile_discarded, loss)
                # The pointwise error is bounded by the Frobenius error of
                # the two TT-SVD splits.
                bound = float(np.abs(values).max() +
                              np.linalg.norm(values.ravel()) * np.sqrt(2. * float(loss)))
            terms.append(_Term(wave, power, matrix, factors, bound))
            return factors, bound

        for i, (field, plus, profile) in enumerate(ops):
            ids = self.columns.ids
            coupling = plus[ids][:, ids]
            coupling = coupling.toarray() if hasattr(coupling, 'toarray') else coupling
            if np.any(coupling):
                matrix = _array(coupling, self.device)
                if profile is None:
                    append(i, 1, matrix + matrix.mH, None)
                else:
                    factors, bound = append(i, 1, matrix, profile)
                    terms.append(_Term(i, 1, matrix.mH, tuple(f.conj() for f in factors), bound))
            shifts_here = shifts[id(field)][ids % self.columns.n]
            if np.any(shifts_here):
                matrix = torch.diag(_array(shifts_here, self.device))
                append(i, 2, matrix, None if profile is None else np.abs(profile)**2)
        return terms

    def _kick(self, cores, dt):
        if self._kick_cache is None or self._kick_cache[0] != dt:
            operators = []
            for a, (recoil, slots) in enumerate(self.recoil_groups):
                energy = self.coeff * (self.k[a][:, None] + recoil[None])**2
                table = torch.exp(-0.5j * CONV * dt * energy)
                factors, loss = tn.axis_column_factors(table, slots, a, self.shape,
                                                       self.compress.tolerance)
                operators.append(factors)
                self.kick_discarded = torch.maximum(self.kick_discarded, loss)
            self._kick_cache = dt, operators
        for factors in self._kick_cache[1]:
            cores = tn.diagonal(cores, factors, self.compress)
        return cores

    def _uniform_step(self, cores, terms, key, dt):
        if not terms:
            phase = torch.exp(-1j * CONV * dt * self.diag)
            return [*cores[:3], cores[3] * phase[None, None, :, None]]
        if self._local_cache is None or self._local_cache[0] != key:
            matrix = torch.diag(self.diag.to(tn.COMPLEX))
            for coefficient, operator in terms:
                matrix = matrix + coefficient * operator.matrix
            energy, vectors = torch.linalg.eigh(matrix)
            phase = torch.exp(-1j * CONV * dt * energy)
            self._local_cache = key, (vectors * phase) @ vectors.mH
        return tn.apply_internal(cores, self._local_cache[1])

    def _profile_step(self, cores, terms, dt):
        # First interaction-picture Magnus term, evaluated for the frozen
        # envelope. Scaling bounds the Taylor argument for long time steps.
        self.used_spatial_step = True
        tau = CONV * dt
        diff = tau * (self.diag[:, None] - self.diag[None, :])
        ip = (-1j * tau) * torch.exp(0.5j * diff) * torch.sinc(diff / (2 * np.pi))
        operators = [(coefficient * ip * term.matrix, term.profile, term.profile_bound)
                     for coefficient, term in terms]
        bound = 0.
        for matrix, _, peak in operators:
            magnitude = matrix.abs()
            bound += peak * float((magnitude.sum(0).max() * magnitude.sum(1).max()).sqrt())
        substeps = max(1, ceil(bound))
        for _ in range(substeps):
            result = term_state = cores
            for order in range(1, 19):
                next_term = None
                for matrix, profile, _ in operators:
                    component = tn.apply_internal(term_state, matrix / (substeps * order))
                    if profile is not None:
                        component = tn.diagonal(component, (*profile, None), self.compress)
                    next_term = (component if next_term is None
                                 else self.compress(tn.add(next_term, component)))
                term_state = next_term
                result = self.compress(tn.add(result, term_state))
            cores = result
        phase = torch.exp(-1j * tau * self.diag)
        return [*cores[:3], cores[3] * phase[None, None, :, None]]

    def step(self, cores, dt, midpoint):
        envelopes = tuple(1. if f.get('waveform') is None else env_at(f['waveform'], midpoint)
                          for f in self.fields)
        terms = [(envelopes[term.wave]**term.power, term) for term in self.terms
                 if envelopes[term.wave] != 0.]
        spatial = any(term.profile is not None for _, term in terms)
        use_x = spatial or self.absorber is not None
        cores = self._kick(cores, dt)
        if use_x:
            cores = tn.fft(cores, inverse=True)
        cores = (self._profile_step(cores, terms, dt) if spatial else
                 self._uniform_step(cores, terms, (envelopes, dt), dt))
        retained = None
        if self.absorber is not None:
            before = tn.norm2(cores)
            factors = tuple(torch.exp(-dt * rate).reshape(1, -1, 1) for rate in self.absorber)
            cores = tn.diagonal(cores, (*factors, None), self.compress)
            retained = tn.norm2(cores) / torch.where(before > 0., before, 1.)
            retained = torch.where(before > 0., retained.clamp(0., 1.), 1.)
        if use_x:
            cores = tn.fft(cores)
        return self._kick(cores, dt), retained
