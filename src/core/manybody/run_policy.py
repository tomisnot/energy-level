# -*- coding: utf-8 -*-
"""Shared long-run policy: probe budget and periodic/final checkpoints.

The two time backends (tdvp-dense / tdvp-cuda) used to carry three copies of
this state machine (engine loop, build-time validation, summary fields).  Keep
the semantics here once; engines only decide *when* a step/frame boundary is
reached.
"""

__all__ = ['Timeline', 'parse_timeline']


def parse_timeline(probe_steps, checkpoint_every_ns, checkpoint_out):
    probe = int(probe_steps or 0)
    if probe < 0:
        raise ValueError('probe_steps 必须 >= 0')
    every = None if checkpoint_every_ns is None else float(checkpoint_every_ns)
    if every is not None and every <= 0:
        raise ValueError('checkpoint_every_ns 必须 > 0')
    if every is not None and not checkpoint_out:
        raise ValueError('checkpoint_every_ns 需要同时给 checkpoint_out'
                         '（周期文件以它为基名）')
    return probe, every, checkpoint_out


class Timeline:
    """Probe/checkpoint state shared by the time backends."""

    def __init__(self, probe_steps=0, checkpoint_every_ns=None,
                 checkpoint_out=None):
        self.probe_steps, self.every, self.out = parse_timeline(
            probe_steps, checkpoint_every_ns, checkpoint_out)
        self.next_ckpt = self.every if self.out else None
        self.periodic = []
        self.stopped = False

    def due(self, t_ns):
        return (self.next_ckpt is not None
                and float(t_ns) >= self.next_ckpt - 1e-12)

    def save_periodic(self, make_state, t_ns):
        from .state import save_periodic_checkpoint
        meta = save_periodic_checkpoint(make_state(), self.out, t_ns)
        self.periodic.append(meta['file'])
        self.next_ckpt = float(t_ns) + self.every
        return meta

    @staticmethod
    def cut(frames, *arrays):
        return [a[:frames] if a is not None else None for a in arrays]

    def should_stop(self, internal_steps):
        return bool(self.probe_steps and internal_steps >= self.probe_steps)

    def probe_report(self, done_steps, t_reached, chi_series, seconds):
        return dict(requested=self.probe_steps, done_steps=int(done_steps),
                    t_reached=float(t_reached), chi_series=chi_series,
                    seconds_per_step=seconds)

    def finalize(self, errors, state_obj):
        """Write the final checkpoint (unless a probe stopped the run early)."""
        if self.out and not self.stopped:
            from .state import save_state_checkpoint
            errors['checkpoint'] = save_state_checkpoint(state_obj, self.out)
        elif self.out and self.stopped:
            errors['checkpoint_note'] = (
                'probe_steps 提前结束：不写最终 checkpoint_out，'
                '只保留周期 checkpoint')
