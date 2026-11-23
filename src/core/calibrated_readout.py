"""Binary measurement from calibrated conditional bright probabilities."""
import numpy as np


class CalibratedReadout:
    @classmethod
    def from_external(cls, external, *, thermal_rr=False):
        spec = external.get('calibrated_readout')
        if spec is None:
            return None
        if not isinstance(spec, dict):
            raise ValueError('dynamic.external.calibrated_readout 须为字典')
        source = spec.get('source')
        if not isinstance(source, str) or source not in ('recapture', 'detector'):
            raise ValueError('calibrated_readout.source 须为 recapture 或 detector')
        if thermal_rr and source != 'recapture':
            raise ValueError('thermal_rr 的 calibrated_readout.source 须为 recapture')
        if not thermal_rr and external.get(source) is None:
            raise ValueError('calibrated_readout.source=%s 需要配置 dynamic.external.%s'
                             % (source, source))
        return cls(source, cls._rate(spec, 'bright_if_event', None),
                   cls._rate(spec, 'bright_if_no_event', 0.))

    @staticmethod
    def _rate(spec, key, default):
        message = 'calibrated_readout.%s 须为 [0,1] 内的判亮概率' % key
        try:
            value = float(spec.get(key, default))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(message) from None
        if not 0. <= value <= 1.:
            raise ValueError(message)
        return value

    def __init__(self, source, bright_if_event, bright_if_no_event):
        self.source = source
        self.bright_if_event = bright_if_event
        self.bright_if_no_event = bright_if_no_event

    def evaluate(self, probability, stderr):
        # Allow rounding near the endpoints of probabilities computed on the grid.
        probability = np.asarray(probability, dtype=float)
        if not np.all(np.isfinite(probability) & (probability >= -1e-6)
                      & (probability <= 1. + 1e-6)):
            raise ValueError('calibrated_readout 的物理事件概率超出 [0,1]')
        p = np.clip(probability, 0., 1.)
        a, b = self.bright_if_event, self.bright_if_no_event
        return dict(source=self.source, bright_if_event=a, bright_if_no_event=b,
                    event_probability=p, bright_probability=a*p + b*(1. - p),
                    bright_stderr=None if stderr is None else abs(a - b)*stderr)
