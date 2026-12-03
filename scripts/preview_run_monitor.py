"""Serve real, small EL results through an isolated mecha cockpit for visual QA."""
import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mecha.authority import Mode
from mecha.surface import ExecutionContext
from mecha_v2.bridge import V2Bridge
from src.v2_bind import start_monitor_endpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=0)
    args = parser.parse_args()
    atoms = [dict(id=i, pos=[6.*(i%3), 6.*(i//3), 0.],
                  Omega_mhz=1.1+.1*i, Omega_phase_rad=i*.5, delta_mhz=.2*(i-2))
             for i in range(6)]
    pairs = [dict(i=i, j=i+1, J=.3) for i in range(5)]
    config = {'dynamic.mode': 2, 'dynamic.time_ns': {'end': 1200., 'samples': 121},
              'manybody.calib': dict(atoms=atoms, pairs=pairs),
              'manybody.solver': 'ed', 'manybody.loops': [[0, 1, 4, 3], [1, 2, 5, 4]]}
    with tempfile.TemporaryDirectory(prefix='el-visual-preview-') as folder:
        bridge = V2Bridge.for_gui(el_root=ROOT, data_root=folder, mode=Mode.OPEN)
        try:
            server = start_monitor_endpoint(bridge, port=args.port, static_root=ROOT/'web'/'run_monitor')
            try:
                print(f'REAL_RUN_PREVIEW={server.url}/', flush=True)
                for want, reason in [('gs', '六原子 · 基态分布'), ('thermal', '六原子 · 有限温扫描'),
                                     ('dos', '六原子 · 态密度'), ('', '六原子 · 相干演化与关联')]:
                    request = dict(config, **{'manybody.want': want, 'manybody.eq_backend': 'ed',
                        'manybody.betas': [.1, .2, .5, 1., 2.], 'manybody.return_state': want in ('', 'gs')})
                    result = bridge._engine.run(request, context=ExecutionContext(), reason=reason)
                    print(reason, result['ok'], result['run_id'], flush=True)
                input('按回车关闭预览。\n')
            finally:
                server.stop()
        finally:
            bridge.close()


if __name__ == '__main__':
    main()
