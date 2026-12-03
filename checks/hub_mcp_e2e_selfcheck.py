"""List and invoke the same EL tools through the real MCP transport."""
import asyncio
import json
import math
import sys
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mecha.authority import Mode
from mecha_v2.bridge import V2Bridge
from src.v2_bind import start_monitor_endpoint
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def roundtrip(url, monitor_port):
    async with streamable_http_client(url) as streams:
        async with ClientSession(*streams[:2]) as session:
            await session.initialize()
            listed = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert {"fit_entropy", "read_spec", "submit_group"} <= listed.keys(), listed.keys()
            assert {"system", "solve"} <= listed["run_sim"].input_schema["properties"].keys()

            async def call(name, **args):
                result = await session.call_tool(name, args)
                data = json.loads("".join(block.text for block in result.content if block.type == "text"))
                assert not getattr(result, "is_error", getattr(result, "isError", False)), data
                assert data["ok"], data
                return data

            await call("set_config", key="field.B_gauss", value=21.7)
            system = {"field.B_gauss": 0., "dynamic.time_ns": {"end": 100., "samples": 5},
                      "dynamic.decay_index": 1}
            solve = {"dynamic.method": "mixed", "solve.FULL_COUPLINGS": True,
                     "groups.list": [{"n": 60, "l": 0, "j": .5, "ms": [-.5]},
                                     {"n": 60, "l": 1, "j": .5, "ms": [.5]}]}
            levels = await call("query_levels", system=system, solve=solve)
            lower, upper = levels["states"]
            system["dynamic.psi_single"] = lower["key"]
            system["dynamic.waves_single"] = [{
                "name": "sigma", "type": "exact", "pol": "σ+",
                "freq_mhz": upper["E_mhz"] - lower["E_mhz"],
                "a_plus": {"re": [[0., 0.], [3., 0.]], "im": [[0., 0.], [4., 0.]]},
                "env": ["square", 0., 0., 1., 200.],
            }]
            preview = await call("preview_run", system=system, solve=solve)
            drive, = preview["driven"]
            assert drive["src"] == lower["label"] and drive["tgt"] == upper["label"], drive
            assert drive["rabi_mhz"] == 5. and math.isclose(drive["phase_rad"], math.atan2(4, 3)), drive
            run = await call("run_sim", system=system, solve=solve)
            assert run["method"] == "mixed" and run["n_t"] == 5, run
            assert run["final_top_pop"][upper["label"]] > .9999, run
            spec = await call("read_spec", run_id=run["run_id"], split=True)
            assert spec["spec"] == {"system": system, "solve": solve}, spec
            batched = await call("run_actions", actions=[{"op": "preview_run"}, {"op": "run"}],
                                 system=system, solve=solve, pick=["n_couplings", "run_id", "n_t"])
            assert batched["steps"][0]["output"]["n_couplings"] == 1, batched
            assert batched["steps"][1]["output"]["n_t"] == 5, batched
            group = await call("submit_group", points=[{"x": 1.}], system=system, solve=solve)
            assert group["state"] == "queued", group
            with closing(HTTPConnection("127.0.0.1", monitor_port, timeout=5)) as http:
                http.request("GET", "/api/run-groups")
                response = http.getresponse()
                assert response.status == 200, response.status
                manifest, = json.load(response)["groups"]
                assert manifest["id"] == group["group_id"], manifest
            for _ in range(240):
                manifest = await call("read_group", group_id=group["group_id"])
                if manifest["state"] in ("done", "failed", "cancelled"):
                    break
                await asyncio.sleep(.1)
            assert manifest["state"] == "done", manifest
            config = (await call("read_config"))["config"]
            assert config["field.B_gauss"] == 21.7 and "groups.list" not in config, config
            return await manybody_roundtrip(call)


async def manybody_roundtrip(call):
    gs = {"dynamic.mode": 2, "manybody.want": "gs", "manybody.eq_backend": "ed"}
    arc = dict(source="lattice", lattice="checkerboard_coplanar", a_um=9, nm=4, nn=7,
               h_over_a=1.32, periodic=[True, True], sublattices={
                   "A": dict(g=[60, 0, .5, .5], r=[60, 1, 1.5, 1.5], delta_mhz=.49),
                   "B": dict(g=[60, 0, .5, -.5], r=[60, 1, 1.5, -.5], delta_mhz=-.49)},
               arc=dict(B_gauss=46, n_window=3, r_cut_um=27, terms=["I1", "I2"]))
    preview = await call("preview_run", system={**gs, "manybody.build": arc,
                                                "manybody.charge_sector": 7, "manybody.n_eig": 4})
    assert preview['n_atoms'] == 28 and preview['dim'] == 1184040, preview
    assert preview['n_images'] and preview['terms'] == ['I1', 'I2'] and preview['n_eig'] == 4
    built = await call('build_calib', build=arc)
    assert built['build_receipt']['fingerprint'] == preview['fingerprint'], built

    n = 16
    calib = dict(atoms=[dict(pos=[i, 0, 0]) for i in range(n)],
                 pairs=[dict(i=i, j=(i+1) % n, J=[.6, .19], V=.15) for i in range(n)])
    config = {**gs, 'manybody.calib': calib, 'manybody.charge_sector': 4,
              'manybody.n_eig': 4, 'manybody.mps_order': list(range(n))}
    run = await call('run_sim', system=config)
    assert len(run['evals']) == 4 and run['gap2'] >= 0 and run['dim'] == 1820, run
    assert 'manybody.mps_order' in ' '.join(run['warnings']), run
    stored = await call('read_spec', run_id=run['run_id'], split=True, expanded=True)
    assert stored['calibration']['calib']['pairs'][0]['J'] == [.6, .19], stored
    assert (await call('run_sim', **stored['spec']))['evals'] == run['evals']

    model = dict(source='lattice', lattice='checkerboard_bilayer', a_um=1, h_over_a=.7,
                 torus=dict(L1=[1, -1], L2=[1, 1]), sublattices={'A': {}, 'B': {'delta_mhz': -.2}},
                 shells=[{'from': 'A', 'to': 'A', 'step': [1, -1], 'J': -.5},
                         {'from': 'A', 'to': 'B', 'step': [1, 0], 'J': [.8, -.1]},
                         {'from': 'A', 'to': 'B', 'step': [0, 1], 'J': [.2, .4]}])
    band = {**gs, 'manybody.build': model, 'manybody.charge_sector': 1}
    zero = await call('run_sim', system=band)
    pi = await call('run_sim', system={**band, 'manybody.twist': {'theta1_rad': math.pi}})
    assert abs(zero['E0']-pi['E0']) > .1, (zero['E0'], pi['E0'])
    job = await call('submit_job', system={**band, 'manybody.twist_grid': {'shape': [11, 11], 'rank': 1}})
    status = await call('read_job', run_id=job['run_id'], wait_s=30)
    assert status['state'] == 'done', status
    grid = status['result']['twist_grid']
    assert len(grid['evals']) == len(grid['evals'][0]) == 11 and 'bands' in grid
    group = await call('submit_group', system={**band, 'manybody.calib': calib}, axes=[
        {'key': 'manybody.build', 'path': ['h_over_a'], 'values': [.7, .9]},
        {'key': 'manybody.delta_mhz', 'values': [{'A': .05}, {'B': -.05}]},
    ])
    for _ in range(450):
        manifest = await call('read_group', group_id=group['group_id'])
        if manifest['state'] in ('done', 'failed', 'cancelled'):
            break
        await asyncio.sleep(.1)
    assert manifest['state'] == 'done' and len(manifest['points']) == 4, manifest
    spec = await call('read_spec', run_id=manifest['points'][-1]['run_id'], expanded=True)
    assert len(spec['calibration']['calib']['atoms']) == 2 and spec['spec']['manybody.build']['h_over_a'] == .9
    cylinder_model = dict(arc, lattice='checkerboard_bilayer', h_over_a=1.02)
    cylinder = {**band, 'manybody.build': cylinder_model, 'manybody.eq_backend': 'idmrg',
                'manybody.cylinder': {'L_y': 2},
                'manybody.idmrg': {'cut': 0}, 'manybody.chi_sweep': [4, 8], 'manybody.max_sweeps': 4}
    job = await call('submit_job', system=cylinder)
    for _ in range(24):
        status = await call('read_job', run_id=job['run_id'], wait_s=5)
        if status['state'] in ('done', 'failed', 'cancelled'):
            break
    assert status['state'] == 'done', status
    results = status['result']
    assert math.isclose(results['density'], .25) and len(results['chi_sweep']) == 2, results
    assert math.isclose(sum(results['chi_sweep'][-1]['schmidt']['weights']), 1.)
    stored_cylinder = await call('read_spec', run_id=job['run_id'], expanded=True)
    assert any(term.get('dx', 0) for term in stored_cylinder['calibration']['idmrg']['terms'])
    return run['run_id'], run['evals'], built['build_receipt']['fingerprint']


async def reopened(url, previous):
    async with streamable_http_client(url) as streams:
        async with ClientSession(*streams[:2]) as session:
            await session.initialize()
            async def read(name, **params):
                out = await session.call_tool(name, params)
                return json.loads(out.content[0].text)

            run_id, evals, fingerprint = previous
            cfg = (await read('read_config'))['config']
            assert len(cfg['manybody.calib']['atoms']) == 28 and cfg['field.B_gauss'] == 21.7
            preview = await read('preview_run', system={**cfg, 'dynamic.mode': 2,
                                 'manybody.want': 'gs', 'manybody.charge_sector': 7})
            assert preview['fingerprint'] == fingerprint, preview
            assert (await read('read_job', run_id=run_id))['result']['evals'] == evals


def main():
    with TemporaryDirectory(prefix=".el-mcp-", dir=ROOT) as folder:
        bridge = V2Bridge.for_shared(el_root=ROOT, data_root=folder, mode=Mode.AI)
        try:
            port_file = Path(folder) / ".mcp-port"
            host, port = bridge.serve_mcp(port_file=port_file)
            bridge._monitor_endpoint = start_monitor_endpoint(bridge)
            assert port_file.read_text().strip() == str(port)
            previous = asyncio.run(roundtrip(host.url, bridge._monitor_endpoint.port))
            assert any(e.target == "field.B_gauss" for e in bridge.history.events())
        finally:
            bridge.close()
        assert not port_file.exists()
        bridge = V2Bridge.for_shared(el_root=ROOT, data_root=folder, mode=Mode.AI)
        try:
            host, _ = bridge.serve_mcp(port_file=port_file)
            asyncio.run(reopened(host.url, previous))
        finally:
            bridge.close()
    print("[PASS] MCP exposes and executes shared run commands, replay inputs and isolated registry")


if __name__ == "__main__":
    main()
