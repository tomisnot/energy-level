"""Real small-system AI runs and bounded, identity-preserving Web projections."""
import json
from contextlib import ExitStack
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from mecha.surface import ExecutionContext
from mecha_v2.engine import ElEngine
from mecha_v2.bridge import V2Bridge
from mecha.authority import Mode
from mecha_v2.card_projection import input_view
from mecha_v2.visualization import (project_result, project_input_view,
                                    sampled_indices, MAX_LINKS)
from src.core import protocol
from src.core.manybody import runspec_mb
from src.core.manybody.results import describe_result


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.cal=dict(atoms=[dict(id=i,pos=[6.*(i%2),6.*(i//2),0.]) for i in range(3)],
                      pairs=[])
        self.spec={'dynamic.mode':2,'dynamic.time_ns': {'end': 3., 'samples': 17},
            'manybody.solver':'ed','manybody.return_state':True,
            'manybody.calib':{'atoms':[dict(id=a['id'],pos=a['pos'],Omega_mhz=1.+i,
                                           delta_mhz=.1*i)
                                      for i,a in enumerate(self.cal['atoms'])],
                              'pairs':[]},
            'manybody.loops':[[0,1,2]]}

    def test_real_ai_to_card_and_artifact(self):
        engine=ElEngine.__new__(ElEngine)
        engine._protocol=protocol; engine._cache=None; engine._pool=None
        with tempfile.TemporaryDirectory() as folder, ExitStack() as cleanup:
            engine._el_root=Path(folder)
            engine._schema = engine._build_schema()
            bridge = V2Bridge._assembled(el_root=Path(folder), data_root=folder,
                data_dir_name='.mecha', mode=Mode.OPEN, engine=engine, cache=None)
            cleanup.callback(bridge.close)
            for want in ('','gs','thermal','dos'):
                spec=dict(self.spec,**{'manybody.want':want,'manybody.eq_backend':'ed',
                    'manybody.betas':[.1,.3,1.], 'manybody.return_state':want in ('','gs')})
                out=engine.run(spec,context=ExecutionContext())
                self.assertTrue(out['ok'],out)
                detail=bridge.runs.read_view(out['run_id'])
                view=detail['visualization']
                self.assertEqual(len(view['sites']),3)
                self.assertTrue(view['artifact_available'])
                _,raw=bridge.ops.load_artifact(out['artifact_id'])
                self.assertIn('data_schema',raw)
                ds={d['id']:d for d in view['datasets']}
                if not want:
                    self.assertEqual(ds['pops_atom']['x'],raw['t'].tolist())
                    np.testing.assert_allclose(ds['pops_atom']['values'],raw['pops_atom'])
                    self.assertIn('entropy_partition',ds)
                    self.assertEqual(ds['entropy_partition']['part_a'],[0])
                    self.assertIn('local_bloch',ds)
                    self.assertEqual(ds['observables.link_corr']['kind'],'links')
                elif want=='thermal':
                    self.assertEqual(ds['E']['x'],[.1,.3,1.])
                elif want=='dos':
                    self.assertEqual(ds['rho']['kind'],'curve')
                    self.assertEqual(ds['rho']['x'][0],float(raw['energies'][0]))
                json.dumps(view,allow_nan=False)
                model=detail['model']
                if not want:      # 含时演化：缺省初态是 |g…g⟩
                    self.assertEqual(model['initial_sz'],[1.0,1.0,1.0])
                    self.assertEqual(model['initial_label'],'|g…g⟩')
                else:             # 基态/热力学不吃初态 ⇒ 不显示，也不该有 σᶻ 视图
                    self.assertIsNone(model['initial_label'])
                    self.assertNotIn('initial_sz',model)
            poll=bridge.runs.list()
            self.assertEqual(len(poll),4)
            self.assertTrue(all(any(ref['kind'] == 'el_visualization' for ref in r['result_refs']) for r in poll))
            self.assertNotIn('datasets',json.dumps(poll))
            # A build failure creates exactly one additional, failed card.
            with self.assertRaises(Exception):
                engine.run(dict(self.spec,**{'manybody.calib':{'atoms':[], 'pairs':[]}}),
                           context=ExecutionContext())
            self.assertEqual(len(bridge.runs.list()),5)
            self.assertEqual(bridge.runs.list()[0]['status'],'failed')


    def test_single_body_levels_curves_and_algorithm(self):
        """单体：能级图 + 逐能级布居曲线 + 算法参数，三者都要**真**出现。"""
        from src.core.run_model import elementary_model
        from src.core.atomic_levels import state_key
        from src.core.result_schema import describe_elementary
        states=[dict(kind='mJ',n=5,l=0,j=0.5,m=+0.5,E_mhz=0.0,label='5S1/2'),
                dict(kind='mJ',n=6,l=1,j=1.5,m=+0.5,E_mhz=7.13e8,label='6P3/2'),
                dict(kind='mJ',n=60,l=0,j=0.5,m=+0.5,E_mhz=1.009e9,label='60S1/2')]
        params={'dynamic.waves_single':[dict(
            name='420 蓝',freq_mhz=7.13e8,intensity_mwcm2=1.5e4,pol='π',offset_ns=0.0,
            env=['gauss',1650.0,300.0,1.0],elliptical=None,space=None,
            drive=dict(g=state_key(states[0]),e=state_key(states[1])))]}
        model=elementary_model(params,states,False)
        t=np.linspace(0.,3000.,301)
        run=dict(kind='single',nbody='single',two_body=False,method='grid2',
                 t=t,states=states,model=model,
                 decays=[dict(**{'from':1,'to':0,'gamma_mhz':8.475})])
        raw=dict(t=t,pops=np.stack([np.full(301,.7),np.linspace(0,.3,301),
                                    np.zeros(301)],axis=1),states=states,
                 loss=np.zeros(301),
                 observables=dict(z_mean_um=np.linspace(0.,1.,301)))
        describe_elementary(raw,model)
        self.assertIn('observables.z_mean_um',raw['data_schema']['quantities'])
        view=project_result(run,raw)
        ds={d['id']:d for d in view['datasets']}
        # ① 能级图：能级行 + 驱动边（i→j 已解析，不是猜的）
        self.assertIn('levels',ds)
        self.assertEqual(len(ds['levels']['levels']),3)
        self.assertEqual([e['i'] for e in ds['levels']['drives']],[0])
        self.assertEqual([e['j'] for e in ds['levels']['drives']],[1])
        self.assertEqual(ds['levels']['levels'][0]['E_rel_mhz'],0.0)
        # ② 逐能级布居曲线（单体要看得见振荡，不是只有末态柱）
        self.assertIn('pops.curve.0',ds)
        self.assertEqual(ds['pops.curve.0']['kind'],'curve')
        self.assertEqual(ds['pops.curve.0']['x'],t[sampled_indices(301)].tolist())
        # ③ 外态观测量不再静默丢弃
        self.assertIn('observables.z_mean_um',ds)
        self.assertEqual(ds['observables.z_mean_um']['kind'],'curve')
        # ④ 算法参数块：引擎名 + 声明过的数值口径
        alg=project_input_view(run,{'solve.N_XYZ': 32, 'solve.DT_NS': .5,
                                    'dynamic.external':dict(box_um=[-1., 1.], n_traj=4,
                                                            thermal_K=3.7e-6)})['algorithm']
        self.assertEqual(alg['name'],'grid2')
        labels=[p['label'] for p in alg['params']]
        for want in ('引擎','时长','采样点','外态网格','步长上限','轨迹','初态温度'):
            self.assertIn(want,labels)
        # ⑤ 多体页不生成能级视图（内容层面的差别，不是数据结构层面）
        many_run=dict(kind='many-time',nbody='many',model=dict(kind='many-time',atoms=[],pairs=[]))
        self.assertNotIn('levels',{d['id'] for d in
                         project_result(many_run,dict(t=t,pops=np.zeros((301,3)),
                                                     states=states))['datasets']})

    def test_run_card_role_labels(self):
        from mecha_v2.card_projection import _psi0_role, _want_label
        self.assertEqual(_want_label({'want':'gs'}),'基态')
        self.assertEqual(_want_label({'want':'thermal'}),'有限温热力学')
        self.assertEqual(_want_label({'nbody':'many','method':'ed'}),'含时演化')
        # 基态/热力学不吃初态 ⇒ 卡片不该摆“初态”这一行
        self.assertEqual(_psi0_role({'equilibrium':True,'want':'gs','method':'ed'}),'none')
        self.assertEqual(_psi0_role({'equilibrium':True,'want':'thermal','method':'ed'}),'none')
        # DMRG 的初态只作初始猜测
        self.assertEqual(_psi0_role({'equilibrium':True,'want':'gs','method':'dmrg',
                                     'psi0':{'kind':'mps'}}),'warm_start')
        # 源态谱的 |0⟩ 是真源态；实时演化总有初态
        self.assertEqual(_psi0_role({'equilibrium':True,'want':'spectrum','psi0':'gr'}),'physical')
        self.assertEqual(_psi0_role({'nbody':'many','method':'ed'}),'physical')

    def test_initial_sigma_z_any_state(self):
        from src.core.manybody.state import initial_sigma_z
        # 直积态
        np.testing.assert_allclose(initial_sigma_z('|grg>',3),[1,-1,1])
        # 叠加/纠缠态也能给出逐点均值，而不是猜一个直积态
        vec=np.zeros(8,complex);vec[0]=1/np.sqrt(2);vec[7]=1/np.sqrt(2)
        np.testing.assert_allclose(initial_sigma_z(vec,3),[0,0,0],atol=1e-12)
        # ground 需要求解器，展示层必须明确“不可用”
        self.assertIsNone(initial_sigma_z('ground',3))

    def test_complex_missing_and_exact_count_histogram(self):
        raw=describe_result(dict(t=np.array([0.,1.,9.]),pops_atom=np.ones((3,3))*.5,
            observables=dict(phase=np.array([[np.nan,0.,1.]]*3),
                link_corr=np.array([[1+2j],[2-3j],[0j]]),link_pairs=[[0,2]]),
            jump_counts=np.array([0,0,2,2,2,7])),self.cal)
        view=project_result({},raw)
        ds={d['id']:d for d in view['datasets']}
        self.assertIsNone(ds['observables.phase']['values'][0][0])
        self.assertEqual(ds['observables.link_corr']['imaginary'],[[2.],[-3.],[0.]])
        self.assertEqual(ds['jump_counts']['x'],[0.,2.,7.])
        self.assertEqual(ds['jump_counts']['values'],[2.,3.,1.])
        json.dumps(view,allow_nan=False)

    def test_basis_identity_and_sampling(self):
        # Sector indices are full-space identities, not vector column numbers.
        raw=dict(vec=np.array([.6,.8j]),basis=dict(indices=np.array([3,6])),
                 sites=[dict(site_id=i,pos=[i,0,0]) for i in range(3)])
        ds=project_result({},raw)['datasets'][0]
        self.assertEqual(ds['codes'],['6','3'])
        raw['basis']['indices']=np.array([2**60+1,2**60+2])
        self.assertEqual(project_result({},raw)['datasets'][0]['codes'][0],str(2**60+2))
        ids=sampled_indices(10001)
        self.assertEqual((int(ids[0]),int(ids[-1])),(0,10000))
        self.assertLessEqual(len(ids),160)
        n=50
        matrix=np.ones((n,n));matrix[2,3]=matrix[3,2]=10.
        view=project_result({},dict(corr=matrix,sites=[dict(pos=[i,0,0]) for i in range(n)]))
        links=next(d for d in view['datasets'] if d['id']=='corr')
        self.assertEqual(len(links['edges']),MAX_LINKS)
        self.assertIn([2,3],links['edges'])
        self.assertIn('最强',links['sampling'])

    def test_beta_site_projection_and_uncertainty(self):
        raw=describe_result(dict(betas=np.array([.2,1.]),n_atom=np.array([[.1,.2,.3],[.4,.5,.6]]),
            E=np.array([-3.,-4.]),E_err=np.array([.1,.2]),average_sign=np.array([1.,.9]),
            samples=np.array([10,20])),self.cal)
        ds={d['id']:d for d in project_result({},raw)['datasets']}
        self.assertEqual(ds['n_atom']['kind'],'sites')
        self.assertEqual(ds['n_atom']['axis'],'beta')
        self.assertEqual(ds['E']['stderr'],[.1,.2])
        self.assertEqual(ds['average_sign']['x'],[.2,1.])

    def test_browser_budget_is_visible_and_does_not_replace_missing_data(self):
        raw=describe_result(dict(t=np.array([0.,1.,9.]),
            pops_atom=np.ones((3,3))*.5,S=np.array([0.,np.nan,.4])),self.cal)
        with patch('mecha_v2.visualization.MAX_CELLS',6):
            view=project_result({},raw)
        ds={d['id']:d for d in view['datasets']}
        self.assertEqual(ds['pops_atom']['x'],[0.,9.])
        self.assertNotIn('S',ds)
        self.assertTrue(any('预算' in note for note in view['notes']))

    def test_pauli_strings_projection(self):
        vals = np.array([[.5 + .5j, -.2j], [.6 + .1j, -.1j], [.7 + 0j, .3j]])
        raw = describe_result(dict(
            t=np.array([0., 1., 2.]),
            observables=dict(pauli_strings=vals,
                             pauli_string_labels=['z@0', 'x@0 x@1'])), self.cal)
        ds = {d['id']: d for d in project_result({}, raw)['datasets']}
        first = ds['observables.pauli_strings.0']
        self.assertEqual(first['kind'], 'curve')
        self.assertEqual(first['x'], [0., 1., 2.])
        self.assertEqual(first['label'], 'Pauli 串期望 · z@0')
        self.assertAlmostEqual(first['values'][0], .5)
        self.assertAlmostEqual(first['imaginary'][0], .5)
        self.assertEqual(ds['observables.pauli_strings.1']['label'],
                         'Pauli 串期望 · x@0 x@1')
        json.dumps(project_result({}, raw), allow_nan=False)

    def test_generic_itemized_projection(self):
        vals = np.array([[.5, .2], [.6, .3], [.7, .4]], complex)
        raw = describe_result(dict(
            t=np.array([0., 1., 2.]),
            observables=dict(custom_strings=vals,
                             custom_string_labels=['a', 'b'])), self.cal)
        raw['data_schema']['quantities']['observables.custom_strings'] = dict(
            quantity='custom', axes=['time', 'item'], unit='1',
            items=dict(labels='observables.custom_string_labels'))
        ds = {d['id']: d for d in project_result({}, raw)['datasets']}
        self.assertTrue(ds['observables.custom_strings.0']['label'].endswith(' · a'))
        self.assertEqual(ds['observables.custom_strings.1']['x'], [0., 1., 2.])

    def test_input_view_segments(self):
        run = dict(nbody='many', n_atoms=2, t=[0., 1.],
                   Om=np.array([0., 0.], complex), delta=np.array([0., 0.]),
                   segments=[dict(t0=0., Om=[0.5, 0.5], delta=[0., 0.]),
                             dict(t0=.5, Om=[0., 0.], delta=[.2, .2])],
                   engine_kwargs=dict(pauli_strings=[[[0, 'x']], [[1, 'z']]]))
        view = project_input_view(run, {})
        self.assertEqual(view['drive']['kind'], 'segments')
        self.assertEqual(view['drive']['n_segments'], 2)
        self.assertEqual([s['t0'] for s in view['drive']['segments']], [0., .5])
        self.assertEqual(view['observables']['pauli_count'], 2)
        self.assertEqual(len(view['drives_preview']), 4)
        card = input_view(run, {})
        self.assertEqual(card['drive']['n_segments'], 2)
        self.assertEqual(card['observables']['pauli_count'], 2)

    def test_projection_failure_does_not_fail_physics(self):
        from mecha_v2.results import CardStore
        rid = 'run-' + 'a'*16
        with tempfile.TemporaryDirectory() as folder:
            cards = CardStore(folder)
            cards.begin(rid, {})
            with patch('mecha_v2.results.project_result',side_effect=ValueError('bad plot metadata')):
                self.assertFalse(cards.publish(rid, dict(ok=True), dict(t=[0.,1.])))
            detail = cards.read_card(rid)
            self.assertTrue(detail['summary']['ok'])
            self.assertIsNone(detail['visualization'])
            self.assertEqual(detail['preview']['status'], 'projection_failed')
            self.assertEqual(detail['preview']['message'], 'bad plot metadata')


if __name__=='__main__':
    unittest.main()
