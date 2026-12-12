"""Re-runs the evaluation chain in a temporary copy of this folder and compares with the stored results.
Usage:  python verify_reproduction.py        (about 1-2 minutes on two CPU cores; the stored files are not modified)
"""
import os, sys, shutil, subprocess, tempfile, pickle, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); results = []
def report(name, ok, extra=''):
    results.append(ok); print(f'{name:<58s} {"PASS" if ok else "FAIL"} {extra}', flush=True)
def same(a, b):
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray): return a.shape == b.shape and np.array_equal(a, b)
    return a == b
tmp = tempfile.mkdtemp(prefix='verify_')
for f in glob.glob(os.path.join(HERE, '*.py')) + glob.glob(os.path.join(HERE, '*.pkl')): shutil.copy(f, tmp)
env = dict(os.environ, PYTHONPATH=tmp); env.pop('PYTHONSAFEPATH', None)
def run(script, *args):
    return subprocess.run([sys.executable, script, *args], cwd=tmp, env=env, capture_output=True, text=True)
# 1 controller parameters
sys.path.insert(0, os.path.join(HERE, 'controllers'))
import controller_demo as cd
psi = cd.load('fuzzy_psi_domain_randomized.json')['psi']
ok = all(abs(cd.fuzzy(m, 0.8, psi) - a) < 0.01 for m, a in [(0.0, 0.28), (0.05, 0.48), (0.1, 0.80), (0.3, 0.95)])
pi = cd.load('pi_parameters.json'); dr = pickle.load(open(os.path.join(HERE, 'pi_abc_DR_s1.pkl'), 'rb'))['decoded']
ok &= abs(pi['DR']['Kp'] - dr['Kp']) < 1e-12 and abs(pi['DR']['T_setpoint'] - dr['T_setpoint']) < 1e-9
report('Controller parameters (fuzzy examples, PI-ABC DR = seed 1)', bool(ok))
# 2 DRL json == stored actors
sys.path.insert(0, HERE); import td3, nn
ag = pickle.load(open(os.path.join(HERE, 'agent_relu_seed0_n400.pkl'), 'rb')); ag = ag['agent'] if isinstance(ag, dict) else ag
W = cd.load('drl_actors/agent_relu_seed0_n400.json'); obs = np.array([0.7, 0.8, 0.4])
report('DRL actor JSON equals stored agent (one example)', abs(cd.drl(obs, W) - ag.act(obs)) < 1e-9)
bad = []; n_act = 0
def _chk(name, a):
    global n_act; n_act += 1
    if abs(cd.drl(obs, cd.load(f'drl_actors/{name}.json')) - a.act(obs)) > 1e-9: bad.append(name)
for f in sorted(glob.glob(os.path.join(HERE, 'agent_*.pkl'))):
    a = pickle.load(open(f, 'rb')); _chk(os.path.basename(f)[:-4], a['agent'] if isinstance(a, dict) else a)
for (nm, sd), v in pickle.load(open(os.path.join(HERE, 'stage1_drl_results.pkl'), 'rb')).items():
    _chk(f"{nm.replace('+', '_')}_seed{sd}", v['agent'])
report(f'All {n_act} DRL actor JSON files equal the stored agents', not bad and n_act == 23, str(bad) if bad else '')
# 2b stored fuzzy controllers: design fitness reproduced exactly with the documented design conditions
sys.path.insert(0, tmp); os.chdir(tmp)
import optimize_fuzzy as of
for design, f, key in (('DR', 'fuzzy_best.pkl', 'fit'), ('single', 'abc_state_seed0.pkl', 'best_fit')):
    d = pickle.load(open(os.path.join(tmp, f), 'rb')); of.set_design(design)
    pr = d['params'] if 'params' in d else d['best_params']
    report(f'Design fitness of stored fuzzy controller ({design}) reproduced', abs(float(of.fitness(pr)) - float(d[key])) < 1e-9, f'{float(d[key]):.6f}')
os.chdir(HERE)
# 3 main comparison, noise/step tests, boundary check
before = {f: pickle.load(open(os.path.join(HERE, f), 'rb')) for f in ('studyB_base.pkl', 'studyB_noise_step.pkl', 'inv_check.pkl')}
for script, name, out in (('studyB.py', 'Main comparison (Tables 5, Figure 2 data)', 'studyB_base.pkl'),
                          ('studyB2.py', 'Sensor noise and cooling step (Table 6)', 'studyB_noise_step.pkl'),
                          ('inv_check.py', 'Boundary admissibility (Table 7)', 'inv_check.pkl')):
    r = run(script); ok = r.returncode == 0 and same(pickle.load(open(os.path.join(tmp, out), 'rb')), before[out])
    report(name, ok, '' if ok else r.stderr[-200:])
# 4 closed-loop stability
r = subprocess.run([sys.executable, os.path.join(HERE, 'controllers', 'stability_check.py')], capture_output=True, text=True, cwd=os.path.join(HERE, 'controllers'))
L = float(r.stdout.split('=')[1].split('W/K')[0]); report('Closed-loop stability check (L about 0.13, PI-ABC 0)', r.returncode == 0 and 0.12 < L < 0.135 and r.stdout.count('0.0000') == 2, f'L = {L:.3f}')
# 5 optimizer runs end to end (tiny budget)
r = run('optimize_fuzzy.py', '2', '4', '97'); report('ABC optimizer for the fuzzy controller runs end to end (2 iterations)', r.returncode == 0 and os.path.exists(os.path.join(tmp, 'fuzzy_best_rerun_DR.pkl')), '' if r.returncode == 0 else r.stderr[-200:])
shutil.rmtree(tmp, ignore_errors=True)
print('\nOVERALL:', 'PASS' if all(results) else 'FAIL'); sys.exit(0 if all(results) else 1)
