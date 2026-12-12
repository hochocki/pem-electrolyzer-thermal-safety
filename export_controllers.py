"""Export the tuned parameters of every controller as plain-text (JSON) files in controllers/."""
import json, pickle, glob, os, numpy as np
import td3, nn  # needed to unpickle the agents
def dump(path, obj): json.dump(obj, open(path, 'w'), indent=1)
os.makedirs('controllers/drl_actors', exist_ok=True)
fz = pickle.load(open('fuzzy_best.pkl', 'rb'))['params']
dump('controllers/fuzzy_psi_domain_randomized.json', {'psi': [float(x) for x in fz], 'bounds': [-3, 3],
     'decoding': 'nu=psi, s=|psi|+0.05, a_ij=logistic(psi_13..21)', 'layout': 'psi[0:3] margin centers, [3:6] margin widths, [6:9] power centers, [9:12] power widths, [12:21] consequents'})
fs = pickle.load(open('abc_state_seed0.pkl', 'rb'))['best_params']
dump('controllers/fuzzy_psi_single_condition.json', {'psi': [float(x) for x in fs]})
pi = {}
for k, seed in (('single', 0), ('DR', 1)):     # the instances evaluated in studyB.py and reported in the paper
    d = pickle.load(open(f'pi_abc_{k}_s{seed}.pkl', 'rb'))['decoded']; pi[k] = {a: float(b) for a, b in d.items()}
pi['hand_tuned'] = {'Kp': 0.15, 'Ki': 0.01, 'T_setpoint': 348.15}
dump('controllers/pi_parameters.json', pi)
def actor(a):
    A = a.actor; return {n: getattr(A, n).tolist() for n in ('W1', 'b1', 'W2', 'b2', 'W3', 'b3')}
for f in sorted(glob.glob('agent_*.pkl')):
    d = pickle.load(open(f, 'rb')); a = d['agent'] if isinstance(d, dict) else d
    dump('controllers/drl_actors/' + f.replace('.pkl', '.json'), actor(a))
S = pickle.load(open('stage1_drl_results.pkl', 'rb'))
for (nm, seed), v in S.items():
    dump(f"controllers/drl_actors/{nm.replace('+', '_')}_seed{seed}.json", actor(v['agent']))
print('exported', len(os.listdir('controllers/drl_actors')), 'actors')
