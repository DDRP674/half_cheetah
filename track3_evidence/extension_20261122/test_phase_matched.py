"""Small invariance checks for gait landmark and matching calculations."""
import numpy as np
from phase_matched import BINS, compare, local_minima, match_steps

minima = local_minima(np.cos(np.arange(200) * 2 * np.pi / 10))
assert len(minima) == 20
assert np.all(np.diff(minima) >= 4)
a = np.tile(np.arange(BINS)[:, None], (1, 6)) / BINS
cycle = (10, 5.1, 10, a, 2.0)
result = compare([[cycle, cycle]], [[cycle, cycle]])
assert result['matched_cycles_per_policy'] == 2
assert result['matched_episodes'] == 1
assert result['eligible_cycles_by_policy'] == [2, 2]
assert np.allclose(result['phase_mean_action_change_l2'][0], result['phase_mean_action_change_l2'][1])
assert np.allclose(result['phase_harmonic_power'][0], result['phase_harmonic_power'][1])
assert result['uninterpolated_mean_cycle_l2'] == [2., 2.]
missing = compare([[]], [[cycle]])
assert missing['matched_cycles_per_policy'] == 0 and missing['mean_action_change_l2'] is None
assert missing['eligible_cycles_by_policy'] == [0, 1]
steps=[(np.array([1,1,2]),np.array([2.,4.,7.]))]
t=match_steps(steps,steps)
assert t['matched_step_mass_per_group']==3 and t['mean_l2_by_policy']==[13/3,13/3]
print('Phase landmark and identical-cycle invariance checks passed.')
