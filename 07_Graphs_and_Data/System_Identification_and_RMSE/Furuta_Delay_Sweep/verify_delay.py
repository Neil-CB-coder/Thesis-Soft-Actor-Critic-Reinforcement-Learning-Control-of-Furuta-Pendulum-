import importlib.util
import json
import pathlib
import sys
import tempfile

import numpy as np

root = pathlib.Path(__file__).resolve().parent
package = root
spec = importlib.util.spec_from_file_location('delay_sweep', package/'delay_sweep.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

cfg = {'theta_zero_count':2832,'theta_direction':-1,
       'alpha_down_count':2924,'alpha_raw_clockwise_sign':1}


def raw_for(profile):
    t = np.arange(10_000, 6_000_000, 10_000, dtype=float)
    sec = t/1e6
    theta = np.full(len(t), 2832.0)
    alpha = 2924 + np.round(4*np.sin(2*np.pi*sec)).astype(float)
    pwm = np.zeros(len(t))
    pwm[(sec >= .75) & (sec < .95)] = 100
    onset = module.SECOND_ONSETS[profile]
    pwm[(sec >= onset) & (sec < onset+.2)] = -100
    return np.column_stack((t, theta, alpha, pwm))


for profile in module.PROFILES:
    raw = raw_for(profile)
    module.check_profile(raw, profile)
    rows = module.canonical(raw, cfg)
    assert len(module.pulse_windows(rows)) == 2
    assert np.sign(rows[:, 5].max()) == 1 and np.sign(rows[:, 5].min()) == -1

wrong = raw_for('short')
wrong[(wrong[:, 0] >= 1_500_000) & (wrong[:, 0] < 1_700_000), 3] = 100
try:
    module.check_profile(wrong, 'short')
except ValueError:
    pass
else:
    raise AssertionError('wrong second-pulse sign was accepted')

for bad, selected in ((raw_for('short'), 'long'), (raw_for('reference')[:499], 'reference')):
    try:
        module.check_profile(bad, selected)
    except ValueError:
        pass
    else:
        raise AssertionError('wrong delay or shortened capture was accepted')

rest = raw_for('short')[:60].copy()
rest[:, 2] = 2924
module.check_rest(rest, cfg)
rest[:, 1] = 2600
try:
    module.check_rest(rest, cfg)
except ValueError:
    pass
else:
    raise AssertionError('off-zero theta rest state was accepted')

with tempfile.TemporaryDirectory(dir=root) as temporary:
    base = pathlib.Path(temporary)
    paths = []
    for profile in module.PROFILES:
        folder = base/profile
        folder.mkdir()
        (folder/'metadata.json').write_text(json.dumps({'profile':profile}))
        rows = module.canonical(raw_for(profile), cfg)
        path = folder/'trial.csv'
        module.write_csv(path, module.FIELDS, rows)
        paths.append(path)
    result = base/'result'
    result.mkdir()
    module.diagnostic_report(result, paths)
    data = json.loads((result/'diagnostics.json').read_text())
    assert [x['profile'] for x in data] == list(module.PROFILES)
    for item, profile in zip(data, module.PROFILES):
        assert abs(item['second_pulse_state']['time_s']-module.SECOND_ONSETS[profile]) < .04
        assert item['second_pulse_state']['velocity_method'].startswith('linear slope')
        assert 45 <= round((item['common_post_pulse_window']['end_s']-
                            item['common_post_pulse_window']['start_s'])/.01) <= 55
    assert all((result/(name+'.png')).exists() for name in module.FIELDS[1:])

firmware = (package/'firmware'/'firmware.ino').read_text()
for marker in ('RUN_SHORT','RUN_REFERENCE','RUN_LONG','READY,DELAY_V1',
               '1500000UL','2000000UL','2500000UL','6000000UL'):
    assert marker in firmware
for stale in ('RUN_POSITIVE','RUN_NEGATIVE','RUN_REVERSED','READY,COUPLED_V3'):
    assert stale not in firmware
print('PASS: three delay schedules, signs/timing, six-second capture, pre-pulse state, common comparison window, plots, and firmware protocol')

