"""Coupled identification and validation. No hardware opens during offline commands."""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ['time', 'theta', 'alpha', 'theta_dot', 'alpha_dot', 'input']
PROFILES = {
    'short': ('RUN_SHORT', [100, -100]),
    'reference': ('RUN_REFERENCE', [100, -100]),
    'long': ('RUN_LONG', [100, -100]),
}
SECOND_ONSETS = {'short': 1.5, 'reference': 2.0, 'long': 2.5}
RECORD_SECONDS = 6.0


def config():
    return json.loads((ROOT / 'config.json').read_text())


def save_config(c):
    (ROOT / 'config.json').write_text(json.dumps(c, indent=2) + '\n')


def wrapped_count(delta):
    return (np.asarray(delta) + 2048) % 4096 - 2048


def raw_angles(raw, c):
    if c['alpha_down_count'] is None or c['alpha_raw_clockwise_sign'] not in (-1, 1):
        raise ValueError('Run calibrate first; alpha reference/sign are unknown.')
    theta = np.unwrap(wrapped_count(raw[:, 1] - c['theta_zero_count']) * 2*np.pi/4096)
    theta *= c['theta_direction']
    alpha = np.pi + c['alpha_raw_clockwise_sign'] * np.unwrap(
        wrapped_count(raw[:, 2] - c['alpha_down_count']) * 2*np.pi/4096)
    return theta, alpha


def velocities(t, values):
    # Same finite difference + causal low-pass operation for measured and
    # simulated outputs. These filtered signals are for reporting, not qvel.
    derivative = np.gradient(values, t, edge_order=2)
    filtered = derivative.copy()
    rc = 1/(2*np.pi*15)
    for i in range(1, len(t)):
        dt = t[i]-t[i-1]
        filtered[i] = filtered[i-1] + dt/(rc+dt)*(derivative[i]-filtered[i-1])
    return filtered


def write_csv(path, names, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(names); writer.writerows(rows)


def canonical(raw, c):
    t = (raw[:, 0] - raw[0, 0])*1e-6
    th, al = raw_angles(raw, c)
    return np.column_stack((t, th, al, velocities(t, th), velocities(t, al), raw[:, 3]/255))


def load(path):
    with path.open() as f:
        if f.readline().strip().split(',') != FIELDS:
            raise ValueError(f'{path}: unexpected column convention')
    r = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if r.shape[1] != 6 or len(r) < 100 or not np.isfinite(r).all():
        raise ValueError('Invalid or too-short dataset')
    if not np.all(np.diff(r[:, 0]) > 0) or np.max(np.diff(r[:, 0])) > .05:
        raise ValueError('Nonmonotonic timestamps or sample gaps >50 ms')
    if np.max(np.abs(r[:, 5])) > 1 or not np.any(r[:, 5] != 0):
        raise ValueError('Expected at least one nonzero normalized input pulse')
    r[:, 0] -= r[0, 0]
    return r


def port():
    import serial
    s = serial.Serial(config()['serial_port'], 115200, timeout=.3)
    time.sleep(2); s.reset_input_buffer()
    return s


def capture(s, command, seconds, on_row=None, expected_begin=None):
    rows = []; reason = None
    began = expected_begin is None
    s.reset_input_buffer(); s.write((command+'\n').encode()); s.flush()
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            line = s.readline().decode(errors='replace').strip()
            if line.startswith('BEGIN,'):
                if expected_begin is not None and line != 'BEGIN,'+expected_begin:
                    raise ValueError('Firmware acknowledged the wrong test: '+line)
                began = True
                continue
            if line.startswith('STOP,'):
                reason = line[5:]; break
            parts = line.split(',')
            if began and len(parts) == 4:
                try: row = [float(x) for x in parts]
                except ValueError: pass
                else:
                    rows.append(row)
                    if on_row is not None: on_row(row)
    finally:
        try:
            s.write(b'STOP\n'); s.flush(); time.sleep(.05)
        except Exception:
            pass  # Preserve the original disconnect/error; firmware has its own cutoff.
    return np.asarray(rows), reason


def firmware_info(s, c):
    s.reset_input_buffer(); s.write(b'INFO\n'); s.flush()
    deadline = time.monotonic()+2
    while time.monotonic() < deadline:
        line = s.readline().decode(errors='replace').strip()
        parts = line.split(',')
        if len(parts) == 4 and parts[:2] == ['READY', 'DELAY_V1']:
            if int(parts[2]) != c['theta_zero_count'] or int(parts[3]) != c['theta_direction']:
                raise ValueError('Theta calibration differs between firmware and config.json')
            return line
    raise ValueError('Upload this package firmware/firmware.ino (DELAY_V1) before collecting.')


def validate_raw(raw):
    if raw.ndim != 2 or raw.shape[1] != 4 or len(raw) < 50 or not np.isfinite(raw).all():
        raise ValueError('Invalid raw encoder stream')
    dt = np.diff(raw[:, 0])*1e-6
    if not np.all(dt > 0) or dt.max() > .05:
        raise ValueError('Timestamp reversal or acquisition gap above 50 ms')
    if np.any(raw[:, 1:3] < 0) or np.any(raw[:, 1:3] >= 4096):
        raise ValueError('Encoder count outside 0..4095')
    if not np.all(raw[:, 1:4] == np.round(raw[:, 1:4])):
        raise ValueError('Raw encoder/PWM values must be integers')


def check_rest(raw, c):
    validate_raw(raw)
    if np.any(raw[:, 3] != 0): raise ValueError('Nonzero PWM during rest check')
    r = canonical(raw, c)
    angle = np.rad2deg(r[:, 1:3])
    alpha_down_error = (angle[:, 1]-180+180)%360-180
    stats = {'theta_mean_deg':float(angle[:, 0].mean()),
             'alpha_mean_deg':float(angle[:, 1].mean()),
             'theta_motion_deg':float(np.ptp(angle[:, 0])),
             'alpha_motion_deg':float(np.ptp(angle[:, 1]))}
    if np.max(np.abs(angle[:, 0])) > 5 or np.max(np.abs(alpha_down_error)) > 10:
        raise ValueError('Return arm near zero and pendulum near down before this diagnostic.')
    if stats['theta_motion_deg'] > 1 or stats['alpha_motion_deg'] > 2:
        raise ValueError('Let both joints settle; no powered pulse was started.')
    return stats


def pulse_windows(r):
    active = r[:, 5] != 0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])+1
    if len(ends) and ends[-1] == len(r): raise ValueError('Recording ends while powered')
    return list(zip(starts, ends))


def check_profile(raw, profile):
    validate_raw(raw)
    if len(raw) < 550 or raw[0, 0] > 50000 or not 5.9e6 < raw[-1, 0] < 6.1e6:
        raise ValueError('Expected a complete six-second recording at about 100 Hz')
    r = np.zeros((len(raw), 6)); r[:, 0] = raw[:, 0]*1e-6; r[:, 5] = raw[:, 3]/255
    windows = pulse_windows(r)
    expected = PROFILES[profile][1]
    if len(windows) != len(expected): raise ValueError('Wrong number of recorded pulses')
    for j, ((start, end), pwm) in enumerate(zip(windows, expected)):
        duration = r[end, 0]-r[start, 0]
        onset = .75 if j == 0 else SECOND_ONSETS[profile]
        if not np.all(raw[start:end, 3] == pwm): raise ValueError('Wrong recorded PWM sign/amplitude')
        if not .18 <= duration <= .23 or not onset <= r[start, 0] <= onset+.04:
            raise ValueError('Recorded pulse timing differs from selected test')


def calibrate():
    c = config()
    print('Motor supply OFF. Upload firmware/firmware.ino first. Arm stationary.')
    with port() as s:
        input('Let the pendulum hang straight DOWN, then press Enter: ')
        down, _ = capture(s, 'STREAM', 1.5)
        if len(down) < 50: raise ValueError('No encoder stream; check firmware/port')
        # Circular mean handles an encoder zero crossing.
        phase = np.angle(np.mean(np.exp(2j*np.pi*down[:, 2]/4096)))
        zero = int(round((phase % (2*np.pi))*4096/(2*np.pi))) % 4096
        if np.ptp(wrapped_count(down[:, 2]-zero)) > 12:
            raise ValueError('Pendulum moved during downward-reference capture; repeat')
        print('From your front view (pendulum between you and motor), move the')
        print('pendulum CLOCKWISE 15–60 degrees away from DOWN and hold it there.')
        input('Press Enter while holding that position: ')
        moved, _ = capture(s, 'STREAM', 1.5)
        if len(moved) < 50: raise ValueError('No encoder data')
        displacement = float(np.median(wrapped_count(moved[:, 2]-zero)))
        if not 10 < abs(displacement)*360/4096 < 80:
            raise ValueError('Move clockwise by 15–60 degrees and repeat calibration')
        if np.ptp(wrapped_count(moved[:, 2]-zero)) > 24:
            raise ValueError('Hold the clockwise position steadily and repeat')
    c['alpha_down_count'] = zero
    c['alpha_raw_clockwise_sign'] = 1 if displacement > 0 else -1
    # Original coupled firmware logged AS5600-positive increments; saved files
    # supplied with this package used ALPHA_DIRECTION=+1, verified in old code.
    c['legacy_raw_to_mujoco_sign'] = -c['alpha_raw_clockwise_sign']
    save_config(c)
    print('Saved:', c)
    print('Check: physical DOWN = 180°, UPRIGHT = 0° modulo 360°, CW increases alpha.')
    print('Use monitor to verify these positions before collecting.')


def monitor():
    c = config()
    print('Motor-off monitor, 20 seconds; theta/alpha in degrees. Ctrl+C stops.')
    with port() as s:
        s.write(b'STREAM\n'); deadline = time.monotonic()+20; last = 0
        try:
            while time.monotonic() < deadline:
                parts = s.readline().decode(errors='replace').strip().split(',')
                if len(parts) != 4: continue
                try: r = np.array([[float(x) for x in parts]])
                except ValueError: continue
                th, al = raw_angles(r, c)
                if time.monotonic()-last > .2:
                    print(f'theta={np.rad2deg(th[0]):7.2f} alpha={np.rad2deg(al[0])%360:7.2f} raw={int(r[0,1])},{int(r[0,2])}')
                    last = time.monotonic()
        finally: s.write(b'STOP\n'); s.flush(); time.sleep(.05)


def collect(profile='reference'):
    c = config()
    raw_angles(np.zeros((2, 4)), c)  # Require calibration before enabling RUN.
    command, pulses = PROFILES[profile]
    print('Both joints FREE. Arm near theta=0. Pendulum DOWN and settled. Do not hold either joint.')
    print(f'Test {profile}: PWM {pulses}, 0.2 s per pulse; 6 s recording. Cutoff |theta|=30°.')
    print(f'Pulse starts: 0.75 s and {SECOND_ONSETS[profile]:.2f} s.')
    if input('With the arm path clear and motor supply ready, type RUN: ').strip() != 'RUN':
        return
    dest = ROOT/'data'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+profile)
    dest.mkdir(parents=True)
    metadata = {'config':c,'profile':profile,'command':command,'status':'preflight','stop_reason':None,
                'planned_pulses':[{'start_s':.75,'duration_s':.2,'pwm':100},
                                  {'start_s':SECOND_ONSETS[profile],'duration_s':.2,'pwm':-100}],
                'record_seconds':RECORD_SECONDS}
    def save_meta(): (dest/'metadata.json').write_text(json.dumps(metadata, indent=2))
    save_meta()
    try:
        with port() as s:
            metadata['firmware'] = firmware_info(s, c)
            rest, _ = capture(s, 'STREAM', 1.2, expected_begin='STREAM')
            write_csv(dest/'preflight_raw.csv', ['timestamp_us','theta_raw','alpha_raw','pwm'], rest)
            metadata['rest_check'] = check_rest(rest, c)
            metadata['status'] = 'recording'; save_meta()
            print('Rest check passed. Starting selected pulse test now.', flush=True)
            with (dest/'raw.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp_us','theta_raw','alpha_raw','pwm'])
                def record(row):
                    writer.writerow(row); f.flush()
                raw, reason = capture(s, command, RECORD_SECONDS+3, on_row=record, expected_begin=command)
            metadata['stop_reason'] = reason
            if reason != 'COMPLETE': raise ValueError(f'Test stopped: {reason}')
            check_profile(raw, profile)
            rows = canonical(raw, c)
            write_csv(dest/'trial.csv', FIELDS, rows)
            metadata['status'] = 'complete'; save_meta()
    except BaseException as exc:
        metadata['status'] = 'incomplete'; metadata['error'] = f'{type(exc).__name__}: {exc}'; save_meta()
        print('Incomplete capture preserved at', dest)
        raise
    print('Saved every received sample, angles and derived velocities:', dest/'trial.csv')
    diagnostic_report(dest, [dest/'trial.csv'])


def diagnostic_report(dest, paths):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries = []; traces = []
    for path in paths:
        r = load(path); traces.append((path.parent.name, r))
        meta_path = path.parent/'metadata.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        summary = {'file':str(path.resolve()),'profile':meta.get('profile','unknown'),
                   'samples':len(r),'initial_theta_deg':float(np.rad2deg(r[0, 1])),
                   'initial_alpha_deg':float(np.rad2deg(r[0, 2])),
                   'initial_peak_speed_deg_s':np.rad2deg(np.max(np.abs(r[:20, 3:5]), axis=0)).tolist(),
                   'end_of_record_theta_shift_deg':float(np.rad2deg(r[-50:, 1].mean()-r[:50, 1].mean())),
                   'final_theta_speed_deg_s':float(np.rad2deg(np.max(np.abs(r[-50:, 3])))),
                   'peak_theta_speed_deg_s':float(np.rad2deg(np.max(np.abs(r[:, 3])))),
                   'peak_alpha_speed_deg_s':float(np.rad2deg(np.max(np.abs(r[:, 4])))), 'pulses':[]}
        windows = pulse_windows(r)
        if len(windows) != 2:
            raise ValueError('Delay analysis requires two completed pulses')
        onset = windows[1][0]
        before = r[max(0, onset-5):onset]
        if len(before) < 5: raise ValueError('Insufficient pre-pulse state samples')
        slopes = [float(np.rad2deg(np.polyfit(before[:, 0]-before[-1, 0], before[:, col], 1)[0]))
                  for col in (1, 2)]
        final_start = r[windows[1][1], 0]+2.5
        final_end = final_start+.5
        final = r[(r[:, 0]>=final_start)&(r[:, 0]<=final_end)]
        if len(final) < 45: raise ValueError('Missing common post-pulse comparison window')
        summary['second_pulse_state'] = {
            'time_s':float(r[onset, 0]), 'theta_deg':float(np.rad2deg(r[onset, 1])),
            'alpha_deg':float(np.rad2deg(r[onset, 2])),
            'theta_dot_deg_s':slopes[0], 'alpha_dot_deg_s':slopes[1],
            'velocity_method':'linear slope of five samples strictly before second pulse'}
        summary['common_post_pulse_window'] = {
            'start_s':float(final_start),'end_s':float(final_end),
            'theta_shift_deg':float(np.rad2deg(final[:, 1].mean()-r[:50, 1].mean())),
            'peak_theta_speed_deg_s':float(np.rad2deg(np.max(np.abs(final[:, 3])))),
            'peak_alpha_speed_deg_s':float(np.rad2deg(np.max(np.abs(final[:, 4]))))}
        summary['net_theta_shift_deg'] = summary['common_post_pulse_window']['theta_shift_deg']
        for i, (start, end) in enumerate(windows):
            next_start = windows[i+1][0] if i+1 < len(windows) else len(r)-1
            summary['pulses'].append({'start_s':float(r[start, 0]),'end_s':float(r[end, 0]),
                'normalized_input_area_s':float(np.sum(r[start:end, 5]*np.diff(r[start:end+1, 0]))),
                'powered_theta_change_deg':float(np.rad2deg(r[end, 1]-r[start, 1])),
                'coast_theta_change_deg':float(np.rad2deg(r[next_start, 1]-r[end, 1])),
                'peak_theta_speed_deg_s':float(np.rad2deg(np.max(np.abs(r[start:next_start+1, 3]))))})
        summaries.append(summary)
    (dest/'diagnostics.json').write_text(json.dumps(summaries, indent=2))
    write_csv(dest/'delay_summary.csv',
              ['profile','second_start_s','theta_before_deg','alpha_before_deg',
               'theta_dot_before_deg_s','alpha_dot_before_deg_s','matched_window_theta_shift_deg',
               'matched_window_peak_theta_speed_deg_s','matched_window_peak_alpha_speed_deg_s'],
              [[s['profile'],s['second_pulse_state']['time_s'],
                s['second_pulse_state']['theta_deg'],s['second_pulse_state']['alpha_deg'],
                s['second_pulse_state']['theta_dot_deg_s'],s['second_pulse_state']['alpha_dot_deg_s'],
                s['net_theta_shift_deg'],s['common_post_pulse_window']['peak_theta_speed_deg_s'],
                s['common_post_pulse_window']['peak_alpha_speed_deg_s']] for s in summaries])
    for col in (1, 2, 3, 4, 5):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for name, r in traces:
            y = r[:, col].copy()
            if col in (1, 2): y -= y[0]
            if col < 5: y = np.rad2deg(y)
            ax.plot(r[:, 0], y, label=name)
        units = 'normalized PWM' if col == 5 else ('deg/s' if col > 2 else 'deg from start')
        ax.set(xlabel='Time (s)', ylabel=FIELDS[col]+' ('+units+')')
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(dest/(FIELDS[col]+'.png'), dpi=140); plt.close(fig)
    print('Diagnostics and five plots saved:', dest)


def diagnose(paths):
    dest = ROOT/'results'/datetime.now().strftime('diagnostics_%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    diagnostic_report(dest, paths)


def import_legacy():
    c = config(); sign = c['legacy_raw_to_mujoco_sign']
    if sign not in (-1, 1): raise ValueError('Calibrate encoder sign first')
    dest = ROOT/'data'/'legacy_converted'; dest.mkdir(parents=True, exist_ok=True)
    for i in (1, 2, 3):
        old = np.loadtxt(ROOT/'legacy_data'/f'hardware_coupled_trial{i}.csv', delimiter=',', skiprows=1)
        # Original alpha_relative zeroed at start. Assume initial DOWN, as in
        # the original protocol. This lost absolute offset cannot be recovered.
        t, th = old[:, 0], old[:, 1]
        al = np.pi-sign*old[:, 3]
        rows = np.column_stack((t, th, al, velocities(t, th), velocities(t, al), old[:, 5]))
        write_csv(dest/f'trial{i}.csv', FIELDS, rows)
    (dest/'assumptions.json').write_text(json.dumps({'config':c,'assumption':'Legacy start was downward; original absolute alpha is unavailable.'}, indent=2))
    print('Converted to', dest)


class Simulator:
    def __init__(self, xml=None):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml or ROOT/'model.xml'))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.tq = int(m.joint('theta').qposadr[0]); self.aq = int(m.joint('alpha').qposadr[0])
        self.tv = int(m.joint('theta').dofadr[0]); self.av = int(m.joint('alpha').dofadr[0])
        self.motor = m.actuator('arm_motor').id
        if m.neq: raise ValueError('Coupled model must not contain joint locks')

    def run(self, r, gain, damping, b_alpha):
        m, d = self.model, self.data
        m.dof_damping[self.tv] = damping; m.dof_damping[self.av] = b_alpha
        m.actuator_gear[self.motor, 0] = gain
        self.mj.mj_resetData(m, d)
        d.qpos[self.tq] = r[0, 1]; d.qpos[self.aq] = np.pi-r[0, 2]
        # Fit a short local slope to preserve nonzero initial motion without
        # using a startup filter's artificial zero as physical angular velocity.
        count = min(5, len(r))
        d.qvel[self.tv] = np.polyfit(r[:count, 0], r[:count, 1], 1)[0]
        d.qvel[self.av] = -np.polyfit(r[:count, 0], r[:count, 2], 1)[0]
        self.mj.mj_forward(m, d)
        out = np.zeros_like(r); out[:, 0] = r[:, 0]; out[:, 5] = r[:, 5]
        for i, target in enumerate(r[:, 0]):
            if i:
                d.ctrl[self.motor] = r[i-1, 5]
                # Split integration at every recorded input/sample timestamp;
                # never label an overshot simulation state with an earlier time.
                while target-d.time > 1e-10:
                    m.opt.timestep = min(.002, target-d.time)
                    self.mj.mj_step(m, d)
            out[i, 1] = d.qpos[self.tq]
            out[i, 2] = np.pi-d.qpos[self.aq]
        m.opt.timestep = .002
        out[:, 3] = velocities(r[:, 0], out[:, 1])
        out[:, 4] = velocities(r[:, 0], out[:, 2])
        if not np.isfinite(out).all(): raise ValueError('Nonfinite simulation')
        return out


def evaluate(sim, rows, p):
    return sim.run(rows, p['K_tau'], p['b_theta'], p['b_alpha'])


def report(dest, name, rows, predicted):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    write_csv(dest/f'{name}_simulation.csv', FIELDS, predicted)
    errors = np.sqrt(np.mean((rows[:, 1:5]-predicted[:, 1:5])**2, axis=0))
    for col, label in enumerate(FIELDS[1:5], 1):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(rows[:, 0], np.rad2deg(rows[:, col]), label='Hardware')
        ax.plot(rows[:, 0], np.rad2deg(predicted[:, col]), label='MuJoCo')
        ax.set(xlabel='Time (s)', ylabel=label+(' (deg/s)' if col>2 else ' (deg)'))
        ax.legend(); fig.tight_layout(); fig.savefig(dest/f'{name}_{label}.png', dpi=140); plt.close(fig)
    metrics = dict(zip(FIELDS[1:5], np.rad2deg(errors).tolist()))
    (dest/f'{name}_rmse.json').write_text(json.dumps({'units':'angles deg; velocities deg/s','rmse':metrics}, indent=2))
    print(name, metrics)


def fit(paths):
    from scipy.optimize import least_squares
    import hashlib
    paths = [p.resolve() for p in paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Provide at least two identification trials without duplicate paths')
    rows = [load(p) for p in paths]; sim = Simulator(); ba = config()['b_alpha']
    scales = [np.maximum(np.ptp(r[:, 1:3], axis=0), np.deg2rad(5)) for r in rows]
    def residual(x):
        gain, damping = np.exp(x)
        return np.concatenate([((sim.run(r, gain, damping, ba)[:, 1:3]-r[:, 1:3])/scale/np.sqrt(len(r))).ravel()
                               for r, scale in zip(rows, scales)])
    candidates = []
    for initial in ((.05,.005), (.2,.03), (.5,.3)):
        result = least_squares(residual, np.log(initial), bounds=(np.log([.0001,.000001]), np.log([2,2])),
                               diff_step=.001, max_nfev=80)
        candidates.append(result)
        print('Search', initial, 'cost', result.cost, 'success', result.success, flush=True)
    best = min(candidates, key=lambda r:r.cost)
    gain, damping = np.exp(best.x)
    p = {'K_tau':float(gain),'b_theta':float(damping),'b_alpha':ba,
         'converged':bool(best.success),'cost':float(best.cost),
         'jacobian_condition':float(np.linalg.cond(best.jac)),
         'at_search_boundary':bool(np.any(best.active_mask)),
         'fit_files':[str(x) for x in paths],
         'fit_sha256':[hashlib.sha256(x.read_bytes()).hexdigest() for x in paths],
         'model_status':'CANDIDATE, not validated',
         'searches':[{'parameters':np.exp(x.x).tolist(),'cost':float(x.cost),'success':bool(x.success)} for x in candidates]}
    dest = ROOT/'results'/datetime.now().strftime('fit_%Y%m%d_%H%M%S_%f'); dest.mkdir(parents=True)
    (dest/'parameters.json').write_text(json.dumps(p, indent=2))
    tree = ET.parse(ROOT/'model.xml')
    tree.find('.//joint[@name="theta"]').set('damping', str(damping))
    tree.find('.//joint[@name="alpha"]').set('damping', str(ba))
    tree.find('.//motor[@name="arm_motor"]').set('gear', str(gain))
    tree.find('compiler').set('meshdir', '../../meshes')
    tree.write(dest/'candidate.xml', encoding='unicode')
    for i, r in enumerate(rows, 1): report(dest, f'identification{i}', r, evaluate(sim, r, p))
    print('Candidate saved:', dest)
    print('Inspect convergence, search agreement and holdout response before accepting parameters.')


def validate(parameter_path, trial_path):
    import hashlib
    p = json.loads(parameter_path.read_text())
    if hashlib.sha256(trial_path.read_bytes()).hexdigest() in p['fit_sha256']:
        raise ValueError('This trial was used for fitting; supply a held-out trial')
    rows = load(trial_path)
    dest = parameter_path.parent/datetime.now().strftime('validation_%Y%m%d_%H%M%S_%f')
    dest.mkdir()
    report(dest, 'holdout', rows, evaluate(Simulator(parameter_path.parent/'candidate.xml'), rows, p))
    print('Holdout results:', dest)
    print('No automatic pass threshold: assess errors against measured motion and thesis requirements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('calibrate','monitor','import-legacy','check'): sub.add_parser(name)
    p = sub.add_parser('collect'); p.add_argument('--profile', choices=PROFILES, required=True)
    p = sub.add_parser('diagnose'); p.add_argument('trials', nargs='+', type=Path)
    p = sub.add_parser('fit'); p.add_argument('trials', nargs='+', type=Path)
    p = sub.add_parser('validate'); p.add_argument('parameters', type=Path); p.add_argument('trial', type=Path)
    a = parser.parse_args()
    if a.command == 'calibrate': calibrate()
    elif a.command == 'monitor': monitor()
    elif a.command == 'collect': collect(a.profile)
    elif a.command == 'diagnose': diagnose(a.trials)
    elif a.command == 'import-legacy': import_legacy()
    elif a.command == 'fit': fit(a.trials)
    elif a.command == 'validate': validate(a.parameters, a.trial)
    elif a.command == 'check':
        sim = Simulator()
        print('Model compiled. Both joints free. nq=', sim.model.nq, 'nv=', sim.model.nv)
        print('Calibration:', config())


if __name__ == '__main__':
    main()
