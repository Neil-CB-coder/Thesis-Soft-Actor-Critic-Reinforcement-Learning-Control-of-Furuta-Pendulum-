"""Offline fixed-friction profile; never opens a hardware port."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from coupled import ROOT, Simulator, load, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', nargs='+', type=Path)
    parser.add_argument('--challenge', required=True, type=Path)
    args = parser.parse_args()
    rows = [load(p) for p in args.trials]
    challenge = load(args.challenge)
    scales = [np.maximum(np.ptp(r[:, 1:3], axis=0), np.deg2rad(5)) for r in rows]
    sim = Simulator()
    dest = ROOT/'results'/datetime.now().strftime('friction_profile_%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    records = []
    for tau_c in (0.0, .0001, .001, .003, .01, .03):
        def residual(x):
            gain, damping, ba = np.exp(x)
            return np.concatenate([
                ((sim.run(r, gain, damping, tau_c, ba)[:, 1:3]-r[:, 1:3])
                 /scale/np.sqrt(len(r))).ravel()
                for r, scale in zip(rows, scales)])
        result = least_squares(
            residual, np.log([.25, .064, .00122]),
            bounds=(np.log([.0001, .000001, .000001]), np.log([2, 2, .05])),
            diff_step=.001, max_nfev=100)
        gain, damping, ba = np.exp(result.x)
        predicted = sim.run(challenge, gain, damping, tau_c, ba)
        errors = np.rad2deg(np.sqrt(np.mean((predicted[:, 1:5]-challenge[:, 1:5])**2, axis=0)))
        shift = np.rad2deg(predicted[-50:, 1].mean()-predicted[:50, 1].mean())
        record = {'tau_c':tau_c, 'K_tau':float(gain), 'b_theta':float(damping),
                  'b_alpha':float(ba), 'training_cost':float(result.cost),
                  'converged':bool(result.success),
                  'challenge_rmse':dict(zip(['theta','alpha','theta_dot','alpha_dot'], errors.tolist())),
                  'challenge_theta_shift_deg':float(shift)}
        records.append(record)
        (dest/'profile.json').write_text(json.dumps(records, indent=2))
        print(record, flush=True)
    print('Friction profile saved:', dest, flush=True)


if __name__ == '__main__':
    main()
