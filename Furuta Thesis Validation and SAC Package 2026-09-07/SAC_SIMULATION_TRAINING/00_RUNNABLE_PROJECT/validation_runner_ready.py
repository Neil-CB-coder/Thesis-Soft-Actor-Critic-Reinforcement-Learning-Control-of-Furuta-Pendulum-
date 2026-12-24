import argparse
import csv
import time
from pathlib import Path

import mujoco
import numpy as np
import serial

from furuta_env import FurutaEnv


# ============================================================
# USER SETTINGS
# ============================================================

SERIAL_PORT = "COM5"
BAUD_RATE = 115200

SCRIPT_DIR = Path(__file__).resolve().parent

# The historical default file is absent in this project. main() requires
# an explicit --xml argument so a different model is never chosen silently.
XML_PATH = str(
    SCRIPT_DIR / "furuta_validation_measured.xml"
)

# Choose:
#   "alpha_free_decay"  -> identify pendulum-joint damping
#   "theta_pulse"       -> arm test (requires calibrated torque mapping)
EXPERIMENT_MODE = "alpha_free_decay"

FILTER_CUTOFF_HZ = 15.0

# Physical parameters used by the current validation XML
ARM_MASS_KG = 0.2804
ARM_TOTAL_LENGTH_M = 0.31
ARM_PIVOT_TO_PENDULUM_M = 0.245

PENDULUM_MASS_KG = 0.02
PENDULUM_TOTAL_LENGTH_M = 0.294
PENDULUM_COM_FROM_PIVOT_M = 0.147


SERIAL_TIMEOUT_SECONDS = 20.0
REQUIRE_MANUAL_CONFIRMATION = True

# For the alpha free-decay test, press ENTER while holding the
# pendulum at a small displacement from DOWNWARD, then release
# it within about 1-2 seconds.
ALPHA_RELEASE_THRESHOLD_RAD = np.deg2rad(0.5)
MIN_ALPHA_ANALYSIS_TIME = 8.0


# For clean alpha damping identification, the rotating arm must stay fixed.
# Physically secure the rotating arm during the alpha free-decay experiment.
LOCK_THETA_DURING_ALPHA_SIM = True
MAX_ALLOWED_THETA_MOTION_RAD = np.deg2rad(1.0)

# IMPORTANT FOR THETA TESTS:
#
# MuJoCo's <motor gear="1"> control acts like joint torque.
# Hardware input is PWM fraction, which is NOT automatically torque.
#
# Before using theta_pulse for quantitative model identification,
# replace None with your experimentally calibrated approximate
# joint torque at |PWM| = 1.0.
FULL_PWM_EQUIVALENT_TORQUE_NM = None


# ============================================================
# DAMPING SEARCH
# ============================================================

ALPHA_DAMPING_VALUES = np.array(
    [
        1e-6,
        2e-6,
        5e-6,
        1e-5,
        2e-5,
        5e-5,
        1e-4,
        2e-4,
        5e-4,
        1e-3,
    ],
    dtype=np.float64,
)

THETA_DAMPING_VALUES = np.array(
    [
        1e-6,
        2e-6,
        5e-6,
        1e-5,
        2e-5,
        5e-5,
        1e-4,
        2e-4,
        5e-4,
        1e-3,
    ],
    dtype=np.float64,
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = SCRIPT_DIR / "validation_results"

HARDWARE_FULL_CSV = (
    OUTPUT_DIR
    / "hardware_data_full.csv"
)

HARDWARE_CSV = (
    OUTPUT_DIR
    / "hardware_data.csv"
)

SIMULATION_CSV = (
    OUTPUT_DIR
    / "simulation_data.csv"
)

ALIGNED_CSV = (
    OUTPUT_DIR
    / "aligned_validation_data.csv"
)

RESULTS_CSV = (
    OUTPUT_DIR
    / "validation_results.csv"
)

DAMPING_SWEEP_CSV = (
    OUTPUT_DIR
    / "damping_sweep_results.csv"
)


# ============================================================
# ANGLE / VELOCITY HELPERS
# ============================================================

def wrap_to_pi(angle):
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )


def unwrap_delta(
    current_wrapped,
    previous_wrapped,
):
    delta = (
        current_wrapped
        - previous_wrapped
    )

    if delta > np.pi:
        delta -= 2.0 * np.pi
    elif delta < -np.pi:
        delta += 2.0 * np.pi

    return delta


# ============================================================
# CSV HELPERS
# ============================================================

def save_state_csv(
    path,
    rows,
):
    with open(
        path,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "time",
                "theta",
                "alpha",
                "theta_dot",
                "alpha_dot",
                "input",
            ]
        )

        writer.writerows(
            rows
        )


# ============================================================
# HARDWARE COLLECTION
# ============================================================

def collect_hardware_data():
    print()
    print("====================================================")
    print("HARDWARE VALIDATION")
    print("====================================================")
    print("Mode:", EXPERIMENT_MODE)
    print("Serial port:", SERIAL_PORT)

    if EXPERIMENT_MODE == "alpha_free_decay":
        command = b"START_ALPHA\n"

        instruction_lines = [
            "Keep the 24 V motor supply OFF for this test.",
            "Physically secure the rotating arm so theta cannot move.",
            "Hold the pendulum about 10-20 degrees away from DOWNWARD.",
            "Press ENTER while still holding it.",
            "Release it within about 1-2 seconds after START.",
        ]

    elif EXPERIMENT_MODE == "theta_pulse":
        command = b"START_THETA\n"

        instruction_lines = [
            "Check the mechanism's full travel is clear.",
            "Confirm encoder zero/direction calibration.",
            "Confirm motor power and DRV8871 wiring.",
            "Use only after PWM-to-torque mapping is calibrated.",
        ]

    else:
        raise ValueError(
            "EXPERIMENT_MODE must be "
            "'alpha_free_decay' or 'theta_pulse'."
        )

    with serial.Serial(
        port=SERIAL_PORT,
        baudrate=BAUD_RATE,
        timeout=0.2,
    ) as ser:

        # Classic Nano usually resets when serial opens.
        time.sleep(2.0)

        ser.reset_input_buffer()

        if REQUIRE_MANUAL_CONFIRMATION:
            print()

            for line in instruction_lines:
                print("-", line)

            input(
                "\nPress ENTER when ready..."
            )

        print()
        print(
            "Starting hardware experiment..."
        )

        ser.write(
            command
        )

        ser.flush()

        experiment_started = False
        rows = []

        start_wait = time.perf_counter()

        while True:
            if (
                time.perf_counter()
                - start_wait
                > SERIAL_TIMEOUT_SECONDS
            ):
                raise TimeoutError(
                    "Timed out while waiting for "
                    "Arduino validation data."
                )

            line = (
                ser.readline()
                .decode(
                    "utf-8",
                    errors="ignore",
                )
                .strip()
            )

            if not line:
                continue

            if line == "BEGIN":
                experiment_started = True
                continue

            if line == "END":
                break

            if line.startswith("ERROR"):
                raise RuntimeError(
                    f"Arduino reported: {line}"
                )

            if not experiment_started:
                continue

            if line.startswith(
                "timestamp_ms"
            ):
                continue

            parts = line.split(",")

            if len(parts) != 6:
                print(
                    "Skipping malformed line:",
                    line,
                )

                continue

            try:
                timestamp_ms = float(
                    parts[0]
                )

                theta = float(
                    parts[1]
                )

                alpha = float(
                    parts[2]
                )

                theta_dot = float(
                    parts[3]
                )

                alpha_dot = float(
                    parts[4]
                )

                normalized_input = float(
                    parts[5]
                )

            except ValueError:
                print(
                    "Skipping non-numeric line:",
                    line,
                )

                continue

            rows.append(
                [
                    timestamp_ms / 1000.0,
                    theta,
                    alpha,
                    theta_dot,
                    alpha_dot,
                    normalized_input,
                ]
            )

    if len(rows) < 2:
        raise RuntimeError(
            "Not enough valid hardware samples were collected."
        )

    rows = np.asarray(
        rows,
        dtype=np.float64,
    )

    save_state_csv(
        HARDWARE_FULL_CSV,
        rows,
    )

    print(
        f"Collected {len(rows)} hardware samples."
    )

    print(
        "Saved raw hardware data:",
        HARDWARE_FULL_CSV,
    )

    return rows


# ============================================================
# PREPARE HARDWARE TRAJECTORY
# ============================================================

def find_alpha_release_index(
    rows,
):
    """
    Detect the free-decay release by finding a persistent change
    from the held starting angle.

    This removes human reaction delay before the RMSE comparison.
    """

    time_values = rows[:, 0]
    alpha_values = rows[:, 2]

    # Estimate the held angle from the first 0.30 s.
    baseline_mask = (
        time_values
        <= time_values[0] + 0.30
    )

    if baseline_mask.sum() < 3:
        baseline_count = min(
            20,
            len(rows),
        )

        baseline_alpha = np.median(
            alpha_values[
                :baseline_count
            ]
        )

    else:
        baseline_alpha = np.median(
            alpha_values[
                baseline_mask
            ]
        )

    change = np.abs(
        wrap_to_pi(
            alpha_values
            - baseline_alpha
        )
    )

    # Require three consecutive samples beyond the threshold
    # to reduce false triggers caused by encoder jitter.
    for index in range(
        0,
        len(rows) - 2,
    ):
        if np.all(
            change[
                index:index + 3
            ]
            >= ALPHA_RELEASE_THRESHOLD_RAD
        ):
            return index

    raise RuntimeError(
        "Could not detect pendulum release. "
        "Increase the release displacement or inspect encoder data."
    )


def prepare_hardware_rows(
    rows,
):
    prepared = rows.copy()

    if EXPERIMENT_MODE == "alpha_free_decay":
        release_index = (
            find_alpha_release_index(
                prepared
            )
        )

        prepared = prepared[
            release_index:
        ].copy()

        print(
            "Detected pendulum release at raw hardware time:",
            f"{prepared[0, 0]:.3f} s",
        )

    # Define the first retained sample as t = 0.
    prepared[:, 0] -= prepared[0, 0]

    save_state_csv(
        HARDWARE_CSV,
        prepared,
    )

    if EXPERIMENT_MODE == "alpha_free_decay":
        theta_motion = float(
            np.max(prepared[:, 1])
            - np.min(prepared[:, 1])
        )

        if theta_motion > MAX_ALLOWED_THETA_MOTION_RAD:
            raise RuntimeError(
                "Rotating arm moved too much during alpha free decay: "
                f"{np.rad2deg(theta_motion):.3f} deg peak-to-peak. "
                "Secure the rotating arm and repeat the experiment."
            )

    if (
        EXPERIMENT_MODE
        == "alpha_free_decay"
        and prepared[-1, 0]
        < MIN_ALPHA_ANALYSIS_TIME
    ):
        print()
        print(
            "WARNING: less than",
            MIN_ALPHA_ANALYSIS_TIME,
            "s of free-decay data remains after release."
        )

    print(
        "Saved analysis hardware data:",
        HARDWARE_CSV,
    )

    return prepared


# ============================================================
# OPTIONAL DAMPING-RATIO ESTIMATE
# ============================================================

def estimate_alpha_damping_ratio(
    hardware_rows,
):
    """
    Approximate damping ratio using logarithmic decrement.

    Use only for a SMALL-angle free-decay test around the
    downward equilibrium. This is a diagnostic estimate;
    the MuJoCo sweep below identifies the XML viscous
    damping coefficient directly.
    """

    if EXPERIMENT_MODE != "alpha_free_decay":
        return None

    t = hardware_rows[:, 0]

    # Thesis convention:
    # alpha = 0 upright, alpha = +/- pi downward.
    # beta is therefore displacement from downward equilibrium.
    beta = wrap_to_pi(
        hardware_rows[:, 2]
        - np.pi
    )

    amplitude = np.abs(
        beta
    )

    if len(amplitude) < 10:
        return None

    # Light smoothing only for peak detection.
    window = 5

    kernel = (
        np.ones(window)
        / window
    )

    smooth = np.convolve(
        amplitude,
        kernel,
        mode="same",
    )

    dt_median = np.median(
        np.diff(t)
    )

    if (
        not np.isfinite(dt_median)
        or dt_median <= 0
    ):
        return None

    # Prevent nearby noise spikes from being counted as separate peaks.
    min_peak_distance = max(
        1,
        int(
            0.20
            / dt_median
        ),
    )

    peak_indices = []
    last_peak = -min_peak_distance

    for i in range(
        1,
        len(smooth) - 1,
    ):
        is_local_max = (
            smooth[i]
            > smooth[i - 1]
            and smooth[i]
            >= smooth[i + 1]
        )

        is_large_enough = (
            smooth[i]
            >= np.deg2rad(1.0)
        )

        far_enough = (
            i - last_peak
            >= min_peak_distance
        )

        if (
            is_local_max
            and is_large_enough
            and far_enough
        ):
            peak_indices.append(
                i
            )

            last_peak = i

    if len(peak_indices) < 3:
        return None

    peak_amplitudes = smooth[
        peak_indices
    ]

    # abs(beta) gives alternating half-cycle peaks.
    # Compare i to i+2 to use approximately one full period.
    decrements = []

    for i in range(
        len(peak_amplitudes) - 2
    ):
        a1 = peak_amplitudes[i]
        a2 = peak_amplitudes[i + 2]

        if (
            a1 > a2
            and a2 > 0
        ):
            decrements.append(
                np.log(
                    a1 / a2
                )
            )

    if not decrements:
        return None

    delta = float(
        np.mean(
            decrements
        )
    )

    zeta = (
        delta
        / np.sqrt(
            4.0 * np.pi**2
            + delta**2
        )
    )

    return {
        "log_decrement": delta,
        "damping_ratio": float(zeta),
        "peak_count": len(
            peak_indices
        ),
    }


# ============================================================
# MUJOCO CONTROL MAPPING
# ============================================================

def normalized_pwm_to_mujoco_control(
    normalized_input,
    action_low,
    action_high,
):
    normalized_input = float(
        np.clip(
            normalized_input,
            -1.0,
            1.0,
        )
    )

    if EXPERIMENT_MODE == "alpha_free_decay":
        # Free decay must use zero actuator torque.
        return 0.0

    if FULL_PWM_EQUIVALENT_TORQUE_NM is None:
        raise RuntimeError(
            "Theta-pulse validation requires a calibrated "
            "FULL_PWM_EQUIVALENT_TORQUE_NM. "
            "PWM fraction is not automatically equal to torque."
        )

    torque_command = (
        normalized_input
        * FULL_PWM_EQUIVALENT_TORQUE_NM
    )

    return float(
        np.clip(
            torque_command,
            action_low,
            action_high,
        )
    )


# ============================================================
# MUJOCO VALIDATION RUN
# ============================================================

def run_mujoco_validation(
    hardware_rows,
    theta_damping=None,
    alpha_damping=None,
    save_csv=True,
):
    env = FurutaEnv(
        xml_path=XML_PATH
    )

    model = env.model
    data = env.data

    frame_skip = (
        env.frame_skip
    )

    # --------------------------------------------------------
    # DAMPING OVERRIDES
    # --------------------------------------------------------

    if theta_damping is not None:
        theta_joint_id = (
            mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                "theta",
            )
        )

        if theta_joint_id < 0:
            raise RuntimeError(
                'MuJoCo joint "theta" was not found.'
            )

        theta_dof_id = (
            model.jnt_dofadr[
                theta_joint_id
            ]
        )

        model.dof_damping[
            theta_dof_id
        ] = float(
            theta_damping
        )

    if alpha_damping is not None:
        alpha_joint_id = (
            mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                "alpha",
            )
        )

        if alpha_joint_id < 0:
            raise RuntimeError(
                'MuJoCo joint "alpha" was not found.'
            )

        alpha_dof_id = (
            model.jnt_dofadr[
                alpha_joint_id
            ]
        )

        model.dof_damping[
            alpha_dof_id
        ] = float(
            alpha_damping
        )

    action_low = float(
        env.action_space.low[0]
    )

    action_high = float(
        env.action_space.high[0]
    )

    # --------------------------------------------------------
    # HARDWARE TRAJECTORY
    # --------------------------------------------------------

    hardware_time = (
        hardware_rows[:, 0].copy()
    )

    hardware_input = (
        hardware_rows[:, 5]
    )

    experiment_time = (
        hardware_time[-1]
    )

    theta_initial = (
        hardware_rows[0, 1]
    )

    alpha_initial = (
        hardware_rows[0, 2]
    )

    theta_dot_initial = (
        hardware_rows[0, 3]
    )

    alpha_dot_initial = (
        hardware_rows[0, 4]
    )

    if (
        EXPERIMENT_MODE == "alpha_free_decay"
        and LOCK_THETA_DURING_ALPHA_SIM
    ):
        theta_dot_initial = 0.0

    # --------------------------------------------------------
    # RESET / INITIAL CONDITIONS
    # --------------------------------------------------------

    mujoco.mj_resetData(
        model,
        data,
    )

    data.qpos[0] = (
        theta_initial
    )

    # Thesis alpha = raw MuJoCo alpha - pi
    data.qpos[1] = (
        alpha_initial
        + np.pi
    )

    data.qvel[0] = (
        theta_dot_initial
    )

    data.qvel[1] = (
        alpha_dot_initial
    )

    mujoco.mj_forward(
        model,
        data,
    )

    # --------------------------------------------------------
    # VELOCITY-PROCESSING INITIALIZATION
    # --------------------------------------------------------

    theta_wrapped = wrap_to_pi(
        theta_initial
    )

    alpha_wrapped = wrap_to_pi(
        alpha_initial
    )

    previous_theta_wrapped = (
        theta_wrapped
    )

    previous_alpha_wrapped = (
        alpha_wrapped
    )

    theta_continuous = (
        theta_wrapped
    )

    alpha_continuous = (
        alpha_wrapped
    )

    previous_theta_continuous = (
        theta_continuous
    )

    previous_alpha_continuous = (
        alpha_continuous
    )

    theta_dot_filtered = (
        theta_dot_initial
    )

    alpha_dot_filtered = (
        alpha_dot_initial
    )

    rows = []

    # --------------------------------------------------------
    # SIMULATE
    # --------------------------------------------------------

    while data.time < experiment_time:
        time_before_step = (
            data.time
        )

        normalized_input = float(
            np.interp(
                data.time,
                hardware_time,
                hardware_input,
            )
        )

        mujoco_control = (
            normalized_pwm_to_mujoco_control(
                normalized_input,
                action_low,
                action_high,
            )
        )

        data.ctrl[0] = (
            mujoco_control
        )

        for _ in range(
            frame_skip
        ):
            mujoco.mj_step(
                model,
                data,
            )

            if (
                EXPERIMENT_MODE == "alpha_free_decay"
                and LOCK_THETA_DURING_ALPHA_SIM
            ):
                # Match the physical test where the rotating arm is
                # mechanically secured. This isolates alpha damping.
                data.qpos[0] = theta_initial
                data.qvel[0] = 0.0
                mujoco.mj_forward(
                    model,
                    data,
                )

        dt = (
            data.time
            - time_before_step
        )

        # ----------------------------------------------------
        # POSITIONS
        # ----------------------------------------------------

        theta_sim = (
            data.qpos[0]
        )

        alpha_sim = (
            data.qpos[1]
            - np.pi
        )

        theta_wrapped = wrap_to_pi(
            theta_sim
        )

        alpha_wrapped = wrap_to_pi(
            alpha_sim
        )

        # ----------------------------------------------------
        # SAME FINITE-DIFFERENCE + FILTER PIPELINE
        # ----------------------------------------------------

        theta_delta = unwrap_delta(
            theta_wrapped,
            previous_theta_wrapped,
        )

        alpha_delta = unwrap_delta(
            alpha_wrapped,
            previous_alpha_wrapped,
        )

        theta_continuous += (
            theta_delta
        )

        alpha_continuous += (
            alpha_delta
        )

        theta_dot_raw = (
            theta_continuous
            - previous_theta_continuous
        ) / dt

        alpha_dot_raw = (
            alpha_continuous
            - previous_alpha_continuous
        ) / dt

        RC = (
            1.0
            / (
                2.0
                * np.pi
                * FILTER_CUTOFF_HZ
            )
        )

        filter_coefficient = (
            dt
            / (
                RC + dt
            )
        )

        theta_dot_filtered += (
            filter_coefficient
            * (
                theta_dot_raw
                - theta_dot_filtered
            )
        )

        alpha_dot_filtered += (
            filter_coefficient
            * (
                alpha_dot_raw
                - alpha_dot_filtered
            )
        )

        previous_theta_wrapped = (
            theta_wrapped
        )

        previous_alpha_wrapped = (
            alpha_wrapped
        )

        previous_theta_continuous = (
            theta_continuous
        )

        previous_alpha_continuous = (
            alpha_continuous
        )

        rows.append(
            [
                data.time,
                theta_continuous,
                alpha_continuous,
                theta_dot_filtered,
                alpha_dot_filtered,
                normalized_input,
            ]
        )

    rows = np.asarray(
        rows,
        dtype=np.float64,
    )

    if save_csv:
        save_state_csv(
            SIMULATION_CSV,
            rows,
        )

    return rows


# ============================================================
# RMSE
# ============================================================

def calculate_rmse(
    simulated,
    hardware,
):
    simulated = np.asarray(
        simulated,
        dtype=np.float64,
    )

    hardware = np.asarray(
        hardware,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                (
                    simulated
                    - hardware
                ) ** 2
            )
        )
    )


def aligned_rmse_metrics(
    hardware_rows,
    simulation_rows,
):
    hardware_time = (
        hardware_rows[:, 0]
    )

    simulation_time = (
        simulation_rows[:, 0]
    )

    overlap_start = max(
        hardware_time[0],
        simulation_time[0],
    )

    overlap_end = min(
        hardware_time[-1],
        simulation_time[-1],
    )

    mask = (
        (simulation_time >= overlap_start)
        & (simulation_time <= overlap_end)
    )

    common_time = (
        simulation_time[
            mask
        ]
    )

    sim = (
        simulation_rows[
            mask
        ]
    )

    if len(common_time) < 2:
        raise RuntimeError(
            "Not enough overlapping timestamps for RMSE."
        )

    hardware_interpolated = np.column_stack(
        [
            np.interp(
                common_time,
                hardware_time,
                hardware_rows[:, column],
            )
            for column in range(
                1,
                6,
            )
        ]
    )

    metrics = {
        "theta_rmse": calculate_rmse(
            sim[:, 1],
            hardware_interpolated[:, 0],
        ),
        "alpha_rmse": calculate_rmse(
            sim[:, 2],
            hardware_interpolated[:, 1],
        ),
        "theta_dot_rmse": calculate_rmse(
            sim[:, 3],
            hardware_interpolated[:, 2],
        ),
        "alpha_dot_rmse": calculate_rmse(
            sim[:, 4],
            hardware_interpolated[:, 3],
        ),
    }

    return (
        metrics,
        common_time,
        sim,
        hardware_interpolated,
    )


# ============================================================
# DAMPING SWEEP
# ============================================================

def damping_search_configuration():
    if EXPERIMENT_MODE == "alpha_free_decay":
        return (
            "alpha",
            ALPHA_DAMPING_VALUES,
            "alpha_rmse",
        )

    if EXPERIMENT_MODE == "theta_pulse":
        return (
            "theta",
            THETA_DAMPING_VALUES,
            "theta_rmse",
        )

    raise ValueError(
        "Unknown experiment mode."
    )


def evaluate_damping_candidates(
    hardware_rows,
    joint_name,
    candidates,
    stage_name,
):
    results = []

    for damping_value in candidates:
        if joint_name == "alpha":
            simulation_rows = (
                run_mujoco_validation(
                    hardware_rows,
                    alpha_damping=float(
                        damping_value
                    ),
                    save_csv=False,
                )
            )

        else:
            simulation_rows = (
                run_mujoco_validation(
                    hardware_rows,
                    theta_damping=float(
                        damping_value
                    ),
                    save_csv=False,
                )
            )

        metrics, _, _, _ = (
            aligned_rmse_metrics(
                hardware_rows,
                simulation_rows,
            )
        )

        results.append(
            {
                "stage": stage_name,
                "joint": joint_name,
                "damping": float(
                    damping_value
                ),
                **metrics,
            }
        )

        print(
            f"{stage_name:6s} "
            f"damping={damping_value:.8g} | "
            f"theta={metrics['theta_rmse']:.6f} | "
            f"alpha={metrics['alpha_rmse']:.6f} | "
            f"theta_dot={metrics['theta_dot_rmse']:.6f} | "
            f"alpha_dot={metrics['alpha_dot_rmse']:.6f}"
        )

    return results


def run_damping_sweep(
    hardware_rows,
):
    (
        joint_name,
        coarse_candidates,
        score_name,
    ) = damping_search_configuration()

    print()
    print("====================================================")
    print("AUTOMATED DAMPING SEARCH")
    print("====================================================")
    print("Joint:", joint_name)

    all_results = (
        evaluate_damping_candidates(
            hardware_rows,
            joint_name,
            coarse_candidates,
            "coarse",
        )
    )

    coarse_scores = np.array(
        [
            result[
                score_name
            ]
            for result in all_results
        ]
    )

    coarse_best_index = int(
        np.argmin(
            coarse_scores
        )
    )

    # Fine sweep between the neighboring coarse candidates.
    if (
        0
        < coarse_best_index
        < len(coarse_candidates) - 1
    ):
        fine_candidates = (
            np.geomspace(
                coarse_candidates[
                    coarse_best_index - 1
                ],
                coarse_candidates[
                    coarse_best_index + 1
                ],
                9,
            )
        )

        fine_results = (
            evaluate_damping_candidates(
                hardware_rows,
                joint_name,
                fine_candidates,
                "fine",
            )
        )

        all_results.extend(
            fine_results
        )

    else:
        print()
        print(
            "WARNING: best coarse damping is at the search boundary."
        )
        print(
            "Expand the damping candidate range before treating it as final."
        )

    best_result = min(
        all_results,
        key=lambda result: result[
            score_name
        ],
    )

    best_damping = (
        best_result[
            "damping"
        ]
    )

    # Save sweep table.
    with open(
        DAMPING_SWEEP_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "stage",
                "joint",
                "damping",
                "theta_rmse_rad",
                "alpha_rmse_rad",
                "theta_dot_rmse_rad_per_s",
                "alpha_dot_rmse_rad_per_s",
                "selection_score",
            ]
        )

        for result in all_results:
            writer.writerow(
                [
                    result[
                        "stage"
                    ],
                    result[
                        "joint"
                    ],
                    result[
                        "damping"
                    ],
                    result[
                        "theta_rmse"
                    ],
                    result[
                        "alpha_rmse"
                    ],
                    result[
                        "theta_dot_rmse"
                    ],
                    result[
                        "alpha_dot_rmse"
                    ],
                    result[
                        score_name
                    ],
                ]
            )

    print()
    print(
        "Best damping candidate:",
        best_damping,
    )

    print(
        "Selection RMSE:",
        best_result[
            score_name
        ],
    )

    # Final simulation at selected value.
    if joint_name == "alpha":
        final_simulation = (
            run_mujoco_validation(
                hardware_rows,
                alpha_damping=best_damping,
                save_csv=True,
            )
        )
    else:
        final_simulation = (
            run_mujoco_validation(
                hardware_rows,
                theta_damping=best_damping,
                save_csv=True,
            )
        )

    return (
        best_damping,
        final_simulation,
    )


# ============================================================
# FINAL RESULTS
# ============================================================

def save_final_results(
    hardware_rows,
    simulation_rows,
    best_damping,
    damping_ratio_result,
):
    (
        metrics,
        common_time,
        sim,
        hw,
    ) = aligned_rmse_metrics(
        hardware_rows,
        simulation_rows,
    )

    with open(
        ALIGNED_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "time",
                "theta_sim",
                "theta_hw",
                "alpha_sim",
                "alpha_hw",
                "theta_dot_sim",
                "theta_dot_hw",
                "alpha_dot_sim",
                "alpha_dot_hw",
                "input_sim",
                "input_hw",
            ]
        )

        for i in range(
            len(common_time)
        ):
            writer.writerow(
                [
                    common_time[i],
                    sim[i, 1],
                    hw[i, 0],
                    sim[i, 2],
                    hw[i, 1],
                    sim[i, 3],
                    hw[i, 2],
                    sim[i, 4],
                    hw[i, 3],
                    sim[i, 5],
                    hw[i, 4],
                ]
            )

    with open(
        RESULTS_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "quantity",
                "value",
                "unit",
            ]
        )

        writer.writerow(
            [
                "best_joint_damping",
                best_damping,
                "N*m*s/rad",
            ]
        )

        writer.writerow(
            [
                "theta_rmse",
                metrics[
                    "theta_rmse"
                ],
                "rad",
            ]
        )

        writer.writerow(
            [
                "alpha_rmse",
                metrics[
                    "alpha_rmse"
                ],
                "rad",
            ]
        )

        writer.writerow(
            [
                "theta_dot_rmse",
                metrics[
                    "theta_dot_rmse"
                ],
                "rad/s",
            ]
        )

        writer.writerow(
            [
                "alpha_dot_rmse",
                metrics[
                    "alpha_dot_rmse"
                ],
                "rad/s",
            ]
        )

        if damping_ratio_result is not None:
            writer.writerow(
                [
                    "alpha_damping_ratio",
                    damping_ratio_result[
                        "damping_ratio"
                    ],
                    "dimensionless",
                ]
            )

            writer.writerow(
                [
                    "alpha_log_decrement",
                    damping_ratio_result[
                        "log_decrement"
                    ],
                    "dimensionless",
                ]
            )

    print()
    print("====================================================")
    print("FINAL VALIDATION RESULTS")
    print("====================================================")

    print(
        f"Theta RMSE     = "
        f"{metrics['theta_rmse']:.6f} rad "
        f"({np.rad2deg(metrics['theta_rmse']):.3f} deg)"
    )

    print(
        f"Alpha RMSE     = "
        f"{metrics['alpha_rmse']:.6f} rad "
        f"({np.rad2deg(metrics['alpha_rmse']):.3f} deg)"
    )

    print(
        f"Theta-dot RMSE = "
        f"{metrics['theta_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(metrics['theta_dot_rmse']):.3f} deg/s)"
    )

    print(
        f"Alpha-dot RMSE = "
        f"{metrics['alpha_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(metrics['alpha_dot_rmse']):.3f} deg/s)"
    )

    print(
        "Best MuJoCo joint damping =",
        best_damping,
        "N*m*s/rad",
    )

    if damping_ratio_result is not None:
        print(
            "Approx. hardware damping ratio =",
            damping_ratio_result[
                "damping_ratio"
            ],
        )

    print()
    print(
        "Results folder:",
        OUTPUT_DIR.resolve(),
    )


# ============================================================
# MAIN
# ============================================================

def preflight_check():
    xml_path = Path(XML_PATH)

    if not xml_path.exists():
        raise FileNotFoundError(
            f"Validation XML not found: {xml_path}"
        )

    mesh_dir = xml_path.parent / "meshes"

    expected_meshes = [
        "Furuta_Base.stl",
        "Furuta_RotArm.stl",
        "Furuta_Pendulum.stl",
    ]

    missing_meshes = [
        name
        for name in expected_meshes
        if not (mesh_dir / name).exists()
    ]

    if missing_meshes:
        raise FileNotFoundError(
            "Missing validation mesh files in "
            f"{mesh_dir}: {missing_meshes}"
        )

    if EXPERIMENT_MODE == "theta_pulse":
        if FULL_PWM_EQUIVALENT_TORQUE_NM is None:
            raise RuntimeError(
                "Theta-pulse validation is intentionally blocked until "
                "FULL_PWM_EQUIVALENT_TORQUE_NM is calibrated."
            )

    print("Preflight file/configuration check passed.")


def main():
    global XML_PATH
    parser = argparse.ArgumentParser(description="General hardware/model validation")
    parser.add_argument("--xml", type=Path, required=True,
                        help="Validation XML selected for this experiment")
    args = parser.parse_args()
    XML_PATH = str(args.xml.expanduser().resolve())
    preflight_check()
    mujoco.MjModel.from_xml_path(XML_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_hardware_rows = (
        collect_hardware_data()
    )

    hardware_rows = (
        prepare_hardware_rows(
            raw_hardware_rows
        )
    )

    damping_ratio_result = (
        estimate_alpha_damping_ratio(
            hardware_rows
        )
    )

    if (
        EXPERIMENT_MODE
        == "alpha_free_decay"
    ):
        if damping_ratio_result is None:
            print()
            print(
                "Damping-ratio estimate unavailable "
                "(not enough clean decay peaks)."
            )
        else:
            print()
            print(
                "Approximate damping ratio from "
                "hardware free decay:",
                damping_ratio_result[
                    "damping_ratio"
                ],
            )

    (
        best_damping,
        simulation_rows,
    ) = run_damping_sweep(
        hardware_rows
    )

    save_final_results(
        hardware_rows,
        simulation_rows,
        best_damping,
        damping_ratio_result,
    )


if __name__ == "__main__":
    main()