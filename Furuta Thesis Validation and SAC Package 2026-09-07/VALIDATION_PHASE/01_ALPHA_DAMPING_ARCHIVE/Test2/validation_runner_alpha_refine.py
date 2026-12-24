import csv
import time
from pathlib import Path

import mujoco
import numpy as np
import serial


# ============================================================
# USER SETTINGS
# ============================================================

SERIAL_PORT = "COM4"          # Change to your Arduino Nano COM port
BAUD_RATE = 115200

SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = SCRIPT_DIR / "furuta_validation_measured.xml"

FILTER_CUTOFF_HZ = 15.0
FRAME_SKIP = 5                 # 0.002 s physics step x 5 = 0.010 s = 100 Hz

SERIAL_TIMEOUT_SECONDS = 20.0
REQUIRE_MANUAL_CONFIRMATION = True

# Release detection for the pendulum free-decay test.
ALPHA_RELEASE_THRESHOLD_RAD = np.deg2rad(2.0)

# Require at least this much usable decay data after release.
MIN_ANALYSIS_TIME_SECONDS = 8.0

# The rotating arm should be physically secured during this test.
MAX_ALLOWED_THETA_MOTION_RAD = np.deg2rad(1.0)

# Coarse MuJoCo alpha-joint damping candidates.
ALPHA_DAMPING_VALUES = np.array(
    [
        5e-4,
        7.5e-4,
        1.0e-3,
        1.25e-3,
        1.5e-3,
        1.75e-3,
        2.0e-3,
        2.5e-3,
        3.0e-3,
        4.0e-3,
        5.0e-3,
    ],
    dtype=np.float64,
)


# ============================================================
# OUTPUT FILES
# ============================================================

OUTPUT_DIR = SCRIPT_DIR / "validation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HARDWARE_FULL_CSV = OUTPUT_DIR / "hardware_data_full.csv"
HARDWARE_CSV = OUTPUT_DIR / "hardware_data.csv"
SIMULATION_CSV = OUTPUT_DIR / "simulation_data.csv"
ALIGNED_CSV = OUTPUT_DIR / "aligned_validation_data.csv"
DAMPING_SWEEP_CSV = OUTPUT_DIR / "damping_sweep_results.csv"
RESULTS_CSV = OUTPUT_DIR / "validation_results.csv"


# ============================================================
# BASIC HELPERS
# ============================================================

def wrap_to_pi(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def unwrap_delta(current_wrapped, previous_wrapped):
    delta = current_wrapped - previous_wrapped

    if delta > np.pi:
        delta -= 2.0 * np.pi
    elif delta < -np.pi:
        delta += 2.0 * np.pi

    return delta


def calculate_rmse(simulated, hardware):
    simulated = np.asarray(simulated, dtype=np.float64)
    hardware = np.asarray(hardware, dtype=np.float64)

    return float(
        np.sqrt(
            np.mean(
                (simulated - hardware) ** 2
            )
        )
    )


def save_state_csv(path, rows):
    with open(path, "w", newline="") as file:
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

        writer.writerows(rows)


# ============================================================
# PREFLIGHT CHECK
# ============================================================

def preflight_check():
    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"Validation XML not found: {XML_PATH}"
        )

    mesh_dir = XML_PATH.parent / "meshes"

    required_meshes = [
        "Furuta_Base.stl",
        "Furuta_RotArm.stl",
        "Furuta_Pendulum.stl",
    ]

    missing = [
        name
        for name in required_meshes
        if not (mesh_dir / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing mesh files in {mesh_dir}: {missing}"
        )

    # Load once now so XML/mesh errors are caught before opening the serial port.
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))

    theta_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "theta",
    )

    alpha_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "alpha",
    )

    if theta_joint_id < 0:
        raise RuntimeError('MuJoCo joint "theta" was not found.')

    if alpha_joint_id < 0:
        raise RuntimeError('MuJoCo joint "alpha" was not found.')

    control_dt = model.opt.timestep * FRAME_SKIP

    print("Preflight check passed.")
    print(f"MuJoCo physics dt = {model.opt.timestep:.6f} s")
    print(f"Validation sample dt = {control_dt:.6f} s")
    print(f"Validation rate = {1.0 / control_dt:.1f} Hz")


# ============================================================
# HARDWARE COLLECTION
# ============================================================

def collect_hardware_data():
    print()
    print("====================================================")
    print("PENDULUM FREE-DECAY HARDWARE TEST")
    print("====================================================")
    print("Serial port:", SERIAL_PORT)

    with serial.Serial(
        port=SERIAL_PORT,
        baudrate=BAUD_RATE,
        timeout=0.2,
    ) as ser:

        # Classic Arduino Nano commonly resets when serial is opened.
        time.sleep(2.0)
        ser.reset_input_buffer()

        if REQUIRE_MANUAL_CONFIRMATION:
            print()
            print("- Keep the 24 V motor supply OFF.")
            print("- Physically secure the rotating arm.")
            print("- Hold the pendulum about 10-20 degrees from DOWNWARD.")
            print("- Press ENTER while still holding the pendulum.")
            print("- Release it about 1 second after START.")

            input("\nPress ENTER when ready...")

        ser.write(b"START_ALPHA\n")
        ser.flush()

        print("START_ALPHA sent.")

        rows = []
        experiment_started = False
        start_wait = time.perf_counter()

        while True:
            if (
                time.perf_counter() - start_wait
                > SERIAL_TIMEOUT_SECONDS
            ):
                raise TimeoutError(
                    "Timed out while waiting for Arduino data."
                )

            line = (
                ser.readline()
                .decode("utf-8", errors="ignore")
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

            if line.startswith("timestamp_ms"):
                continue

            parts = line.split(",")

            if len(parts) != 6:
                print("Skipping malformed line:", line)
                continue

            try:
                timestamp_ms = float(parts[0])
                theta = float(parts[1])
                alpha = float(parts[2])
                theta_dot = float(parts[3])
                alpha_dot = float(parts[4])
                normalized_input = float(parts[5])
            except ValueError:
                print("Skipping non-numeric line:", line)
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

    rows = np.asarray(rows, dtype=np.float64)

    save_state_csv(
        HARDWARE_FULL_CSV,
        rows,
    )

    print(f"Collected {len(rows)} hardware samples.")
    print("Saved:", HARDWARE_FULL_CSV)

    return rows


# ============================================================
# RELEASE DETECTION / HARDWARE PREPARATION
# ============================================================

def find_release_index(rows):
    time_values = rows[:, 0]
    alpha_values = rows[:, 2]

    # Pendulum should still be held during the first ~0.30 s.
    baseline_mask = (
        time_values
        <= time_values[0] + 0.30
    )

    if np.sum(baseline_mask) >= 3:
        held_alpha = np.median(
            alpha_values[baseline_mask]
        )
    else:
        baseline_count = min(20, len(rows))
        held_alpha = np.median(
            alpha_values[:baseline_count]
        )

    angle_change = np.abs(
        wrap_to_pi(
            alpha_values - held_alpha
        )
    )

    # Require three consecutive samples beyond threshold.
    for index in range(len(rows) - 2):
        if np.all(
            angle_change[index:index + 3]
            >= ALPHA_RELEASE_THRESHOLD_RAD
        ):
            return index

    raise RuntimeError(
        "Pendulum release could not be detected. "
        "Inspect the encoder data or use a larger starting displacement."
    )


def prepare_hardware_data(raw_rows):
    release_index = find_release_index(raw_rows)

    rows = raw_rows[release_index:].copy()

    original_release_time = rows[0, 0]

    # Make the detected release instant t = 0.
    rows[:, 0] -= rows[0, 0]

    theta_peak_to_peak = (
        np.max(rows[:, 1])
        - np.min(rows[:, 1])
    )

    if theta_peak_to_peak > MAX_ALLOWED_THETA_MOTION_RAD:
        raise RuntimeError(
            "The rotating arm moved too much during the alpha test: "
            f"{np.rad2deg(theta_peak_to_peak):.3f} deg peak-to-peak. "
            "Secure the arm and repeat the experiment."
        )

    if rows[-1, 0] < MIN_ANALYSIS_TIME_SECONDS:
        print(
            "WARNING: only "
            f"{rows[-1, 0]:.2f} s of free-decay data "
            "remains after release."
        )

    save_state_csv(
        HARDWARE_CSV,
        rows,
    )

    print(
        f"Detected release at original hardware time "
        f"{original_release_time:.3f} s."
    )

    print("Saved:", HARDWARE_CSV)

    return rows


# ============================================================
# OPTIONAL HARDWARE DAMPING-RATIO ESTIMATE
# ============================================================

def estimate_damping_ratio(hardware_rows):
    """
    Approximate damping ratio zeta using logarithmic decrement.

    Thesis convention:
        alpha = 0 at upright
        alpha = +/-pi at downward

    The free-decay test is performed around downward.
    """

    t = hardware_rows[:, 0]

    beta = wrap_to_pi(
        hardware_rows[:, 2] - np.pi
    )

    amplitude = np.abs(beta)

    if len(amplitude) < 10:
        return None

    # Small moving-average smoothing for peak detection only.
    window = 5
    kernel = np.ones(window) / window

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

    min_peak_distance_samples = max(
        1,
        int(0.20 / dt_median),
    )

    peak_indices = []
    last_peak_index = -min_peak_distance_samples

    for index in range(1, len(smooth) - 1):
        is_peak = (
            smooth[index] > smooth[index - 1]
            and smooth[index] >= smooth[index + 1]
        )

        is_large_enough = (
            smooth[index] >= np.deg2rad(1.0)
        )

        is_far_enough = (
            index - last_peak_index
            >= min_peak_distance_samples
        )

        if (
            is_peak
            and is_large_enough
            and is_far_enough
        ):
            peak_indices.append(index)
            last_peak_index = index

    if len(peak_indices) < 3:
        return None

    peak_amplitudes = smooth[peak_indices]

    decrements = []

    # abs(beta) gives alternating half-cycle peaks.
    # Comparing peak i with i+2 is approximately one full cycle.
    for index in range(len(peak_amplitudes) - 2):
        amplitude_1 = peak_amplitudes[index]
        amplitude_2 = peak_amplitudes[index + 2]

        if (
            amplitude_1 > amplitude_2
            and amplitude_2 > 0
        ):
            decrements.append(
                np.log(
                    amplitude_1 / amplitude_2
                )
            )

    if not decrements:
        return None

    log_decrement = float(
        np.mean(decrements)
    )

    damping_ratio = (
        log_decrement
        / np.sqrt(
            4.0 * np.pi**2
            + log_decrement**2
        )
    )

    return {
        "damping_ratio": float(damping_ratio),
        "log_decrement": log_decrement,
        "peak_count": len(peak_indices),
    }


# ============================================================
# MUJOCO FREE-DECAY SIMULATION
# ============================================================

def run_simulation(
    hardware_rows,
    alpha_damping,
    save_csv=False,
):
    model = mujoco.MjModel.from_xml_path(
        str(XML_PATH)
    )

    data = mujoco.MjData(model)

    theta_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "theta",
    )

    alpha_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "alpha",
    )

    theta_qpos_id = model.jnt_qposadr[
        theta_joint_id
    ]

    alpha_qpos_id = model.jnt_qposadr[
        alpha_joint_id
    ]

    theta_dof_id = model.jnt_dofadr[
        theta_joint_id
    ]

    alpha_dof_id = model.jnt_dofadr[
        alpha_joint_id
    ]

    # Sweep only the pendulum-joint viscous damping.
    model.dof_damping[
        alpha_dof_id
    ] = float(alpha_damping)

    hardware_time = hardware_rows[:, 0]

    experiment_time = hardware_time[-1]

    theta_initial = hardware_rows[0, 1]
    alpha_initial = hardware_rows[0, 2]

    # Use measured filtered alpha velocity at detected release.
    alpha_dot_initial = hardware_rows[0, 4]

    mujoco.mj_resetData(
        model,
        data,
    )

    data.qpos[
        theta_qpos_id
    ] = theta_initial

    # Existing thesis convention:
    # alpha_thesis = alpha_raw_mujoco - pi
    data.qpos[
        alpha_qpos_id
    ] = alpha_initial + np.pi

    data.qvel[
        theta_dof_id
    ] = 0.0

    data.qvel[
        alpha_dof_id
    ] = alpha_dot_initial

    mujoco.mj_forward(
        model,
        data,
    )

    previous_theta_wrapped = wrap_to_pi(
        theta_initial
    )

    previous_alpha_wrapped = wrap_to_pi(
        alpha_initial
    )

    theta_continuous = previous_theta_wrapped
    alpha_continuous = previous_alpha_wrapped

    previous_theta_continuous = theta_continuous
    previous_alpha_continuous = alpha_continuous

    theta_dot_filtered = 0.0
    alpha_dot_filtered = alpha_dot_initial

    rows = []

    while data.time < experiment_time:
        previous_time = data.time

        # Alpha free decay uses zero motor command.
        if model.nu > 0:
            data.ctrl[:] = 0.0

        for _ in range(FRAME_SKIP):
            mujoco.mj_step(
                model,
                data,
            )

            # The real rotating arm is physically secured for this test.
            # Keep theta fixed in the simulation as well.
            data.qpos[
                theta_qpos_id
            ] = theta_initial

            data.qvel[
                theta_dof_id
            ] = 0.0

            mujoco.mj_forward(
                model,
                data,
            )

        dt = data.time - previous_time

        theta_raw = data.qpos[
            theta_qpos_id
        ]

        alpha_raw = (
            data.qpos[
                alpha_qpos_id
            ]
            - np.pi
        )

        theta_wrapped = wrap_to_pi(
            theta_raw
        )

        alpha_wrapped = wrap_to_pi(
            alpha_raw
        )

        theta_delta = unwrap_delta(
            theta_wrapped,
            previous_theta_wrapped,
        )

        alpha_delta = unwrap_delta(
            alpha_wrapped,
            previous_alpha_wrapped,
        )

        theta_continuous += theta_delta
        alpha_continuous += alpha_delta

        theta_dot_raw = (
            theta_continuous
            - previous_theta_continuous
        ) / dt

        alpha_dot_raw = (
            alpha_continuous
            - previous_alpha_continuous
        ) / dt

        rc = (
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
                rc + dt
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

        previous_theta_wrapped = theta_wrapped
        previous_alpha_wrapped = alpha_wrapped

        previous_theta_continuous = theta_continuous
        previous_alpha_continuous = alpha_continuous

        rows.append(
            [
                data.time,
                theta_continuous,
                alpha_continuous,
                theta_dot_filtered,
                alpha_dot_filtered,
                0.0,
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
# ALIGNMENT + RMSE
# ============================================================

def calculate_aligned_metrics(
    hardware_rows,
    simulation_rows,
):
    hardware_time = hardware_rows[:, 0]
    simulation_time = simulation_rows[:, 0]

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

    common_time = simulation_time[mask]
    simulation = simulation_rows[mask]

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
            for column in range(1, 6)
        ]
    )

    metrics = {
        "theta_rmse": calculate_rmse(
            simulation[:, 1],
            hardware_interpolated[:, 0],
        ),
        "alpha_rmse": calculate_rmse(
            simulation[:, 2],
            hardware_interpolated[:, 1],
        ),
        "theta_dot_rmse": calculate_rmse(
            simulation[:, 3],
            hardware_interpolated[:, 2],
        ),
        "alpha_dot_rmse": calculate_rmse(
            simulation[:, 4],
            hardware_interpolated[:, 3],
        ),
    }

    return (
        metrics,
        common_time,
        simulation,
        hardware_interpolated,
    )


# ============================================================
# COARSE + FINE ALPHA-DAMPING SWEEP
# ============================================================

def evaluate_candidates(
    hardware_rows,
    candidates,
    stage,
):
    results = []

    for damping in candidates:
        simulation_rows = run_simulation(
            hardware_rows,
            alpha_damping=float(damping),
            save_csv=False,
        )

        metrics, _, _, _ = (
            calculate_aligned_metrics(
                hardware_rows,
                simulation_rows,
            )
        )

        result = {
            "stage": stage,
            "damping": float(damping),
            **metrics,
        }

        results.append(result)

        print(
            f"{stage:6s} | "
            f"b_alpha={damping:.8g} | "
            f"alpha RMSE={metrics['alpha_rmse']:.6f} rad | "
            f"alpha_dot RMSE={metrics['alpha_dot_rmse']:.6f} rad/s"
        )

    return results


def run_damping_search(hardware_rows):
    print()
    print("====================================================")
    print("ALPHA DAMPING SEARCH")
    print("====================================================")

    coarse_results = evaluate_candidates(
        hardware_rows,
        ALPHA_DAMPING_VALUES,
        "coarse",
    )

    coarse_scores = np.asarray(
        [
            result["alpha_rmse"]
            for result in coarse_results
        ]
    )

    best_coarse_index = int(
        np.argmin(coarse_scores)
    )

    all_results = list(coarse_results)

    if (
        0
        < best_coarse_index
        < len(ALPHA_DAMPING_VALUES) - 1
    ):
        lower = ALPHA_DAMPING_VALUES[
            best_coarse_index - 1
        ]

        upper = ALPHA_DAMPING_VALUES[
            best_coarse_index + 1
        ]

        fine_candidates = np.geomspace(
            lower,
            upper,
            9,
        )

        fine_results = evaluate_candidates(
            hardware_rows,
            fine_candidates,
            "fine",
        )

        all_results.extend(
            fine_results
        )

    else:
        print()
        print(
            "WARNING: the best coarse damping is on the "
            "edge of the search range."
        )

        print(
            "Expand ALPHA_DAMPING_VALUES before treating "
            "the value as final."
        )

    best_result = min(
        all_results,
        key=lambda result: result["alpha_rmse"],
    )

    best_damping = best_result["damping"]

    with open(
        DAMPING_SWEEP_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "stage",
                "alpha_damping_Nm_s_per_rad",
                "theta_rmse_rad",
                "alpha_rmse_rad",
                "theta_dot_rmse_rad_per_s",
                "alpha_dot_rmse_rad_per_s",
            ]
        )

        for result in all_results:
            writer.writerow(
                [
                    result["stage"],
                    result["damping"],
                    result["theta_rmse"],
                    result["alpha_rmse"],
                    result["theta_dot_rmse"],
                    result["alpha_dot_rmse"],
                ]
            )

    final_simulation = run_simulation(
        hardware_rows,
        alpha_damping=best_damping,
        save_csv=True,
    )

    print()
    print(
        f"Best alpha damping = "
        f"{best_damping:.8g} N*m*s/rad"
    )

    return (
        best_damping,
        final_simulation,
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

def save_final_outputs(
    hardware_rows,
    simulation_rows,
    best_damping,
    damping_ratio_result,
):
    (
        metrics,
        common_time,
        simulation,
        hardware,
    ) = calculate_aligned_metrics(
        hardware_rows,
        simulation_rows,
    )

    with open(
        ALIGNED_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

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

        for index in range(len(common_time)):
            writer.writerow(
                [
                    common_time[index],
                    simulation[index, 1],
                    hardware[index, 0],
                    simulation[index, 2],
                    hardware[index, 1],
                    simulation[index, 3],
                    hardware[index, 2],
                    simulation[index, 4],
                    hardware[index, 3],
                    simulation[index, 5],
                    hardware[index, 4],
                ]
            )

    with open(
        RESULTS_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "quantity",
                "value",
                "unit",
            ]
        )

        writer.writerow(
            [
                "best_alpha_joint_damping",
                best_damping,
                "N*m*s/rad",
            ]
        )

        writer.writerow(
            [
                "theta_rmse",
                metrics["theta_rmse"],
                "rad",
            ]
        )

        writer.writerow(
            [
                "alpha_rmse",
                metrics["alpha_rmse"],
                "rad",
            ]
        )

        writer.writerow(
            [
                "theta_dot_rmse",
                metrics["theta_dot_rmse"],
                "rad/s",
            ]
        )

        writer.writerow(
            [
                "alpha_dot_rmse",
                metrics["alpha_dot_rmse"],
                "rad/s",
            ]
        )

        if damping_ratio_result is not None:
            writer.writerow(
                [
                    "hardware_damping_ratio",
                    damping_ratio_result[
                        "damping_ratio"
                    ],
                    "dimensionless",
                ]
            )

            writer.writerow(
                [
                    "hardware_log_decrement",
                    damping_ratio_result[
                        "log_decrement"
                    ],
                    "dimensionless",
                ]
            )

    print()
    print("====================================================")
    print("FINAL RESULTS")
    print("====================================================")

    print(
        f"Best b_alpha = "
        f"{best_damping:.8g} N*m*s/rad"
    )

    print(
        f"Alpha RMSE = "
        f"{metrics['alpha_rmse']:.6f} rad "
        f"({np.rad2deg(metrics['alpha_rmse']):.3f} deg)"
    )

    print(
        f"Alpha-dot RMSE = "
        f"{metrics['alpha_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(metrics['alpha_dot_rmse']):.3f} deg/s)"
    )

    if damping_ratio_result is not None:
        print(
            f"Approx. hardware damping ratio zeta = "
            f"{damping_ratio_result['damping_ratio']:.6f}"
        )

    print()
    print(
        "Results saved in:",
        OUTPUT_DIR.resolve(),
    )


# ============================================================
# MAIN
# ============================================================

def main():
    preflight_check()

    # --------------------------------------------------------
    # REUSE THE ALREADY-COLLECTED HARDWARE FREE-DECAY DATA
    # --------------------------------------------------------
    #
    # This refinement run does NOT open the Arduino serial port
    # and does NOT ask you to perform another physical release.
    # It reuses validation_results/hardware_data.csv so every
    # damping candidate is compared against the exact same test.
    #
    if not HARDWARE_CSV.exists():
        raise FileNotFoundError(
            "Existing hardware_data.csv was not found at:\n"
            f"{HARDWARE_CSV}\n\n"
            "Run validation_runner_alpha_only.py first to collect "
            "a valid hardware free-decay test."
        )

    hardware_rows = np.loadtxt(
        HARDWARE_CSV,
        delimiter=",",
        skiprows=1,
        dtype=np.float64,
    )

    if hardware_rows.ndim == 1:
        hardware_rows = hardware_rows.reshape(1, -1)

    if hardware_rows.shape[1] != 6:
        raise RuntimeError(
            "hardware_data.csv should contain six columns: "
            "time, theta, alpha, theta_dot, alpha_dot, input."
        )

    print()
    print("====================================================")
    print("REUSING EXISTING HARDWARE FREE-DECAY DATA")
    print("====================================================")
    print("Loaded:", HARDWARE_CSV)
    print(f"Samples: {len(hardware_rows)}")
    print(
        f"Duration: {hardware_rows[-1, 0] - hardware_rows[0, 0]:.3f} s"
    )

    damping_ratio_result = estimate_damping_ratio(
        hardware_rows
    )

    if damping_ratio_result is None:
        print()
        print(
            "Damping-ratio estimate was not available "
            "from the detected peaks."
        )
    else:
        print()
        print(
            "Approximate hardware damping ratio:",
            damping_ratio_result["damping_ratio"],
        )

    (
        best_damping,
        simulation_rows,
    ) = run_damping_search(
        hardware_rows
    )

    save_final_outputs(
        hardware_rows,
        simulation_rows,
        best_damping,
        damping_ratio_result,
    )


if __name__ == "__main__":
    main()
