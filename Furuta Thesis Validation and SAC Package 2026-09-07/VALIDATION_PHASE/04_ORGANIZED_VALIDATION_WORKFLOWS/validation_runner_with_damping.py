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

SERIAL_PORT = "COM5"          # Change to your Arduino Nano COM port
BAUD_RATE = 115200

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "validation_results" / "with_damping"
HARDWARE_CSV = OUTPUT_DIR / "hardware_data.csv"
SIMULATION_CSV = OUTPUT_DIR / "simulation_data.csv"
ALIGNED_CSV = OUTPUT_DIR / "aligned_validation_data.csv"
RESULTS_CSV = OUTPUT_DIR / "validation_results.csv"

FILTER_CUTOFF_HZ = 15.0      # Must match the Arduino code

# Safety timeout. The Arduino experiment itself is currently 5 s,
# so this simply prevents Python from waiting forever.
SERIAL_TIMEOUT_SECONDS = 15.0

# If True, Python waits for you to press ENTER before sending START.
# Keep this True while developing the physical setup.
REQUIRE_MANUAL_CONFIRMATION = True


# ============================================================
# AUTOMATED DAMPING SEARCH
# ============================================================

# Recommended identification order:
#   1) alpha damping using a pendulum free-decay test
#   2) theta damping using an arm step/pulse test
DAMPING_SEARCH_JOINT = "alpha"

ALPHA_DAMPING_VALUES = np.array(
    [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
    dtype=np.float64,
)

THETA_DAMPING_VALUES = np.array(
    [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
    dtype=np.float64,
)

DAMPING_SWEEP_CSV = OUTPUT_DIR / "damping_sweep_results.csv"



# ============================================================
# ANGLE / VELOCITY PROCESSING
# ============================================================

def wrap_to_pi(angle):
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )


def unwrap_delta(current_wrapped, previous_wrapped):
    delta = current_wrapped - previous_wrapped

    if delta > np.pi:
        delta -= 2.0 * np.pi
    elif delta < -np.pi:
        delta += 2.0 * np.pi

    return delta


# ============================================================
# HARDWARE DATA COLLECTION
# ============================================================

def collect_hardware_data():
    """
    Connect to Arduino, send START, receive the streamed state data,
    and save it to hardware_data.csv.

    Arduino is expected to send:
        BEGIN
        timestamp_ms,theta,alpha,theta_dot,alpha_dot,input
        ...
        END
    """

    print()
    print("====================================================")
    print("HARDWARE VALIDATION")
    print("====================================================")
    print("Serial port:", SERIAL_PORT)

    with serial.Serial(
        port=SERIAL_PORT,
        baudrate=BAUD_RATE,
        timeout=0.2,
    ) as ser:

        # Classic Nano may reset when the serial port opens.
        time.sleep(2.0)

        # Remove startup text still waiting in the buffer.
        ser.reset_input_buffer()

        if REQUIRE_MANUAL_CONFIRMATION:
            print()
            print("Check that:")
            print("- the mechanism can move safely")
            print("- encoder zero/direction values are calibrated")
            print("- the motor driver and power wiring are correct")
            print("- no person/object is inside the mechanism's travel")
            input(
                "\nPress ENTER to send START to the Arduino..."
            )

        print()
        print("Sending START...")

        ser.write(b"START\n")
        ser.flush()

        experiment_started = False
        rows = []

        start_wait = time.perf_counter()

        while True:
            if (
                time.perf_counter() - start_wait
                > SERIAL_TIMEOUT_SECONDS
            ):
                raise TimeoutError(
                    "Timed out while waiting for Arduino validation data."
                )

            line = (
                ser.readline()
                .decode("utf-8", errors="ignore")
                .strip()
            )

            if not line:
                continue

            print("Arduino:", line)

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

            # Ignore the CSV header.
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

    with open(
        HARDWARE_CSV,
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

        writer.writerows(rows)

    print()
    print(
        f"Hardware collection complete: {len(rows)} samples"
    )
    print("Saved:", HARDWARE_CSV)

    return rows


# ============================================================
# MUJOCO SIMULATION
# ============================================================

def normalized_to_mujoco_control(
    normalized_input,
    action_low,
    action_high,
):
    """
    Convert Arduino's normalized signed PWM command (-1 to +1)
    into the MuJoCo actuator control range.

    Example:
        normalized_input = +0.1569
        ctrlrange = [-0.1, +0.1]
        MuJoCo control = +0.01569

    This matches command fraction. The physical PWM-to-torque
    actuator model may still need calibration during validation.
    """

    normalized_input = float(
        np.clip(
            normalized_input,
            -1.0,
            1.0,
        )
    )

    action_scale = (
        action_high - action_low
    ) / 2.0

    action_bias = (
        action_high + action_low
    ) / 2.0

    return (
        action_bias
        + normalized_input * action_scale
    )


def run_mujoco_validation(
    hardware_rows,
    theta_damping=None,
    alpha_damping=None,
    save_csv=True,
):
    """
    Run MuJoCo using:
      - the first measured hardware state as the initial state
      - the recorded hardware input trajectory as the excitation
      - the same finite-difference + low-pass velocity processing
        used by the Arduino
    """

    print()
    print("====================================================")
    print("MUJOCO VALIDATION")
    print("====================================================")

    env = FurutaEnv()

    model = env.model
    data = env.data

    frame_skip = env.frame_skip

    # Optional joint-damping overrides.
    if theta_damping is not None:
        theta_joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "theta",
        )

        if theta_joint_id < 0:
            raise RuntimeError('MuJoCo joint "theta" was not found.')

        theta_dof_id = model.jnt_dofadr[theta_joint_id]
        model.dof_damping[theta_dof_id] = float(theta_damping)

    if alpha_damping is not None:
        alpha_joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "alpha",
        )

        if alpha_joint_id < 0:
            raise RuntimeError('MuJoCo joint "alpha" was not found.')

        alpha_dof_id = model.jnt_dofadr[alpha_joint_id]
        model.dof_damping[alpha_dof_id] = float(alpha_damping)


    action_low = float(
        env.action_space.low[0]
    )

    action_high = float(
        env.action_space.high[0]
    )

    # --------------------------------------------------------
    # Hardware trajectory
    # --------------------------------------------------------

    hardware_time = hardware_rows[:, 0].copy()

    # Make first collected sample t = 0.
    hardware_time -= hardware_time[0]

    hardware_input = hardware_rows[:, 5]

    experiment_time = hardware_time[-1]

    # Initial conditions from first measured hardware state.
    theta_initial = hardware_rows[0, 1]
    alpha_initial = hardware_rows[0, 2]
    theta_dot_initial = hardware_rows[0, 3]
    alpha_dot_initial = hardware_rows[0, 4]

    # --------------------------------------------------------
    # Reset MuJoCo
    # --------------------------------------------------------

    mujoco.mj_resetData(
        model,
        data,
    )

    # Thesis convention:
    # alpha_thesis = raw_alpha_mujoco - pi
    #
    # Therefore:
    # raw_alpha_mujoco = alpha_thesis + pi

    data.qpos[0] = theta_initial
    data.qpos[1] = alpha_initial + np.pi

    data.qvel[0] = theta_dot_initial
    data.qvel[1] = alpha_dot_initial

    mujoco.mj_forward(
        model,
        data,
    )

    # --------------------------------------------------------
    # Initialize the same velocity-processing chain
    # --------------------------------------------------------

    theta_wrapped = wrap_to_pi(
        theta_initial
    )

    alpha_wrapped = wrap_to_pi(
        alpha_initial
    )

    previous_theta_wrapped = theta_wrapped
    previous_alpha_wrapped = alpha_wrapped

    theta_continuous = theta_wrapped
    alpha_continuous = alpha_wrapped

    previous_theta_continuous = (
        theta_continuous
    )

    previous_alpha_continuous = (
        alpha_continuous
    )

    theta_dot_filtered = 0.0
    alpha_dot_filtered = 0.0

    first_sample = True

    rows = []

    # --------------------------------------------------------
    # Run simulation
    # --------------------------------------------------------

    while data.time < experiment_time:
        time_before_step = data.time

        # Use the actual input command recorded during the
        # hardware experiment, interpolated to simulation time.
        normalized_input = float(
            np.interp(
                data.time,
                hardware_time,
                hardware_input,
            )
        )

        mujoco_control = (
            normalized_to_mujoco_control(
                normalized_input,
                action_low,
                action_high,
            )
        )

        data.ctrl[0] = mujoco_control

        for _ in range(frame_skip):
            mujoco.mj_step(
                model,
                data,
            )

        dt = (
            data.time
            - time_before_step
        )

        # ----------------------------------------------------
        # Read MuJoCo positions
        # ----------------------------------------------------

        theta_sim = data.qpos[0]

        alpha_sim = (
            data.qpos[1]
            - np.pi
        )

        # ----------------------------------------------------
        # Mimic encoder wrapping
        # ----------------------------------------------------

        theta_wrapped = wrap_to_pi(
            theta_sim
        )

        alpha_wrapped = wrap_to_pi(
            alpha_sim
        )

        # ----------------------------------------------------
        # Same velocity calculation as Arduino
        # ----------------------------------------------------

        if first_sample:
            theta_continuous = (
                theta_wrapped
            )

            alpha_continuous = (
                alpha_wrapped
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

            theta_dot_filtered = 0.0
            alpha_dot_filtered = 0.0

            first_sample = False

        else:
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
                    RC
                    + dt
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
        with open(
            SIMULATION_CSV,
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

            writer.writerows(rows)

        print(
            f"MuJoCo simulation complete: {len(rows)} samples"
        )
        print("Saved:", SIMULATION_CSV)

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


def calculate_validation_rmse(
    hardware_rows,
    simulation_rows,
):
    """
    Interpolate the hardware measurements onto the exact
    MuJoCo timestamps, then calculate RMSE for all four states.
    """

    print()
    print("====================================================")
    print("RMSE VALIDATION")
    print("====================================================")

    hardware_time = (
        hardware_rows[:, 0].copy()
    )

    simulation_time = (
        simulation_rows[:, 0].copy()
    )

    # Make hardware first sample t = 0.
    hardware_time -= hardware_time[0]

    # Use only timestamps where both datasets overlap.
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
        simulation_time[mask]
    )

    sim = simulation_rows[mask]

    if len(common_time) < 2:
        raise RuntimeError(
            "Not enough overlapping timestamps for RMSE calculation."
        )

    # --------------------------------------------------------
    # Interpolate hardware onto MuJoCo timestamps
    # --------------------------------------------------------

    hw_theta = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 1],
    )

    hw_alpha = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 2],
    )

    hw_theta_dot = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 3],
    )

    hw_alpha_dot = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 4],
    )

    hw_input = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 5],
    )

    # --------------------------------------------------------
    # Calculate individual RMSE values
    # --------------------------------------------------------

    theta_rmse = calculate_rmse(
        sim[:, 1],
        hw_theta,
    )

    alpha_rmse = calculate_rmse(
        sim[:, 2],
        hw_alpha,
    )

    theta_dot_rmse = calculate_rmse(
        sim[:, 3],
        hw_theta_dot,
    )

    alpha_dot_rmse = calculate_rmse(
        sim[:, 4],
        hw_alpha_dot,
    )

    # --------------------------------------------------------
    # Save aligned data
    # --------------------------------------------------------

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

        for i in range(
            len(common_time)
        ):
            writer.writerow(
                [
                    common_time[i],

                    sim[i, 1],
                    hw_theta[i],

                    sim[i, 2],
                    hw_alpha[i],

                    sim[i, 3],
                    hw_theta_dot[i],

                    sim[i, 4],
                    hw_alpha_dot[i],

                    sim[i, 5],
                    hw_input[i],
                ]
            )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    with open(
        RESULTS_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "metric",
                "rmse_si",
                "rmse_deg_or_deg_per_s",
            ]
        )

        writer.writerow(
            [
                "theta",
                theta_rmse,
                np.rad2deg(theta_rmse),
            ]
        )

        writer.writerow(
            [
                "alpha",
                alpha_rmse,
                np.rad2deg(alpha_rmse),
            ]
        )

        writer.writerow(
            [
                "theta_dot",
                theta_dot_rmse,
                np.rad2deg(theta_dot_rmse),
            ]
        )

        writer.writerow(
            [
                "alpha_dot",
                alpha_dot_rmse,
                np.rad2deg(alpha_dot_rmse),
            ]
        )

    print()
    print("VALIDATION RESULTS")
    print()

    print(
        f"Theta RMSE      = {theta_rmse:.6f} rad "
        f"({np.rad2deg(theta_rmse):.3f} deg)"
    )

    print(
        f"Alpha RMSE      = {alpha_rmse:.6f} rad "
        f"({np.rad2deg(alpha_rmse):.3f} deg)"
    )

    print(
        f"Theta-dot RMSE  = {theta_dot_rmse:.6f} rad/s "
        f"({np.rad2deg(theta_dot_rmse):.3f} deg/s)"
    )

    print(
        f"Alpha-dot RMSE  = {alpha_dot_rmse:.6f} rad/s "
        f"({np.rad2deg(alpha_dot_rmse):.3f} deg/s)"
    )

    print()
    print("Saved:", ALIGNED_CSV)
    print("Saved:", RESULTS_CSV)

    return {
        "theta_rmse": theta_rmse,
        "alpha_rmse": alpha_rmse,
        "theta_dot_rmse": theta_dot_rmse,
        "alpha_dot_rmse": alpha_dot_rmse,
    }



# ============================================================
# DAMPING SWEEP
# ============================================================

def calculate_rmse_metrics_only(
    hardware_rows,
    simulation_rows,
):
    hardware_time = hardware_rows[:, 0].copy()
    simulation_time = simulation_rows[:, 0].copy()

    hardware_time -= hardware_time[0]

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
    sim = simulation_rows[mask]

    if len(common_time) < 2:
        raise RuntimeError(
            "Not enough overlapping timestamps for RMSE calculation."
        )

    hw_theta = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 1],
    )

    hw_alpha = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 2],
    )

    hw_theta_dot = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 3],
    )

    hw_alpha_dot = np.interp(
        common_time,
        hardware_time,
        hardware_rows[:, 4],
    )

    return {
        "theta_rmse": calculate_rmse(
            sim[:, 1],
            hw_theta,
        ),
        "alpha_rmse": calculate_rmse(
            sim[:, 2],
            hw_alpha,
        ),
        "theta_dot_rmse": calculate_rmse(
            sim[:, 3],
            hw_theta_dot,
        ),
        "alpha_dot_rmse": calculate_rmse(
            sim[:, 4],
            hw_alpha_dot,
        ),
    }


def run_damping_sweep(hardware_rows):
    if DAMPING_SEARCH_JOINT == "alpha":
        candidates = ALPHA_DAMPING_VALUES
        score_name = "alpha_rmse"
    elif DAMPING_SEARCH_JOINT == "theta":
        candidates = THETA_DAMPING_VALUES
        score_name = "theta_rmse"
    else:
        raise ValueError(
            'DAMPING_SEARCH_JOINT must be "alpha" or "theta".'
        )

    print()
    print("====================================================")
    print("AUTOMATED DAMPING SWEEP")
    print("====================================================")
    print("Joint:", DAMPING_SEARCH_JOINT)
    print("Number of candidates:", len(candidates))

    sweep_rows = []

    best_value = None
    best_score = np.inf
    best_metrics = None

    for damping_value in candidates:
        if DAMPING_SEARCH_JOINT == "alpha":
            simulation_rows = run_mujoco_validation(
                hardware_rows,
                alpha_damping=float(damping_value),
                save_csv=False,
            )
        else:
            simulation_rows = run_mujoco_validation(
                hardware_rows,
                theta_damping=float(damping_value),
                save_csv=False,
            )

        metrics = calculate_rmse_metrics_only(
            hardware_rows,
            simulation_rows,
        )

        score = metrics[score_name]

        sweep_rows.append(
            [
                DAMPING_SEARCH_JOINT,
                float(damping_value),
                metrics["theta_rmse"],
                metrics["alpha_rmse"],
                metrics["theta_dot_rmse"],
                metrics["alpha_dot_rmse"],
                score,
            ]
        )

        print(
            f"damping={damping_value:.8g} | "
            f"theta={metrics['theta_rmse']:.6f} | "
            f"alpha={metrics['alpha_rmse']:.6f} | "
            f"theta_dot={metrics['theta_dot_rmse']:.6f} | "
            f"alpha_dot={metrics['alpha_dot_rmse']:.6f}"
        )

        if score < best_score:
            best_score = score
            best_value = float(damping_value)
            best_metrics = metrics

    with open(
        DAMPING_SWEEP_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "joint",
                "damping",
                "theta_rmse_rad",
                "alpha_rmse_rad",
                "theta_dot_rmse_rad_per_s",
                "alpha_dot_rmse_rad_per_s",
                "selection_score",
            ]
        )

        writer.writerows(sweep_rows)

    print()
    print("BEST DAMPING CANDIDATE")
    print(
        f"{DAMPING_SEARCH_JOINT} damping = "
        f"{best_value:.8g}"
    )
    print(
        f"Selection RMSE = {best_score:.6f}"
    )
    print("Saved:", DAMPING_SWEEP_CSV)

    # Run once more using the best candidate so simulation_data.csv
    # corresponds to the chosen damping value.
    if DAMPING_SEARCH_JOINT == "alpha":
        best_simulation_rows = run_mujoco_validation(
            hardware_rows,
            alpha_damping=best_value,
            save_csv=True,
        )
    else:
        best_simulation_rows = run_mujoco_validation(
            hardware_rows,
            theta_damping=best_value,
            save_csv=True,
        )

    return (
        best_value,
        best_metrics,
        best_simulation_rows,
    )


# ============================================================
# MAIN VALIDATION PIPELINE
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Check the simulation model before starting a physical experiment.
    mujoco.MjModel.from_xml_path(str(SCRIPT_DIR / "furuta.xml"))
    print()
    print("AUTOMATED FURUTA VALIDATION")
    print()

    # 1. Perform the physical experiment ONCE.
    hardware_rows = (
        collect_hardware_data()
    )

    # 2. Reuse that recorded trajectory while trying multiple
    #    MuJoCo damping candidates.
    (
        best_damping,
        best_metrics,
        simulation_rows,
    ) = run_damping_sweep(
        hardware_rows
    )

    # 3. Save the final aligned data and RMSE values using
    #    the best candidate found in the sweep.
    calculate_validation_rmse(
        hardware_rows,
        simulation_rows,
    )

    print()
    print(
        "Best identified damping:",
        best_damping,
    )

    print()
    print("Validation pipeline complete.")


if __name__ == "__main__":
    main()
