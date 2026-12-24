import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import serial


# ============================================================
# USER SETTINGS
# ============================================================

SERIAL_PORT = "COM4"
BAUD_RATE = 115200

# We will perform three separate physical validation trials.
NUM_TRIALS = 3

# Use the SAME alpha direction sign that you used in your
# successful alpha-damping experiment.
#
# If your calibrated alpha convention increases opposite to the
# raw AS5600 count direction, set -1.0.
ALPHA_DIRECTION = 1.0

SERIAL_TIMEOUT_SECONDS = 12.0
FILTER_CUTOFF_HZ = 15.0

# If True, do not run hardware again; evaluate already-saved
# hardware_coupled_trial1.csv, ... trial3.csv.
REUSE_HARDWARE_DATA = False


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

XML_PATH = (
    SCRIPT_DIR
    / "furuta_coupled_validation.xml"
)

RESULTS_DIR = (
    SCRIPT_DIR
    / "coupled_validation_results"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "coupled_validation_summary.csv"
)


# ============================================================
# HELPERS
# ============================================================

def wrap_to_pi(angle):
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )


def calculate_rmse(simulated, hardware):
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
                (simulated - hardware) ** 2
            )
        )
    )


def hardware_csv_path(trial):
    return (
        RESULTS_DIR
        / f"hardware_coupled_trial{trial}.csv"
    )


def simulation_csv_path(trial):
    return (
        RESULTS_DIR
        / f"simulation_coupled_trial{trial}.csv"
    )


def aligned_csv_path(trial):
    return (
        RESULTS_DIR
        / f"aligned_coupled_trial{trial}.csv"
    )


def plot_path(trial):
    return (
        RESULTS_DIR
        / f"coupled_trial{trial}_comparison.png"
    )


# ============================================================
# PREFLIGHT
# ============================================================

def preflight_check():
    print()
    print("=" * 64)
    print("FULL COUPLED VALIDATION PREFLIGHT")
    print("=" * 64)

    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"Missing XML:\n{XML_PATH}"
        )

    model = mujoco.MjModel.from_xml_path(
        str(XML_PATH)
    )

    required_names = [
        (
            mujoco.mjtObj.mjOBJ_JOINT,
            "theta",
        ),
        (
            mujoco.mjtObj.mjOBJ_JOINT,
            "alpha",
        ),
        (
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "arm_motor",
        ),
    ]

    for object_type, name in required_names:
        object_id = mujoco.mj_name2id(
            model,
            object_type,
            name,
        )

        if object_id < 0:
            raise RuntimeError(
                f'Missing MuJoCo object: "{name}"'
            )

    print(
        f"MuJoCo timestep = {model.opt.timestep:.6f} s"
    )

    print(
        "Identified parameters in this validation XML:"
    )
    print(
        "  b_alpha = 0.001543 N*m*s/rad"
    )
    print(
        "  b_theta = 0.318551 N*m*s/rad"
    )
    print(
        "  K_tau   = 0.185793 N*m per normalized input"
    )
    print()
    print(
        "IMPORTANT: this stage evaluates the FIXED identified model."
    )
    print(
        "It does not automatically retune parameters."
    )


# ============================================================
# HARDWARE ACQUISITION
# ============================================================

def collect_one_trial(trial):
    print()
    print("=" * 64)
    print(f"PHYSICAL COUPLED VALIDATION — TRIAL {trial}")
    print("=" * 64)
    print()
    print("Set the rig like this:")
    print("  Rotating arm : FREE")
    print("  Pendulum     : FREE")
    print("  Pendulum     : hanging DOWN and as still as possible")
    print("  Arm          : near theta = 0 deg")
    print("  24 V supply  : ON")
    print("  Arm path     : CLEAR")
    print()
    print(
        "The test will automatically apply +100 and -100 PWM pulses."
    )
    print(
        "The motor will shut off if |theta| reaches 30 deg."
    )
    print()

    input(
        f"Press ENTER when Trial {trial} is ready..."
    )

    rows = []

    with serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=0.25,
    ) as ser:

        # Arduino Nano normally resets when the serial port opens.
        time.sleep(2.0)
        ser.reset_input_buffer()

        ser.write(
            b"START_COUPLED\n"
        )
        ser.flush()

        deadline = (
            time.time()
            + SERIAL_TIMEOUT_SECONDS
        )

        began = False
        stop_reason = None

        while time.time() < deadline:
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

            print(line)

            if line == "BEGIN":
                began = True
                continue

            if not began:
                if line.startswith("ERROR,"):
                    raise RuntimeError(line)
                continue

            if line.startswith("timestamp_ms"):
                continue

            if line.startswith("STOP,"):
                stop_reason = line.split(",", 1)[1]
                break

            parts = line.split(",")

            if len(parts) != 6:
                continue

            try:
                values = [
                    float(value)
                    for value in parts
                ]
            except ValueError:
                continue

            rows.append(values)

    if not began:
        raise RuntimeError(
            "Arduino never sent BEGIN."
        )

    if len(rows) < 100:
        raise RuntimeError(
            "Too few samples were collected."
        )

    rows = np.asarray(
        rows,
        dtype=np.float64,
    )

    # ms -> s
    rows[:, 0] /= 1000.0

    # Start the saved timeline at 0.
    rows[:, 0] -= rows[0, 0]

    # Apply the calibrated alpha sign in Python.
    rows[:, 3] *= ALPHA_DIRECTION
    rows[:, 4] *= ALPHA_DIRECTION

    path = hardware_csv_path(trial)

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
                "theta_dot",
                "alpha_relative",
                "alpha_dot",
                "input",
            ]
        )
        writer.writerows(rows)

    print()
    print("Saved:", path)

    if stop_reason != "COMPLETE":
        raise RuntimeError(
            f"Trial {trial} stopped early: {stop_reason}"
        )

    return rows


def load_one_trial(trial):
    path = hardware_csv_path(trial)

    if not path.exists():
        raise FileNotFoundError(
            f"Missing saved hardware trial:\n{path}"
        )

    rows = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        dtype=np.float64,
    )

    if rows.ndim == 1:
        rows = rows.reshape(1, -1)

    if rows.shape[1] != 6:
        raise RuntimeError(
            f"{path.name} should have six columns."
        )

    print("Reusing:", path)
    return rows


# ============================================================
# MUJOCO
# ============================================================

def make_simulation_context():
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

    motor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "arm_motor",
    )

    return {
        "model": model,
        "data": data,
        "theta_qpos": model.jnt_qposadr[theta_joint_id],
        "theta_dof": model.jnt_dofadr[theta_joint_id],
        "alpha_qpos": model.jnt_qposadr[alpha_joint_id],
        "alpha_dof": model.jnt_dofadr[alpha_joint_id],
        "motor_id": motor_id,
    }


def simulate_trial(hardware_rows):
    context = make_simulation_context()

    model = context["model"]
    data = context["data"]

    theta_qpos = context["theta_qpos"]
    theta_dof = context["theta_dof"]
    alpha_qpos = context["alpha_qpos"]
    alpha_dof = context["alpha_dof"]
    motor_id = context["motor_id"]

    hw_time = hardware_rows[:, 0]
    hw_input = hardware_rows[:, 5]

    mujoco.mj_resetData(
        model,
        data,
    )

    # Match the physical starting condition.
    data.qpos[theta_qpos] = hardware_rows[0, 1]

    # MuJoCo raw alpha = 0 means the downward configuration.
    # Hardware alpha_relative is also zero at test start.
    data.qpos[alpha_qpos] = 0.0

    data.qvel[theta_dof] = hardware_rows[0, 2]
    data.qvel[alpha_dof] = hardware_rows[0, 4]

    mujoco.mj_forward(
        model,
        data,
    )

    previous_theta = data.qpos[theta_qpos]
    previous_alpha = data.qpos[alpha_qpos]

    theta_continuous = previous_theta
    alpha_continuous = previous_alpha

    previous_theta_continuous = theta_continuous
    previous_alpha_continuous = alpha_continuous

    theta_dot_filtered = 0.0
    alpha_dot_filtered = 0.0

    RC = (
        1.0
        / (
            2.0
            * np.pi
            * FILTER_CUTOFF_HZ
        )
    )

    simulation_rows = []

    for sample_index, target_time in enumerate(hw_time):
        while data.time + 1e-12 < target_time:
            input_index = (
                np.searchsorted(
                    hw_time,
                    data.time,
                    side="right",
                )
                - 1
            )

            input_index = int(
                np.clip(
                    input_index,
                    0,
                    len(hw_input) - 1,
                )
            )

            # ctrl is normalized [-1, +1].
            # XML gear converts it using identified K_tau.
            data.ctrl[motor_id] = hw_input[input_index]

            mujoco.mj_step(
                model,
                data,
            )

        theta_wrapped = wrap_to_pi(
            data.qpos[theta_qpos]
        )

        alpha_wrapped = wrap_to_pi(
            data.qpos[alpha_qpos]
        )

        if sample_index == 0:
            theta_continuous = theta_wrapped
            alpha_continuous = alpha_wrapped

            previous_theta = theta_wrapped
            previous_alpha = alpha_wrapped

            previous_theta_continuous = theta_continuous
            previous_alpha_continuous = alpha_continuous

            theta_dot_filtered = 0.0
            alpha_dot_filtered = 0.0
        else:
            theta_delta = wrap_to_pi(
                theta_wrapped - previous_theta
            )

            alpha_delta = wrap_to_pi(
                alpha_wrapped - previous_alpha
            )

            theta_continuous += theta_delta
            alpha_continuous += alpha_delta

            dt = (
                hw_time[sample_index]
                - hw_time[sample_index - 1]
            )

            if dt <= 0.0:
                dt = 0.01

            theta_dot_raw = (
                theta_continuous
                - previous_theta_continuous
            ) / dt

            alpha_dot_raw = (
                alpha_continuous
                - previous_alpha_continuous
            ) / dt

            filter_coefficient = (
                dt / (RC + dt)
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

            previous_theta = theta_wrapped
            previous_alpha = alpha_wrapped

            previous_theta_continuous = theta_continuous
            previous_alpha_continuous = alpha_continuous

        simulation_rows.append(
            [
                target_time,
                theta_continuous,
                theta_dot_filtered,
                alpha_continuous,
                alpha_dot_filtered,
                hw_input[sample_index],
            ]
        )

    return np.asarray(
        simulation_rows,
        dtype=np.float64,
    )


# ============================================================
# METRICS + OUTPUTS
# ============================================================

def compute_metrics(hardware_rows, simulation_rows):
    return {
        "theta_rmse": calculate_rmse(
            simulation_rows[:, 1],
            hardware_rows[:, 1],
        ),
        "theta_dot_rmse": calculate_rmse(
            simulation_rows[:, 2],
            hardware_rows[:, 2],
        ),
        "alpha_rmse": calculate_rmse(
            simulation_rows[:, 3],
            hardware_rows[:, 3],
        ),
        "alpha_dot_rmse": calculate_rmse(
            simulation_rows[:, 4],
            hardware_rows[:, 4],
        ),
    }


def save_trial_outputs(
    trial,
    hardware_rows,
    simulation_rows,
):
    sim_path = simulation_csv_path(trial)

    with open(
        sim_path,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time",
                "theta",
                "theta_dot",
                "alpha_relative",
                "alpha_dot",
                "input",
            ]
        )
        writer.writerows(simulation_rows)

    aligned_path = aligned_csv_path(trial)

    with open(
        aligned_path,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time",
                "theta_hw",
                "theta_sim",
                "theta_dot_hw",
                "theta_dot_sim",
                "alpha_hw",
                "alpha_sim",
                "alpha_dot_hw",
                "alpha_dot_sim",
                "input",
            ]
        )

        for i in range(len(hardware_rows)):
            writer.writerow(
                [
                    hardware_rows[i, 0],
                    hardware_rows[i, 1],
                    simulation_rows[i, 1],
                    hardware_rows[i, 2],
                    simulation_rows[i, 2],
                    hardware_rows[i, 3],
                    simulation_rows[i, 3],
                    hardware_rows[i, 4],
                    simulation_rows[i, 4],
                    hardware_rows[i, 5],
                ]
            )

    # Four separate plots, no subplots.
    plot_specs = [
        (
            "theta",
            hardware_rows[:, 1],
            simulation_rows[:, 1],
            "Theta (rad)",
            f"coupled_trial{trial}_theta.png",
        ),
        (
            "alpha",
            hardware_rows[:, 3],
            simulation_rows[:, 3],
            "Alpha relative to downward (rad)",
            f"coupled_trial{trial}_alpha.png",
        ),
        (
            "theta_dot",
            hardware_rows[:, 2],
            simulation_rows[:, 2],
            "Theta dot (rad/s)",
            f"coupled_trial{trial}_theta_dot.png",
        ),
        (
            "alpha_dot",
            hardware_rows[:, 4],
            simulation_rows[:, 4],
            "Alpha dot (rad/s)",
            f"coupled_trial{trial}_alpha_dot.png",
        ),
    ]

    for _, hw_y, sim_y, ylabel, filename in plot_specs:
        plt.figure(figsize=(8, 4.5))
        plt.plot(
            hardware_rows[:, 0],
            hw_y,
            label="Hardware",
        )
        plt.plot(
            simulation_rows[:, 0],
            sim_y,
            label="MuJoCo",
        )
        plt.xlabel("Time (s)")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            RESULTS_DIR / filename,
            dpi=160,
        )
        plt.close()


def print_trial_metrics(trial, metrics):
    print()
    print("-" * 64)
    print(f"TRIAL {trial} RMSE")
    print("-" * 64)

    print(
        f"Theta      : "
        f"{metrics['theta_rmse']:.6f} rad "
        f"({np.rad2deg(metrics['theta_rmse']):.3f} deg)"
    )

    print(
        f"Alpha      : "
        f"{metrics['alpha_rmse']:.6f} rad "
        f"({np.rad2deg(metrics['alpha_rmse']):.3f} deg)"
    )

    print(
        f"Theta dot  : "
        f"{metrics['theta_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(metrics['theta_dot_rmse']):.3f} deg/s)"
    )

    print(
        f"Alpha dot  : "
        f"{metrics['alpha_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(metrics['alpha_dot_rmse']):.3f} deg/s)"
    )


def save_summary(all_metrics):
    with open(
        SUMMARY_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "trial",
                "theta_rmse_rad",
                "alpha_rmse_rad",
                "theta_dot_rmse_rad_s",
                "alpha_dot_rmse_rad_s",
                "theta_rmse_deg",
                "alpha_rmse_deg",
                "theta_dot_rmse_deg_s",
                "alpha_dot_rmse_deg_s",
            ]
        )

        for trial, metrics in enumerate(
            all_metrics,
            start=1,
        ):
            writer.writerow(
                [
                    trial,
                    metrics["theta_rmse"],
                    metrics["alpha_rmse"],
                    metrics["theta_dot_rmse"],
                    metrics["alpha_dot_rmse"],
                    np.rad2deg(metrics["theta_rmse"]),
                    np.rad2deg(metrics["alpha_rmse"]),
                    np.rad2deg(metrics["theta_dot_rmse"]),
                    np.rad2deg(metrics["alpha_dot_rmse"]),
                ]
            )

        keys = [
            "theta_rmse",
            "alpha_rmse",
            "theta_dot_rmse",
            "alpha_dot_rmse",
        ]

        means = {
            key: float(
                np.mean(
                    [
                        metrics[key]
                        for metrics in all_metrics
                    ]
                )
            )
            for key in keys
        }

        medians = {
            key: float(
                np.median(
                    [
                        metrics[key]
                        for metrics in all_metrics
                    ]
                )
            )
            for key in keys
        }

        writer.writerow([])
        writer.writerow(
            [
                "aggregate",
                "theta_rmse_rad",
                "alpha_rmse_rad",
                "theta_dot_rmse_rad_s",
                "alpha_dot_rmse_rad_s",
                "theta_rmse_deg",
                "alpha_rmse_deg",
                "theta_dot_rmse_deg_s",
                "alpha_dot_rmse_deg_s",
            ]
        )

        writer.writerow(
            [
                "mean",
                means["theta_rmse"],
                means["alpha_rmse"],
                means["theta_dot_rmse"],
                means["alpha_dot_rmse"],
                np.rad2deg(means["theta_rmse"]),
                np.rad2deg(means["alpha_rmse"]),
                np.rad2deg(means["theta_dot_rmse"]),
                np.rad2deg(means["alpha_dot_rmse"]),
            ]
        )

        writer.writerow(
            [
                "median",
                medians["theta_rmse"],
                medians["alpha_rmse"],
                medians["theta_dot_rmse"],
                medians["alpha_dot_rmse"],
                np.rad2deg(medians["theta_rmse"]),
                np.rad2deg(medians["alpha_rmse"]),
                np.rad2deg(medians["theta_dot_rmse"]),
                np.rad2deg(medians["alpha_dot_rmse"]),
            ]
        )

    return means, medians


# ============================================================
# MAIN
# ============================================================

def main():
    preflight_check()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_metrics = []

    for trial in range(
        1,
        NUM_TRIALS + 1,
    ):
        if REUSE_HARDWARE_DATA:
            hardware_rows = load_one_trial(trial)
        else:
            hardware_rows = collect_one_trial(trial)

        simulation_rows = simulate_trial(
            hardware_rows
        )

        metrics = compute_metrics(
            hardware_rows,
            simulation_rows,
        )

        save_trial_outputs(
            trial,
            hardware_rows,
            simulation_rows,
        )

        print_trial_metrics(
            trial,
            metrics,
        )

        all_metrics.append(metrics)

        if (
            not REUSE_HARDWARE_DATA
            and trial < NUM_TRIALS
        ):
            print()
            print(
                "Trial complete. Return the arm to theta = 0 "
                "and let the pendulum settle downward before "
                "continuing."
            )

    means, medians = save_summary(
        all_metrics
    )

    print()
    print("=" * 64)
    print("THREE-TRIAL COUPLED VALIDATION SUMMARY")
    print("=" * 64)

    print()
    print("MEAN RMSE")
    print(
        f"  theta     = {np.rad2deg(means['theta_rmse']):.3f} deg"
    )
    print(
        f"  alpha     = {np.rad2deg(means['alpha_rmse']):.3f} deg"
    )
    print(
        f"  theta_dot = {np.rad2deg(means['theta_dot_rmse']):.3f} deg/s"
    )
    print(
        f"  alpha_dot = {np.rad2deg(means['alpha_dot_rmse']):.3f} deg/s"
    )

    print()
    print("MEDIAN RMSE")
    print(
        f"  theta     = {np.rad2deg(medians['theta_rmse']):.3f} deg"
    )
    print(
        f"  alpha     = {np.rad2deg(medians['alpha_rmse']):.3f} deg"
    )
    print(
        f"  theta_dot = {np.rad2deg(medians['theta_dot_rmse']):.3f} deg/s"
    )
    print(
        f"  alpha_dot = {np.rad2deg(medians['alpha_dot_rmse']):.3f} deg/s"
    )

    print()
    print("Saved summary:")
    print(SUMMARY_CSV)
    print()
    print(
        "Send me coupled_validation_summary.csv plus the four "
        "comparison plots from any trial that looks unusual."
    )


if __name__ == "__main__":
    main()
