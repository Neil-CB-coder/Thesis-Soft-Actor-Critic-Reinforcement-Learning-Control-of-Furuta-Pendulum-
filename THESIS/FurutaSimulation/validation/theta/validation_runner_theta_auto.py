import csv
import os
import re
import time
from pathlib import Path

import mujoco
import numpy as np
import serial


# ============================================================
# USER SETTINGS
# ============================================================

# Change this to your Arduino Nano port.
SERIAL_PORT = "COM4"

BAUD_RATE = 115200

# False = collect a new physical theta test.
# True  = reuse theta_validation_results/hardware_theta.csv.
REUSE_HARDWARE_DATA = False

SERIAL_TIMEOUT_SECONDS = 12.0

FILTER_CUTOFF_HZ = 15.0

# Reject a trial if the pendulum moved too much while "secured".
MAX_ALPHA_RELATIVE_MOTION_RAD = np.deg2rad(5.0)

# Require enough theta motion to identify parameters.
MIN_THETA_MOTION_RAD = np.deg2rad(2.0)


# ============================================================
# FILE PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

THETA_XML_PATH = (
    SCRIPT_DIR
    / "furuta_theta_identification.xml"
)

BASE_XML_PATH = (
    SCRIPT_DIR
    / "furuta_validation_measured.xml"
)

RESULTS_DIR = (
    SCRIPT_DIR
    / "theta_validation_results"
)

HARDWARE_CSV = (
    RESULTS_DIR
    / "hardware_theta.csv"
)

SWEEP_CSV = (
    RESULTS_DIR
    / "theta_parameter_sweep.csv"
)

SIMULATION_CSV = (
    RESULTS_DIR
    / "simulation_best.csv"
)

ALIGNED_CSV = (
    RESULTS_DIR
    / "aligned_best.csv"
)

SUMMARY_CSV = (
    RESULTS_DIR
    / "theta_identification_results.csv"
)

CANDIDATE_XML = (
    RESULTS_DIR
    / "furuta_validation_candidate.xml"
)


# ============================================================
# SEARCH RANGES
# ============================================================

# Effective joint torque per unit normalized PWM command.
#
# Example:
# normalized PWM = 100 / 255 = 0.392
# torque = torque_gain * 0.392
#
# This is an EFFECTIVE mapping for the current motor + driver +
# gearbox + supply setup, not a direct motor datasheet constant.
TORQUE_GAIN_VALUES = np.geomspace(
    0.002,
    1.0,
    13,
)

# Effective viscous damping at theta.
THETA_DAMPING_VALUES = np.geomspace(
    1e-5,
    0.5,
    13,
)


# ============================================================
# BASIC HELPERS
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
    return wrap_to_pi(
        current_wrapped
        - previous_wrapped
    )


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


# ============================================================
# PREFLIGHT
# ============================================================

def preflight_check():
    print()
    print(
        "===================================================="
    )
    print(
        "THETA IDENTIFICATION PREFLIGHT"
    )
    print(
        "===================================================="
    )

    if not THETA_XML_PATH.exists():
        raise FileNotFoundError(
            f"Missing theta XML:\n{THETA_XML_PATH}"
        )

    if not BASE_XML_PATH.exists():
        raise FileNotFoundError(
            f"Missing base XML:\n{BASE_XML_PATH}"
        )

    mesh_dir = (
        SCRIPT_DIR
        / "meshes"
    )

    required_meshes = [
        "Furuta_Base.stl",
        "Furuta_RotArm.stl",
        "Furuta_Pendulum.stl",
    ]

    for mesh_name in required_meshes:
        mesh_path = (
            mesh_dir
            / mesh_name
        )

        if not mesh_path.exists():
            raise FileNotFoundError(
                f"Missing mesh:\n{mesh_path}"
            )

    # Compile the MuJoCo model before touching hardware.
    model = mujoco.MjModel.from_xml_path(
        str(THETA_XML_PATH)
    )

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

    if theta_joint_id < 0:
        raise RuntimeError(
            'Joint "theta" was not found.'
        )

    if alpha_joint_id < 0:
        raise RuntimeError(
            'Joint "alpha" was not found.'
        )

    if motor_id < 0:
        raise RuntimeError(
            'Actuator "arm_motor" was not found.'
        )

    print(
        f"MuJoCo timestep: "
        f"{model.opt.timestep:.6f} s"
    )

    print(
        "XML / mesh / joint preflight passed."
    )


# ============================================================
# HARDWARE COLLECTION
# ============================================================

def collect_hardware_data():
    print()
    print(
        "===================================================="
    )
    print(
        "PHYSICAL THETA TEST"
    )
    print(
        "===================================================="
    )

    print()
    print(
        "Before continuing:"
    )
    print(
        "  1. Pendulum is SECURED in the DOWNWARD position."
    )
    print(
        "  2. Rotating arm is near theta = 0 deg."
    )
    print(
        "  3. 24 V motor supply is ON."
    )
    print(
        "  4. Nothing is in the rotating arm's path."
    )
    print()
    print(
        "The Arduino will automatically run:"
    )
    print(
        "  +100 PWM for 0.20 s, then later -100 PWM for 0.20 s."
    )
    print()
    input(
        "Press ENTER when the hardware is ready..."
    )

    rows = []

    with serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=0.25,
    ) as ser:

        # Nano often resets when the serial connection opens.
        time.sleep(2.0)

        ser.reset_input_buffer()

        ser.write(
            b"START_THETA\n"
        )

        ser.flush()

        deadline = (
            time.time()
            + SERIAL_TIMEOUT_SECONDS
        )

        began = False
        stop_reason = None

        while (
            time.time()
            < deadline
        ):
            raw_line = (
                ser.readline()
                .decode(
                    "utf-8",
                    errors="ignore",
                )
                .strip()
            )

            if not raw_line:
                continue

            print(raw_line)

            if raw_line == "BEGIN":
                began = True
                continue

            if not began:
                if raw_line.startswith(
                    "ERROR,"
                ):
                    raise RuntimeError(
                        raw_line
                    )
                continue

            if raw_line.startswith(
                "timestamp_ms"
            ):
                continue

            if raw_line.startswith(
                "STOP,"
            ):
                stop_reason = (
                    raw_line.split(
                        ",",
                        1,
                    )[1]
                )
                break

            parts = (
                raw_line.split(",")
            )

            if len(parts) != 5:
                continue

            try:
                values = [
                    float(value)
                    for value in parts
                ]
            except ValueError:
                continue

            rows.append(
                values
            )

    if not began:
        raise RuntimeError(
            "Arduino never sent BEGIN."
        )

    if len(rows) < 20:
        raise RuntimeError(
            "Too few hardware samples were collected."
        )

    rows = np.asarray(
        rows,
        dtype=np.float64,
    )

    # timestamp ms -> seconds
    rows[:, 0] /= 1000.0

    # Make first captured measurement t = 0.
    rows[:, 0] -= rows[0, 0]

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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
                "theta_dot",
                "alpha_relative",
                "input",
            ]
        )

        writer.writerows(rows)

    print()
    print(
        "Saved hardware data:",
        HARDWARE_CSV,
    )

    if stop_reason != "COMPLETE":
        raise RuntimeError(
            "Hardware test stopped early: "
            f"{stop_reason}"
        )

    return rows


# ============================================================
# LOAD / VALIDATE HARDWARE
# ============================================================

def load_hardware_data():
    if not HARDWARE_CSV.exists():
        raise FileNotFoundError(
            "No saved theta hardware test exists:\n"
            f"{HARDWARE_CSV}"
        )

    rows = np.loadtxt(
        HARDWARE_CSV,
        delimiter=",",
        skiprows=1,
        dtype=np.float64,
    )

    if rows.ndim == 1:
        rows = rows.reshape(
            1,
            -1,
        )

    if rows.shape[1] != 5:
        raise RuntimeError(
            "hardware_theta.csv should have five columns."
        )

    print()
    print(
        "Reusing:",
        HARDWARE_CSV,
    )

    return rows


def validate_hardware_data(
    hardware_rows,
):
    time_values = (
        hardware_rows[:, 0]
    )

    theta = (
        hardware_rows[:, 1]
    )

    alpha_relative = (
        hardware_rows[:, 3]
    )

    input_command = (
        hardware_rows[:, 4]
    )

    if len(time_values) < 20:
        raise RuntimeError(
            "Hardware dataset is too short."
        )

    theta_motion = (
        np.max(theta)
        - np.min(theta)
    )

    alpha_motion = (
        np.max(alpha_relative)
        - np.min(alpha_relative)
    )

    print()
    print(
        "Hardware theta peak-to-peak:",
        f"{np.rad2deg(theta_motion):.3f} deg",
    )

    print(
        "Pendulum relative peak-to-peak:",
        f"{np.rad2deg(alpha_motion):.3f} deg",
    )

    if (
        theta_motion
        < MIN_THETA_MOTION_RAD
    ):
        raise RuntimeError(
            "Theta did not move enough for identification."
        )

    if (
        alpha_motion
        > MAX_ALPHA_RELATIVE_MOTION_RAD
    ):
        raise RuntimeError(
            "Pendulum moved too much. "
            "Secure it more firmly and repeat the test."
        )

    if (
        np.max(input_command)
        <= 0.0
        or np.min(input_command)
        >= 0.0
    ):
        raise RuntimeError(
            "Both positive and negative input pulses "
            "were not found in the data."
        )

    return {
        "theta_motion": theta_motion,
        "alpha_motion": alpha_motion,
    }


# ============================================================
# MUJOCO SETUP
# ============================================================

def make_simulation_context():
    model = mujoco.MjModel.from_xml_path(
        str(THETA_XML_PATH)
    )

    data = mujoco.MjData(
        model
    )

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

    theta_qpos_id = (
        model.jnt_qposadr[
            theta_joint_id
        ]
    )

    theta_dof_id = (
        model.jnt_dofadr[
            theta_joint_id
        ]
    )

    alpha_qpos_id = (
        model.jnt_qposadr[
            alpha_joint_id
        ]
    )

    alpha_dof_id = (
        model.jnt_dofadr[
            alpha_joint_id
        ]
    )

    return {
        "model": model,
        "data": data,
        "theta_qpos_id": theta_qpos_id,
        "theta_dof_id": theta_dof_id,
        "alpha_qpos_id": alpha_qpos_id,
        "alpha_dof_id": alpha_dof_id,
        "motor_id": motor_id,
    }


# ============================================================
# SIMULATE ONE CANDIDATE
# ============================================================

def run_simulation(
    context,
    hardware_rows,
    torque_gain,
    theta_damping,
):
    model = context["model"]
    data = context["data"]

    theta_qpos_id = (
        context["theta_qpos_id"]
    )

    theta_dof_id = (
        context["theta_dof_id"]
    )

    alpha_qpos_id = (
        context["alpha_qpos_id"]
    )

    alpha_dof_id = (
        context["alpha_dof_id"]
    )

    motor_id = (
        context["motor_id"]
    )

    hardware_time = (
        hardware_rows[:, 0]
    )

    hardware_input = (
        hardware_rows[:, 4]
    )

    theta_initial = (
        hardware_rows[0, 1]
    )

    theta_dot_initial = (
        hardware_rows[0, 2]
    )

    # Change only theta damping for this candidate.
    model.dof_damping[
        theta_dof_id
    ] = float(
        theta_damping
    )

    mujoco.mj_resetData(
        model,
        data,
    )

    data.qpos[
        theta_qpos_id
    ] = theta_initial

    data.qvel[
        theta_dof_id
    ] = theta_dot_initial

    # Pendulum is physically secured downward.
    # Raw MuJoCo alpha = 0 is the downward configuration.
    data.qpos[
        alpha_qpos_id
    ] = 0.0

    data.qvel[
        alpha_dof_id
    ] = 0.0

    mujoco.mj_forward(
        model,
        data,
    )

    simulation_rows = []

    previous_theta_wrapped = (
        wrap_to_pi(
            theta_initial
        )
    )

    theta_continuous = (
        previous_theta_wrapped
    )

    previous_theta_continuous = (
        theta_continuous
    )

    theta_dot_filtered = 0.0

    first_sample = True

    RC = (
        1.0
        / (
            2.0
            * np.pi
            * FILTER_CUTOFF_HZ
        )
    )

    for sample_index, target_time in enumerate(
        hardware_time
    ):
        # Integrate until the simulation reaches this hardware timestamp.
        while (
            data.time
            + 1e-12
            < target_time
        ):
            input_index = (
                np.searchsorted(
                    hardware_time,
                    data.time,
                    side="right",
                )
                - 1
            )

            input_index = int(
                np.clip(
                    input_index,
                    0,
                    len(hardware_input) - 1,
                )
            )

            normalized_input = float(
                hardware_input[
                    input_index
                ]
            )

            torque_command = (
                float(torque_gain)
                * normalized_input
            )

            data.ctrl[
                motor_id
            ] = torque_command

            mujoco.mj_step(
                model,
                data,
            )

        theta_wrapped = (
            wrap_to_pi(
                data.qpos[
                    theta_qpos_id
                ]
            )
        )

        if first_sample:
            theta_continuous = (
                theta_wrapped
            )

            previous_theta_wrapped = (
                theta_wrapped
            )

            previous_theta_continuous = (
                theta_continuous
            )

            theta_dot_filtered = 0.0

            first_sample = False
        else:
            theta_delta = (
                unwrap_delta(
                    theta_wrapped,
                    previous_theta_wrapped,
                )
            )

            theta_continuous += (
                theta_delta
            )

            dt = (
                hardware_time[
                    sample_index
                ]
                - hardware_time[
                    sample_index - 1
                ]
            )

            if dt <= 0.0:
                dt = 0.01

            theta_dot_raw = (
                theta_continuous
                - previous_theta_continuous
            ) / dt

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

            previous_theta_wrapped = (
                theta_wrapped
            )

            previous_theta_continuous = (
                theta_continuous
            )

        simulation_rows.append(
            [
                target_time,
                theta_continuous,
                theta_dot_filtered,
                hardware_input[
                    sample_index
                ],
            ]
        )

    return np.asarray(
        simulation_rows,
        dtype=np.float64,
    )


# ============================================================
# SCORE
# ============================================================

def score_candidate(
    hardware_rows,
    simulation_rows,
):
    hw_theta = (
        hardware_rows[:, 1]
    )

    hw_theta_dot = (
        hardware_rows[:, 2]
    )

    sim_theta = (
        simulation_rows[:, 1]
    )

    sim_theta_dot = (
        simulation_rows[:, 2]
    )

    theta_rmse = (
        calculate_rmse(
            sim_theta,
            hw_theta,
        )
    )

    theta_dot_rmse = (
        calculate_rmse(
            sim_theta_dot,
            hw_theta_dot,
        )
    )

    # Dimensionless normalization prevents mixing rad and rad/s directly.
    theta_scale = max(
        float(
            np.ptp(
                hw_theta
            )
        ),
        np.deg2rad(5.0),
    )

    theta_dot_scale = max(
        float(
            np.max(
                np.abs(
                    hw_theta_dot
                )
            )
        ),
        np.deg2rad(20.0),
    )

    normalized_score = (
        theta_rmse
        / theta_scale
        + theta_dot_rmse
        / theta_dot_scale
    )

    return {
        "score": float(
            normalized_score
        ),
        "theta_rmse": float(
            theta_rmse
        ),
        "theta_dot_rmse": float(
            theta_dot_rmse
        ),
    }


# ============================================================
# GRID SEARCH
# ============================================================

def evaluate_grid(
    context,
    hardware_rows,
    torque_values,
    damping_values,
    stage,
):
    records = []

    best = None

    total = (
        len(torque_values)
        * len(damping_values)
    )

    counter = 0

    print()
    print(
        "===================================================="
    )
    print(
        f"{stage.upper()} SEARCH"
    )
    print(
        "===================================================="
    )

    for torque_gain in torque_values:
        for theta_damping in damping_values:
            counter += 1

            simulation_rows = (
                run_simulation(
                    context,
                    hardware_rows,
                    torque_gain,
                    theta_damping,
                )
            )

            metrics = (
                score_candidate(
                    hardware_rows,
                    simulation_rows,
                )
            )

            record = {
                "stage": stage,
                "torque_gain": float(
                    torque_gain
                ),
                "theta_damping": float(
                    theta_damping
                ),
                "score": metrics[
                    "score"
                ],
                "theta_rmse": metrics[
                    "theta_rmse"
                ],
                "theta_dot_rmse": metrics[
                    "theta_dot_rmse"
                ],
            }

            records.append(
                record
            )

            if (
                best is None
                or record["score"]
                < best["score"]
            ):
                best = record.copy()

            if (
                counter == 1
                or counter % 20 == 0
                or counter == total
            ):
                print(
                    f"{counter:4d}/{total} | "
                    f"best gain={best['torque_gain']:.6g} | "
                    f"best b_theta={best['theta_damping']:.6g} | "
                    f"score={best['score']:.6f}"
                )

    print()
    print(
        f"{stage} best effective torque gain = "
        f"{best['torque_gain']:.9g} N*m per normalized input"
    )

    print(
        f"{stage} best theta damping = "
        f"{best['theta_damping']:.9g} N*m*s/rad"
    )

    print(
        f"{stage} theta RMSE = "
        f"{np.rad2deg(best['theta_rmse']):.4f} deg"
    )

    print(
        f"{stage} theta-dot RMSE = "
        f"{np.rad2deg(best['theta_dot_rmse']):.4f} deg/s"
    )

    return (
        records,
        best,
    )


def build_fine_values(
    coarse_values,
    best_value,
    count=9,
):
    coarse_values = np.asarray(
        coarse_values,
        dtype=np.float64,
    )

    index = int(
        np.argmin(
            np.abs(
                coarse_values
                - best_value
            )
        )
    )

    if index == 0:
        low = (
            coarse_values[0]
            / 3.0
        )

        high = (
            coarse_values[1]
        )

        print(
            "WARNING: coarse best was at lower search edge; "
            "fine search extends downward."
        )

    elif (
        index
        == len(coarse_values) - 1
    ):
        low = (
            coarse_values[-2]
        )

        high = (
            coarse_values[-1]
            * 3.0
        )

        print(
            "WARNING: coarse best was at upper search edge; "
            "fine search extends upward."
        )

    else:
        low = (
            coarse_values[
                index - 1
            ]
        )

        high = (
            coarse_values[
                index + 1
            ]
        )

    return np.geomspace(
        low,
        high,
        count,
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_sweep_records(
    records,
):
    with open(
        SWEEP_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "stage",
                "torque_gain",
                "theta_damping",
                "score",
                "theta_rmse_rad",
                "theta_dot_rmse_rad_s",
                "theta_rmse_deg",
                "theta_dot_rmse_deg_s",
            ]
        )

        for record in records:
            writer.writerow(
                [
                    record["stage"],
                    record["torque_gain"],
                    record["theta_damping"],
                    record["score"],
                    record["theta_rmse"],
                    record["theta_dot_rmse"],
                    np.rad2deg(
                        record[
                            "theta_rmse"
                        ]
                    ),
                    np.rad2deg(
                        record[
                            "theta_dot_rmse"
                        ]
                    ),
                ]
            )


def save_best_outputs(
    hardware_rows,
    simulation_rows,
    best,
):
    with open(
        SIMULATION_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "time",
                "theta",
                "theta_dot",
                "input",
            ]
        )

        writer.writerows(
            simulation_rows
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
                "theta_hw",
                "theta_sim",
                "theta_dot_hw",
                "theta_dot_sim",
                "input",
            ]
        )

        for i in range(
            len(hardware_rows)
        ):
            writer.writerow(
                [
                    hardware_rows[i, 0],
                    hardware_rows[i, 1],
                    simulation_rows[i, 1],
                    hardware_rows[i, 2],
                    simulation_rows[i, 2],
                    hardware_rows[i, 4],
                ]
            )

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
    ) as file:
        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "parameter",
                "value",
                "unit",
            ]
        )

        writer.writerow(
            [
                "effective_torque_gain",
                best["torque_gain"],
                "N*m per normalized input",
            ]
        )

        writer.writerow(
            [
                "theta_damping",
                best["theta_damping"],
                "N*m*s/rad",
            ]
        )

        writer.writerow(
            [
                "theta_rmse",
                best["theta_rmse"],
                "rad",
            ]
        )

        writer.writerow(
            [
                "theta_rmse",
                np.rad2deg(
                    best["theta_rmse"]
                ),
                "deg",
            ]
        )

        writer.writerow(
            [
                "theta_dot_rmse",
                best["theta_dot_rmse"],
                "rad/s",
            ]
        )

        writer.writerow(
            [
                "theta_dot_rmse",
                np.rad2deg(
                    best["theta_dot_rmse"]
                ),
                "deg/s",
            ]
        )


# ============================================================
# WRITE CANDIDATE FULL MODEL
# ============================================================

def write_candidate_xml(
    best,
):
    text = BASE_XML_PATH.read_text(
        encoding="utf-8"
    )

    # Replace theta damping only.
    theta_pattern = (
        r'(<joint\s+name="theta"[\s\S]*?'
        r'damping=")[^"]+(")'
    )

    text, theta_count = re.subn(
        theta_pattern,
        rf'\g<1>{best["theta_damping"]:.12g}\2',
        text,
        count=1,
    )

    # Replace motor gear so normalized input directly maps to identified torque.
    motor_pattern = (
        r'(<motor\s+name="arm_motor"[\s\S]*?'
        r'gear=")[^"]+(")'
    )

    text, motor_count = re.subn(
        motor_pattern,
        rf'\g<1>{best["torque_gain"]:.12g}\2',
        text,
        count=1,
    )

    # Allow normalized control in [-1, +1].
    ctrl_pattern = (
        r'(<motor\s+name="arm_motor"[\s\S]*?'
        r'ctrlrange=")[^"]+(")'
    )

    text, ctrl_count = re.subn(
        ctrl_pattern,
        r'\g<1>-1 1\2',
        text,
        count=1,
    )

    if (
        theta_count != 1
        or motor_count != 1
        or ctrl_count != 1
    ):
        raise RuntimeError(
            "Could not safely create candidate XML."
        )

    # Preserve the model parameters while making assets resolvable from
    # the exported XML location, not only from the source model directory.
    mesh_dir = os.path.relpath(BASE_XML_PATH.parent / "meshes",
                               CANDIDATE_XML.parent).replace(os.sep, "/")
    text, mesh_count = re.subn(
        r'meshdir="[^"]*"', lambda match: f'meshdir="{mesh_dir}"', text, count=1
    )
    if mesh_count != 1:
        raise RuntimeError("Could not resolve candidate XML mesh directory.")

    CANDIDATE_XML.write_text(
        text,
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main():
    preflight_check()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if REUSE_HARDWARE_DATA:
        hardware_rows = (
            load_hardware_data()
        )
    else:
        hardware_rows = (
            collect_hardware_data()
        )

    validate_hardware_data(
        hardware_rows
    )

    context = (
        make_simulation_context()
    )

    coarse_records, coarse_best = (
        evaluate_grid(
            context,
            hardware_rows,
            TORQUE_GAIN_VALUES,
            THETA_DAMPING_VALUES,
            "coarse",
        )
    )

    fine_torque_values = (
        build_fine_values(
            TORQUE_GAIN_VALUES,
            coarse_best[
                "torque_gain"
            ],
        )
    )

    fine_damping_values = (
        build_fine_values(
            THETA_DAMPING_VALUES,
            coarse_best[
                "theta_damping"
            ],
        )
    )

    fine_records, fine_best = (
        evaluate_grid(
            context,
            hardware_rows,
            fine_torque_values,
            fine_damping_values,
            "fine",
        )
    )

    all_records = (
        coarse_records
        + fine_records
    )

    save_sweep_records(
        all_records
    )

    best_simulation = (
        run_simulation(
            context,
            hardware_rows,
            fine_best[
                "torque_gain"
            ],
            fine_best[
                "theta_damping"
            ],
        )
    )

    final_metrics = (
        score_candidate(
            hardware_rows,
            best_simulation,
        )
    )

    fine_best[
        "score"
    ] = final_metrics[
        "score"
    ]

    fine_best[
        "theta_rmse"
    ] = final_metrics[
        "theta_rmse"
    ]

    fine_best[
        "theta_dot_rmse"
    ] = final_metrics[
        "theta_dot_rmse"
    ]

    save_best_outputs(
        hardware_rows,
        best_simulation,
        fine_best,
    )

    write_candidate_xml(
        fine_best
    )

    print()
    print(
        "===================================================="
    )
    print(
        "FINAL THETA IDENTIFICATION RESULT"
    )
    print(
        "===================================================="
    )

    print(
        "Effective torque gain = "
        f"{fine_best['torque_gain']:.9g} "
        "N*m per normalized PWM"
    )

    print(
        "Theta damping = "
        f"{fine_best['theta_damping']:.9g} "
        "N*m*s/rad"
    )

    print(
        "Theta RMSE = "
        f"{fine_best['theta_rmse']:.6f} rad "
        f"({np.rad2deg(fine_best['theta_rmse']):.3f} deg)"
    )

    print(
        "Theta-dot RMSE = "
        f"{fine_best['theta_dot_rmse']:.6f} rad/s "
        f"({np.rad2deg(fine_best['theta_dot_rmse']):.3f} deg/s)"
    )

    print()
    print(
        "Saved:"
    )
    print(
        HARDWARE_CSV
    )
    print(
        SWEEP_CSV
    )
    print(
        SIMULATION_CSV
    )
    print(
        ALIGNED_CSV
    )
    print(
        SUMMARY_CSV
    )
    print(
        CANDIDATE_XML
    )

    print()
    print(
        "IMPORTANT: furuta_validation_candidate.xml is a "
        "candidate identified model. Review repeatability before "
        "treating it as final."
    )


if __name__ == "__main__":
    main()
