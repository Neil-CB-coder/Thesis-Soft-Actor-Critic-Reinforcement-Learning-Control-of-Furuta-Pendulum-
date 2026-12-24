import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


# ============================================================
# FILE SETTINGS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
XML_PATH = SCRIPT_DIR / "furuta_validation_measured.xml"


# ============================================================
# MOTION SETTINGS
# ============================================================

TARGET_ANGLE_DEG = 30.0
SWITCH_TIME = 3.0          # seconds before switching +30 <-> -30

# PD controller gains.
# The actuator output is still limited by the XML ctrlrange.
KP = 0.8
KD = 0.08


def wrap_to_pi(angle):
    """Wrap an angle to [-pi, pi]."""
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )


def main():
    # --------------------------------------------------------
    # LOAD MUJOCO MODEL
    # --------------------------------------------------------

    if not XML_PATH.exists():
        raise FileNotFoundError(
            f"Could not find XML file:\n{XML_PATH}"
        )

    model = mujoco.MjModel.from_xml_path(
        str(XML_PATH)
    )

    data = mujoco.MjData(model)

    # --------------------------------------------------------
    # FIND THETA JOINT
    # --------------------------------------------------------

    theta_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "theta",
    )

    if theta_joint_id < 0:
        raise RuntimeError(
            'Joint "theta" was not found in the XML.'
        )

    theta_qpos_id = model.jnt_qposadr[
        theta_joint_id
    ]

    theta_dof_id = model.jnt_dofadr[
        theta_joint_id
    ]

    # --------------------------------------------------------
    # FIND MOTOR
    # --------------------------------------------------------

    motor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "arm_motor",
    )

    if motor_id < 0:
        raise RuntimeError(
            'Actuator "arm_motor" was not found in the XML.'
        )

    ctrl_min = float(
        model.actuator_ctrlrange[motor_id, 0]
    )

    ctrl_max = float(
        model.actuator_ctrlrange[motor_id, 1]
    )

    # --------------------------------------------------------
    # INITIAL STATE
    # --------------------------------------------------------

    mujoco.mj_resetData(
        model,
        data,
    )

    # theta = 0 deg
    data.qpos[theta_qpos_id] = 0.0

    mujoco.mj_forward(
        model,
        data,
    )

    target_positive = np.deg2rad(
        TARGET_ANGLE_DEG
    )

    target_negative = np.deg2rad(
        -TARGET_ANGLE_DEG
    )

    print()
    print("==============================================")
    print("FURUTA THETA DIRECTION VISUALIZATION")
    print("==============================================")
    print("+30 deg = positive theta")
    print("-30 deg = negative theta")
    print()
    print("Look at the arm FROM ABOVE.")
    print("+theta should appear COUNTERCLOCKWISE.")
    print("-theta should appear CLOCKWISE.")
    print()
    print(
        f"Motor control limits: "
        f"{ctrl_min:.3f} to {ctrl_max:.3f}"
    )
    print("Close the MuJoCo viewer to stop.")
    print()

    # --------------------------------------------------------
    # VIEWER
    # --------------------------------------------------------

    with mujoco.viewer.launch_passive(
        model,
        data,
    ) as viewer:

        # Helpful top-down camera for theta direction.
        viewer.cam.lookat[:] = [
            0.10,
            0.00,
            0.40,
        ]

        viewer.cam.distance = 0.75
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -90

        last_print_time = -1.0

        while viewer.is_running():

            step_start = time.time()

            # ------------------------------------------------
            # ALTERNATE TARGET:
            # 0-3 s    -> +30 deg
            # 3-6 s    -> -30 deg
            # 6-9 s    -> +30 deg
            # etc.
            # ------------------------------------------------

            phase = int(
                data.time // SWITCH_TIME
            )

            if phase % 2 == 0:
                theta_target = target_positive
            else:
                theta_target = target_negative

            # ------------------------------------------------
            # CURRENT THETA STATE
            # ------------------------------------------------

            theta = data.qpos[
                theta_qpos_id
            ]

            theta_dot = data.qvel[
                theta_dof_id
            ]

            # Shortest angular error.
            theta_error = wrap_to_pi(
                theta_target - theta
            )

            # ------------------------------------------------
            # MOTOR INPUT
            #
            # MuJoCo motor actuator is torque-style here.
            # PD controller converts angle error to motor input.
            # ------------------------------------------------

            motor_input = (
                KP * theta_error
                - KD * theta_dot
            )

            motor_input = float(
                np.clip(
                    motor_input,
                    ctrl_min,
                    ctrl_max,
                )
            )

            data.ctrl[
                motor_id
            ] = motor_input

            # ------------------------------------------------
            # STEP MUJOCO
            # ------------------------------------------------

            mujoco.mj_step(
                model,
                data,
            )

            viewer.sync()

            # ------------------------------------------------
            # PRINT STATUS ABOUT 5 TIMES/SECOND
            # ------------------------------------------------

            if (
                data.time - last_print_time
                >= 0.20
            ):
                print(
                    f"t={data.time:6.2f} s | "
                    f"target={np.rad2deg(theta_target):+6.1f} deg | "
                    f"theta={np.rad2deg(theta):+7.2f} deg | "
                    f"motor={motor_input:+.4f}"
                )

                last_print_time = data.time

            # ------------------------------------------------
            # REAL-TIME PACING
            # ------------------------------------------------

            elapsed = (
                time.time() - step_start
            )

            remaining = (
                model.opt.timestep
                - elapsed
            )

            if remaining > 0:
                time.sleep(
                    remaining
                )


if __name__ == "__main__":
    main()
