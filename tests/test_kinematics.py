import math

import numpy as np
import pytest

from rua_skydive.backends.hebbian_rua import _quaternion, mujoco_overview
from rua_skydive.kinematics import (
    DEFAULT_WORKSPACE,
    DT,
    HOME,
    HZ,
    LOWER,
    MAX_SPEED,
    UPPER,
    Z_FLOOR,
    Camera,
    SafetyError,
    Workspace,
    forward_kinematics,
    forward_pose,
    inverse_kinematics,
    minimum_jerk,
    verify_trajectory,
)


def test_fk_matches_independent_hebbian_mujoco_feedback():
    # One actual RUA /state sample, including the soft gripper TCP.
    joints = [1.847604e-7, -0.54396701237, 0.6585065889, 0.75319351537, 0.00082322297, 1.5]
    pose = forward_pose(joints)
    np.testing.assert_allclose(pose.position, [277.465075, 0.708205, 88.690126], atol=0.001)
    np.testing.assert_allclose(pose.rotation.T @ pose.rotation, np.eye(3), atol=1e-10)
    assert np.linalg.det(pose.rotation) == pytest.approx(1.0)
    closed = forward_pose([*joints[:5], 0.0])
    assert closed.jaw_rad == 0 and pose.jaw_rad == 1.5
    np.testing.assert_array_equal(closed.position, pose.position)
    rolled = forward_pose([*joints[:4], 1, 0])
    assert np.linalg.norm(rolled.rotation - closed.rotation) > 1


@pytest.mark.parametrize("uv", [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.99), (0.68, 0.33)])
def test_ik_converges_across_table_and_preserves_wrist_and_jaw(uv):
    q = HOME.copy()
    q[4:] = 0.3, 0.7
    for z in [90, 17, 90]:
        goal = Camera().unproject(uv, z)
        q = inverse_kinematics(goal, q)
        assert np.linalg.norm(forward_kinematics(q) - goal) <= 0.08
        np.testing.assert_array_equal(q[4:], [0.3, 0.7])
        assert np.all(q >= LOWER) and np.all(q <= UPPER)


def test_ik_recovers_folded_branch():
    reach = forward_kinematics([0.13, 1.66, 0.64, 1.62, -0.53, 1.17])
    assert reach[0] < 0
    q = inverse_kinematics(reach)
    np.testing.assert_allclose(forward_kinematics(q), reach, atol=0.08)


def test_ik_clamps_requested_height_but_never_accepts_a_penetrating_path():
    q = inverse_kinematics([220, 5, -35])
    assert Z_FLOOR <= forward_kinematics(q)[2] <= Z_FLOOR + 0.16
    a = [-1.8224, 0.8106, 1.302, 1.5482, 2.5088, 1.2177]
    b = [-1.8229, 0.7744, -0.3798, -1.5988, 0.033, 1.0525]
    DEFAULT_WORKSPACE.check_positions([forward_kinematics(a), forward_kinematics(b)])
    with pytest.raises(SafetyError, match="table clearance"):
        minimum_jerk(a, b)


@pytest.mark.parametrize(
    "point", [[426, 0, 8], [math.nan, 2, 0], [1, 2, math.inf], [-410, 0, 80], [0, 0]]
)
def test_unreachable_and_nonfinite_goals_fail_closed(point):
    with pytest.raises(SafetyError):
        inverse_kinematics(point)


@pytest.mark.parametrize("q", [HOME[:5], LOWER - 0.01, UPPER + 0.01, [math.nan] * 6])
def test_joint_limits(q):
    with pytest.raises(SafetyError):
        minimum_jerk(HOME, q)


def test_non_affine_homography_and_depth_are_distinct_calibrations():
    camera = Camera(
        ((3, 0, 100), (0, 2, 5), (0.5, 0, 1)),
        ((2, 0, 0.5), (0, 1, 0.5), (0, 0, 1)),
        ((1, 0, 0, 10), (0, -1, 0, 20), (0, 0, -1, 600), (0, 0, 0, 1)),
    )
    uv = (0.5, 0.25)
    world = camera.unproject(uv, 19)
    np.testing.assert_allclose(world, [101.5 / 1.25, 5.5 / 1.25, 19])
    assert camera.project(world) == pytest.approx(uv)
    np.testing.assert_allclose(camera.unproject((0.7, 0.25), depth_mm=500), [60, 145, 100])
    with pytest.raises(SafetyError):
        camera.unproject(uv, depth_mm=-1)
    with pytest.raises(SafetyError):
        Camera().unproject(uv, depth_mm=200)
    with pytest.raises(SafetyError):
        Camera(homography=np.zeros((3, 3)))
    with pytest.raises(SafetyError, match="horizon"):
        Camera(((1, 0, 0), (0, 1, 0), (1, 0, -0.5))).unproject(uv)


@pytest.mark.parametrize("uv", [(-0.001, 0), (0, 1.01), (math.nan, 1), (0, math.inf)])
def test_pixel_domain(uv):
    with pytest.raises(SafetyError):
        Camera().unproject(uv)


def test_mujoco_extrinsics_and_quaternion():
    camera = mujoco_overview()
    np.testing.assert_allclose(camera.unproject((0.5, 0.5), depth_mm=750), [150, 0, 100], atol=1e-6)
    np.testing.assert_allclose(camera.camera_to_world[:3, 2], [-0.6408564, 0.6408564, -0.42261827])
    np.testing.assert_allclose(_quaternion(np.diag([1, -1, -1])), [1, 0, 0, 0])
    # Ninety degrees around Z, xyzw order.
    np.testing.assert_allclose(
        _quaternion(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])),
        [0, 0, math.sqrt(0.5), math.sqrt(0.5)],
    )


def test_trajectory_shape_rates_and_quintic_profile():
    target = inverse_kinematics([210, -88, 52])
    trajectory = minimum_jerk(HOME, target)
    assert DT == 0.01 and HZ == 100
    assert trajectory.duration == pytest.approx((len(trajectory.joints) - 1) * 0.01)
    np.testing.assert_array_equal(trajectory.joints[0], HOME)
    np.testing.assert_array_equal(trajectory.joints[-1], target)
    t = np.linspace(0, 1, len(trajectory.joints))[:, None]
    np.testing.assert_allclose(
        trajectory.joints, HOME + (target - HOME) * (10 * t**3 - 15 * t**4 + 6 * t**5), atol=1e-12
    )
    assert not trajectory.joints.flags.writeable
    assert np.max(np.abs(np.diff(trajectory.joints, axis=0))) / DT <= 1.25
    assert np.max(np.abs(np.diff(trajectory.joints, 2, axis=0))) / DT**2 <= 4
    assert np.max(trajectory.speeds) <= MAX_SPEED
    acceleration = np.diff(trajectory.positions, 2, axis=0) / DT**2
    assert np.linalg.norm(acceleration, axis=1).max() <= 800
    for i in range(0, len(trajectory.joints), 13):
        np.testing.assert_allclose(
            forward_kinematics(trajectory.joints[i]), trajectory.positions[i]
        )


def test_independent_verifier_rejects_teleportation_and_rate_spikes():
    with pytest.raises(SafetyError, match="velocity"):
        verify_trajectory([HOME, HOME + [0.1, 0, 0, 0, 0, 0]])
    with pytest.raises(SafetyError, match="joint acceleration"):
        verify_trajectory([HOME, HOME + [0, 0, 0, 0, 0.004, 0], HOME])
    path = minimum_jerk(HOME, inverse_kinematics([215, 55, 83]))
    with pytest.raises(SafetyError, match="TCP speed"):
        verify_trajectory(path.joints, Workspace(max_speed=12))
    with pytest.raises(SafetyError, match="TCP acceleration"):
        verify_trajectory(path.joints, Workspace(max_acceleration=25))
    slow = minimum_jerk(HOME, path.joints[-1], Workspace(max_speed=45))
    assert slow.duration > path.duration and slow.speeds.max() <= 45


@pytest.mark.parametrize(
    "kwargs",
    [
        {"z_floor": 7},
        {"max_speed": 201},
        {"reach_mm": 426},
        {"joint_speed": 10},
        {"max_acceleration": math.nan},
    ],
)
def test_custom_workspace_can_only_tighten_limits(kwargs):
    with pytest.raises(SafetyError):
        Workspace(**kwargs)


def test_laptop_tabletop_calibration_with_measured_landmarks():
    camera = Camera(((12, -180, 315), (-245, 15, 126), (0.17, -0.11, 1)))
    corners = [(0.05, 0.14), (0.85, 0.06), (0.9, 0.94), (0.02, 0.86), (0.38, 0.55)]
    world = [camera.unproject(p)[:2] for p in corners]
    recovered = Camera.from_table_points(corners, world)
    np.testing.assert_allclose(
        recovered.unproject((0.33, 0.73)), camera.unproject((0.33, 0.73)), atol=1e-7
    )
    with pytest.raises(SafetyError, match="degenerate"):
        Camera.from_table_points([(0.2, 0.5)] * 4, world[:4])
