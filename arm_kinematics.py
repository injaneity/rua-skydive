import math

import numpy as np

from robot_controller import LEVEL_ROLL, SERVO_IDS


HZ = 60
FLOOR = 12.0
JOINT_FLOOR = 45.0
RAD_PER_TICK = math.tau / 4096
READY = (2047, 1820, 2060, 2000, LEVEL_ROLL, 1850)
ELEVATED = (2047, 1780, 1940, 1920, LEVEL_ROLL, 1850)
LIFT = (2047, 1360, 2700, 2200, LEVEL_ROLL, 1850)
REST = (2038, 1011, 3103, 2793, 2140, 1856)
LIMITS = ((788, 3306), (866, 3228), (952, 3143), (882, 3213), (133, 3962), (1361, 2734))
SLEW = np.array([27, 24, 27, 30, 30, 30])
SLOW_SLEW = np.array([10, 9, 10, 12, 16, 22])
LIFT_SLEW = np.array([16, 16, 22, 22, 18, 22])


def _rpy(roll, pitch, yaw):
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    return np.array(((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
                     (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
                     (-sp, cp * sr, cp * cr)))


_ORIGINS = np.array(((38.8353, -0.00000897657, 62.4), (-30.3992, -18.2778, -54.2),
                     (-112.57, -28.0, 0), (-134.9, 5.2, 0), (0, -61.1, 18.1)))
_FIXED = (_rpy(3.14159, 0, -3.14159), _rpy(-1.5708, -1.5708, 0), _rpy(0, 0, 1.5708),
          _rpy(0, 0, -1.5708), _rpy(1.5708, 0.0486795, 3.14159))
_TCP = np.array([-0.777061, 0.848136, -106.683131])


def chain(ticks):
    angles = (np.asarray(ticks[:5], dtype=float) - 2047) * RAD_PER_TICK
    origin, rotation = np.zeros(3), np.eye(3)
    frames = np.empty((5, 3, 4))
    for index, angle in enumerate(angles):
        origin = origin + rotation @ _ORIGINS[index]
        rotation = rotation @ _FIXED[index] @ _rpy(0, 0, angle)
        frames[index, :, :3] = rotation
        frames[index, :, 3] = origin
    return origin + rotation @ _TCP, frames


def inverse_step(ticks, displacement, low, high, velocity=380):
    tcp, frames = chain(ticks)
    delta = np.array(displacement, dtype=float)
    delta[2] = max(delta[2], FLOOR + 1 - tcp[2])
    delta *= min(1, velocity / HZ / max(1e-9, np.linalg.norm(delta)))
    jacobian = np.cross(frames[:4, :, 2], tcp - frames[:4, :, 3]).T
    for _ in range(5):
        change = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 12**2 * np.eye(3), delta)
        blocked = ((ticks[:4] <= low[:4]) & (change < 0)) | ((ticks[:4] >= high[:4]) & (change > 0))
        if not np.any(blocked):
            break
        jacobian[:, blocked] = 0
    return change / RAD_PER_TICK


class Motion:
    def __init__(self, ticks=READY, limits=LIMITS):
        raw_low, raw_high = np.array(limits, dtype=int).T
        self.low = raw_low + 40
        self.high = raw_high - 40
        self.track_low = self.low.copy()
        self.track_high = self.high.copy()
        self.track_low[1] = max(1400, self.low[1])
        for index, degrees in ((0, 70), (3, 60), (4, 150)):
            span = round(math.radians(degrees) / RAD_PER_TICK)
            self.track_low[index] = max(self.low[index], 2047 - span)
            self.track_high[index] = min(self.high[index], 2047 + span)
        if (np.any(self.low > READY) or np.any(self.high < READY)
                or np.any(self.low > ELEVATED) or np.any(self.high < ELEVATED)
                or np.any(self.low > LIFT) or np.any(self.high < LIFT)):
            raise ValueError('Arm calibration does not support the safe lift')
        self.ticks = np.clip(np.array(ticks, dtype=float), raw_low + 2, raw_high - 2)
        self.path = []
        self.grip = None

    @property
    def target(self):
        return dict(zip(SERVO_IDS, np.rint(self.ticks).astype(int).tolist()))

    def _plan(self, waypoints, *, lift=False):
        self.grip = None
        self.path.clear()
        start = self.ticks.copy()
        slew = LIFT_SLEW if lift else SLEW
        for end in waypoints:
            distance = np.array(end, dtype=float) - start
            count = max(30 if lift else 24, math.ceil((1.25 if lift else 1.6) * np.max(np.abs(distance) / slew)))
            for step in range(1, count + 1):
                sample = start + distance * (0.5 - 0.5 * math.cos(math.pi * step / count))
                if not lift:
                    tcp_s, frames_s = chain(np.rint(sample))
                    if tcp_s[2] < FLOOR or frames_s[2:, 2, 3].min() < JOINT_FLOOR:
                        self.path.clear()
                        return False
                self.path.append(sample)
            start = np.array(end, dtype=float)
        self.path.reverse()
        return True

    def reset(self, lift=False):
        return self._plan([LIFT, READY] if lift else [READY], lift=lift)

    def elevate(self, lift=False):
        return self._plan([LIFT, ELEVATED] if lift else [ELEVATED], lift=lift)

    def tap_key(self, depth_mm=22.0):
        start = self.ticks.copy()
        start_tcp, _ = chain(np.rint(start))
        drop = min(float(depth_mm), max(0.0, start_tcp[2] - FLOOR))
        if drop < 2.0:
            return False
        target_z = start_tcp[2] - drop
        cur = start.copy()
        for _ in range(10):
            cur_tcp, _ = chain(np.rint(cur))
            rem = target_z - cur_tcp[2]
            if rem >= -0.8:
                break
            delta = inverse_step(cur, [0.0, 0.0, rem], self.low, self.high, velocity=380)
            delta = np.clip(delta, -SLEW[:4], SLEW[:4])
            cand = cur.copy()
            cand[:4] = np.clip(cur[:4] + delta, self.low[:4], self.high[:4])
            cand_tcp, cand_frames = chain(np.rint(cand))
            if cand_tcp[2] < FLOOR or cand_frames[2:, 2, 3].min() < JOINT_FLOOR:
                break
            cur = cand
        bottom_tcp, _ = chain(np.rint(cur))
        if start_tcp[2] - bottom_tcp[2] < 2.0:
            return False
        self.grip = None
        self.path.clear()
        down_steps, dwell_steps, up_steps = 8, 2, 8
        diff = cur - start
        for step in range(1, down_steps + 1):
            self.path.append(start + diff * (0.5 - 0.5 * math.cos(math.pi * step / down_steps)))
        for _ in range(dwell_steps):
            self.path.append(cur.copy())
        for step in range(1, up_steps + 1):
            self.path.append(cur - diff * (0.5 - 0.5 * math.cos(math.pi * step / up_steps)))
        self.path.reverse()
        return True

    def jog(self, keys, drag, slew, fast):
        change = np.zeros(6)
        movement = [('KeyW' in keys) - ('KeyS' in keys), ('KeyA' in keys) - ('KeyD' in keys),
                    ('KeyE' in keys) - ('KeyQ' in keys)]
        if drag is not None or any(movement):
            delta = drag - chain(self.ticks)[0] if drag is not None else np.array(movement) * ((350 if fast else 145) / HZ)
            change[:4] = inverse_step(self.ticks, delta, self.low, self.high, 380 if fast else 165)
        change[3] += (24 if fast else 9) * (('ArrowDown' in keys) - ('ArrowUp' in keys))
        change[4] = (27 if fast else 13) * (('ArrowRight' in keys) - ('ArrowLeft' in keys))
        change[:5] /= max(1, np.max(np.abs(change[:5]) / slew[:5]))
        if 'KeyX' in keys or 'KeyZ' in keys:
            self.grip = None
            change[5] = (30 if fast else 20) * (('KeyX' in keys) - ('KeyZ' in keys))
        elif self.grip is not None:
            change[5] = np.clip(self.grip - self.ticks[5], -slew[5], slew[5])
        return change

    def step(self, keys, drag=None, joint=None, *, fast=True):
        if self.path:
            self.ticks = self.path.pop()
            return
        slew = SLEW if fast else SLOW_SLEW
        if joint is None:
            change = self.jog(keys, drag, slew, fast)
        else:
            index, goal = joint
            remaining = goal - self.ticks[index]
            change = np.zeros(6)
            change[index] = np.clip(remaining if abs(remaining) < 4 else remaining / 2, -slew[index], slew[index])
        current_tcp, current_frames = chain(np.rint(self.ticks))
        for _ in range(6):
            candidate = np.clip(self.ticks + change, self.low, self.high)
            tcp, frames = chain(np.rint(candidate))
            above = tcp[2] >= FLOOR and frames[2:, 2, 3].min() >= JOINT_FLOOR
            escaping = ((current_tcp[2] < FLOOR or current_frames[2:, 2, 3].min() < JOINT_FLOOR)
                        and tcp[2] > current_tcp[2] + 0.5)
            if above or escaping:
                self.ticks = candidate
                return
            change[:5] *= 0.5
        self.ticks[5] = candidate[5]
