import asyncio
import json
import math
import threading
import time

from aiohttp import WSMsgType, web

from arm_kinematics import HZ, Motion, REST, chain
from robot_controller import FAST_VOLTAGE, MotionCancelled


KEYS = {'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'KeyZ', 'KeyX',
        'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'}


class Teleop:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.socket = web.WebSocketResponse(heartbeat=2, compress=False, max_msg_size=1024)
        self.ticket = threading.Event()
        self.input_event = asyncio.Event()
        self.epoch = 0
        self.connected = None
        self.powered = False
        self.sample = {}
        self.motion = Motion()
        self.last_contact = self.last_input = time.monotonic()
        self.next_probe = self.next_check = self.next_readback = 0
        self.reset_count = 0
        self.sim_parked = False
        self.park = None
        self.support_required = False
        self.clear_input()

    def clear_input(self):
        self.keys = set()
        self.tap_until = {}
        self.drag = None
        self.reset = False
        self.elevate = False
        self.tap = False
        self.grip = None
        self.joint = None

    def can_target(self):
        return (not self.motion.path and not self.sim_parked and not self.support_required
                and (self.connected is False or self.powered) and not self.ticket.is_set())

    def cancel(self):
        self.ctrl.robot.cancel(self.ticket)
        self.clear_input()
        self.input_event.set()

    def stop(self, reason):
        self.cancel()
        if self.connected or self.ctrl.robot.torque_enabled or self.ctrl.robot.fault:
            if self.park is None:
                self.park = self.ctrl._request_park(reason)
        else:
            self.motion = Motion(REST)
            self.sim_parked = True

    def receive(self, message):
        if not isinstance(message, dict):
            raise ValueError('Invalid teleop packet')
        if message.get('park') is True:
            self.stop('teleop_park')
            return
        if self.ticket.is_set() or self.connected is None or self.support_required or message.get('epoch') != self.epoch:
            return
        if message.get('clear') is True:
            self.clear_input()
            self.motion.grip = None
            self.input_event.set()
            return
        keys, drag, grip = message.get('keys', []), message.get('drag'), message.get('grip')
        if not isinstance(keys, list) or not all(isinstance(key, str) and key in KEYS for key in keys):
            raise ValueError('Invalid keyboard state')
        if drag is not None and not (isinstance(drag, list) and len(drag) == 3 and all(
                type(value) in (float, int) and math.isfinite(value) and abs(value) <= 1000 for value in drag)):
            raise ValueError('Invalid drag target')
        if grip is not None and not (type(grip) in (int, float) and 0 <= grip <= 1):
            raise ValueError('Invalid jaw target')
        joint = message.get('joint')
        if joint is not None:
            if not (isinstance(joint, list) and len(joint) == 2 and all(type(item) is int for item in joint)
                    and 0 <= joint[0] < 6
                    and self.motion.track_low[joint[0]] <= joint[1] <= self.motion.track_high[joint[0]]):
                raise ValueError('Invalid joint target')
            if not self.can_target():
                return
            self.tap_until.clear()
            self.grip = self.motion.grip = None
            self.joint = joint
        now = time.monotonic()
        if (set(keys) != self.keys or drag != self.drag or joint is not None or grip is not None
                or message.get('reset') is True or message.get('elevate') is True
                or message.get('tap') is True):
            self.input_event.set()
        for added in set(keys) - self.keys:
            self.tap_until[added] = now + (0.22 if message.get('coarse') is True else 0.075)
        self.keys, self.drag = set(keys), drag
        self.reset |= message.get('reset') is True
        self.elevate |= message.get('elevate') is True
        if message.get('tap') is True and self.can_target():
            self.tap = True
            self.tap_until.clear()
            self.grip = self.motion.grip = None
        if grip is not None:
            self.grip = grip
        if keys or drag is not None or self.grip is not None or self.reset or self.elevate or self.tap:
            self.joint = None
        self.last_contact = now
        if self.moving():
            self.last_input = self.last_contact

    def active_keys(self, now=None):
        now = time.monotonic() if now is None else now
        expired = [k for k, deadline in self.tap_until.items() if now >= deadline]
        for k in expired:
            del self.tap_until[k]
        return self.keys | set(self.tap_until)

    def moving(self):
        return bool(self.active_keys() or self.drag is not None or self.reset or self.elevate
                    or self.tap or self.grip is not None or self.joint is not None)

    async def read(self, target=None, wake=False, *, speed=1800, acc=60, margin=40):
        now = time.monotonic()
        check = now >= self.next_check or self.connected is not True
        read_pos = check or wake or target is None or now >= self.next_readback
        sample = await asyncio.to_thread(
            self.ctrl.robot.teleop_sample, self.ticket, target,
            wake=wake, check=check, read_pos=read_pos, speed=speed, acc=acc, margin=margin,
        )
        if self.ticket.is_set():
            raise MotionCancelled()
        if not sample['connected'] and not sample.get('unplugged'):
            raise RuntimeError(f"Hardware fault: {sample.get('error', 'unknown')}")
        if check:
            self.next_check = now + (0.12 if sample.get('torque_enabled') else 0.35)
        if read_pos:
            self.next_readback = now + 0.12
        if self.connected != sample['connected']:
            self.epoch += 1
            self.clear_input()
            self.connected = sample['connected']
            self.support_required = False
            self.sim_parked = False
            self.motion = Motion(sample['ticks'], sample['limits']) if self.connected else Motion()
        self.sample = sample
        self.powered = bool(sample.get('torque_enabled'))
        self.next_probe = now + 0.75

    async def publish(self, phase):
        ticks = list(self.motion.target.values()) if (self.powered or not self.connected) else self.sample['ticks']
        tcp, frames = chain(ticks)
        await asyncio.wait_for(self.socket.send_json({
            'epoch': self.epoch, 'phase': phase, 'reset': self.reset_count, 'ticks': ticks,
            'tcp': tcp.round(5).tolist(), 'frames': frames.reshape(5, 12).round(7).tolist(),
            'write_ms': self.sample.get('write_ms'), 'voltage': self.sample.get('min_voltage'),
            'torque': self.powered, 'connected': self.connected,
            'low': self.motion.track_low.tolist(), 'high': self.motion.track_high.tolist(),
            'can_target': self.can_target(), 'joint': self.joint,
        }), timeout=0.3)

    async def tick(self):
        now = time.monotonic()
        if now - self.last_contact > 0.35:
            self.clear_input()
            self.motion.grip = None
        if self.powered and (now - self.last_contact > 3.0 or now - self.last_input > 300):
            self.stop('teleop_timeout')
        if self.ticket.is_set():
            if self.park:
                await self.publish('parking')
                result = await asyncio.shield(self.park)
                if not result['ok'] and not result['state'].get('unplugged'):
                    raise RuntimeError('Park not confirmed')
                self.park = None
                self.powered = False
                self.connected = None
            if self.ctrl._closing:
                return
            self.ticket = threading.Event()
            self.epoch += 1
        if self.connected is None or (not self.connected and now >= self.next_probe):
            await self.read()
        if self.connected and not self.powered:
            if not self.moving() or self.sample['ticks'][1] >= 1400:
                self.clear_input()
                await self.read()
                if self.connected:
                    support = self.sample['ticks'][1] >= 1400
                    if support != self.support_required:
                        self.epoch += 1
                        self.clear_input()
                        self.support_required = support
                    await self.publish('support' if support else 'parked')
                    return
            else:
                await self.read(wake=True)
                if self.powered:
                    self.motion = Motion(self.sample['ticks'], self.sample['limits'])
                    if self.elevate:
                        self.motion.elevate(lift=True)
                        self.elevate = False
                    else:
                        self.motion.reset(lift=True)
        if self.sim_parked and self.moving():
            if self.elevate:
                self.motion.elevate(lift=True)
                self.elevate = False
            else:
                self.motion.reset(lift=True)
            self.sim_parked = False
        if self.elevate:
            self.motion.elevate(lift=self.motion.ticks[1] < 1400)
            self.elevate = False
        if self.reset:
            if not self.motion.path:
                self.motion.reset(lift=self.motion.ticks[1] < 1400 and not self.connected)
            self.reset_count += 1
            self.reset = False
        if self.grip is not None:
            self.motion.grip = self.motion.low[5] + self.grip * (self.motion.high[5] - self.motion.low[5])
            self.grip = None
        if self.tap:
            if not self.motion.path and self.can_target():
                self.motion.tap_key()
            self.tap = False
        ramping = bool(self.motion.path)
        headroom = (self.sample.get('min_voltage') or 0) >= FAST_VOLTAGE
        before = self.motion.ticks.copy()
        fast = not self.connected or (headroom and before[1] >= 1400)
        self.motion.step(self.active_keys(now), self.drag, self.joint, fast=fast)
        self.advanced = ramping or (self.motion.ticks != before).any()
        if self.joint is not None:
            index, goal = self.joint
            if self.motion.ticks[index] == goal or self.motion.ticks[index] == before[index]:
                self.joint = None
        if self.powered:
            if ramping:
                speed, acc = (1050, 30) if headroom else (650, 18)
            else:
                speed, acc = (3000, 160) if fast else (1800, 60)
            await self.read(
                self.motion.target,
                speed=speed,
                acc=acc,
                margin=8 if ramping else 40,
            )
        await self.publish(('lifting' if (ramping or self.motion.path) else 'live') if self.powered else 'sim')

    async def stream(self):
        deadline = time.monotonic()
        try:
            while not self.socket.closed and not self.ctrl._closing:
                self.input_event.clear()
                self.advanced = False
                try:
                    await self.tick()
                except MotionCancelled:
                    if not self.ticket.is_set():
                        raise
                period = 1 / (25 if self.connected and not self.powered else HZ)
                deadline = max(deadline + period, time.monotonic())
                delay = max(0, deadline - time.monotonic())
                if self.advanced:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(self.input_event.wait(), timeout=delay)
                        deadline = time.monotonic()
                    except asyncio.TimeoutError:
                        pass
        except (ConnectionError, asyncio.TimeoutError):
            self.stop('teleop_connection_lost')
        except Exception as error:
            self.stop('teleop_failure')
            print(f'[teleop] {error}', flush=True)
            if not self.socket.closed:
                await self.socket.send_json({'phase': 'fault'})
        finally:
            await self.socket.close()

    async def listen(self, request):
        task = None
        try:
            await self.socket.prepare(request)
            if self.ctrl._closing or self.ticket.is_set():
                return self.socket
            task = asyncio.create_task(self.stream())
            async for incoming in self.socket:
                if incoming.type != WSMsgType.TEXT:
                    break
                try:
                    self.receive(json.loads(incoming.data))
                except (ValueError, OverflowError, RecursionError):
                    break
        finally:
            if task:
                self.stop('teleop_disconnect')
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if self.park:
                    await asyncio.shield(self.park)
        return self.socket
