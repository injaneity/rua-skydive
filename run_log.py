import asyncio
import base64
import json
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from uuid import uuid4


RUNS = Path(__file__).resolve().parent / "runs"
JPEG = "data:image/jpeg;base64,"
FRESH_MS = 2000
WRITERS = set()


def local_images(value, refs):
    if isinstance(value, list):
        return [local_images(item, refs) for item in value]
    if isinstance(value, dict):
        return {key: local_images(item, refs) for key, item in value.items()}
    if isinstance(value, str) and value.startswith(JPEG):
        return refs.get(value, '[image unavailable]')
    return value


class RunLog:
    def __init__(self, session_id=None):
        self.session_id = session_id
        self.path = None
        self.queue = deque()
        self.writer = None
        self.sequence = 0
        self.latest = None
        self.frames = deque(maxlen=3)
        self.keyframe_ms = 0
        self.pending = {}
        self.updated = asyncio.Event()
        self.closed = False

    def event(self, kind, *, jpeg=None, **fields):
        if not self.session_id or self.closed:
            return
        if len(self.queue) >= 512:
            print("[run] write backlog, dropping record", flush=True)
            return
        self.sequence += 1
        record = {**fields, 'seq': self.sequence, 'ts': time.time(), 'type': kind, 'session_id': self.session_id}
        self.queue.append((record, jpeg))
        if not self.writer or self.writer.done():
            self.writer = asyncio.create_task(self._drain())
            WRITERS.add(self.writer)
            self.writer.add_done_callback(WRITERS.discard)
        return self.sequence

    async def _drain(self):
        while self.queue:
            batch = list(self.queue)
            self.queue.clear()
            try:
                await asyncio.to_thread(self._write, batch)
            except Exception as exc:
                print(f"[run] cannot save batch: {exc}", flush=True)

    def _write(self, batch):
        if not self.path:
            RUNS.mkdir(mode=0o700, exist_ok=True)
            stamp = datetime.fromtimestamp(batch[0][0]['ts']).strftime('%Y%m%d-%H%M%S')
            slug = re.sub(r'[^a-zA-Z0-9_-]', '_', self.session_id)[:96]
            path = RUNS / f"{stamp}_{slug}"
            try:
                path.mkdir(mode=0o700)
            except FileExistsError:
                path = RUNS / f"{stamp}_{slug}_{uuid4().hex[:8]}"
                path.mkdir(mode=0o700)
            (path / 'frames').mkdir(mode=0o700)
            (path / 'events.jsonl').touch(mode=0o600)
            self.path = path
        with (self.path / 'events.jsonl').open('a', encoding='utf-8') as stream:
            for record, jpeg in batch:
                if jpeg:
                    try:
                        with os.fdopen(os.open(self.path / record['frame'], os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as image:
                            image.write(jpeg)
                    except OSError as exc:
                        record.update(type='frame.error', error=str(exc))
                line = json.dumps(record, separators=(',', ':'), ensure_ascii=True)
                stream.write(re.sub(r'\bsk-[a-zA-Z0-9_-]{16,}', '[redacted]', line) + '\n')

    def receive(self, data_url, camera, captured_ms, positions=None, role=None):
        if not self.session_id or self.closed:
            raise ValueError('No active run')
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError('Expected camera label')
        role = role or ('wrist' if re.search(r'shunccm|1bcf.*2281', camera, re.I) else 'laptop')
        if role not in ('wrist', 'laptop'):
            raise ValueError('Invalid camera role')
        if not isinstance(captured_ms, int) or not -20 <= int(time.time() * 1000) - captured_ms <= FRESH_MS:
            raise ValueError('Stale camera timestamp')
        switched = bool(self.latest and self.latest.get('role') != role)
        if self.latest and not switched and captured_ms <= self.latest['captured_ms']:
            raise ValueError('Out-of-order camera frame')
        if not isinstance(data_url, str) or not data_url.startswith(JPEG) or len(data_url) > 512_000:
            raise ValueError('Expected a small JPEG')
        jpeg = base64.b64decode(data_url[len(JPEG):], validate=True)
        if not jpeg.startswith(b'\xff\xd8\xff') or not jpeg.endswith(b'\xff\xd9'):
            raise ValueError('Invalid JPEG')
        if switched:
            self.frames.clear()
        self.latest = dict(captured_ms=captured_ms, camera=camera.strip()[:128], role=role, data_url=data_url,
                           jpeg=jpeg, positions=positions)
        for prior in self.frames:
            if prior['jpeg'] == jpeg:
                self.frames.remove(prior)
                break
        self.frames.append(self.latest)
        if captured_ms - self.keyframe_ms >= 2000 or switched:
            self.keyframe_ms = captured_ms
            self.event('frame.keyframe', frame=self.frame(), role=role)
        for seq, (after_ms, timer) in list(self.pending.items()):
            if captured_ms > after_ms:
                timer.cancel()
                del self.pending[seq]
                self.event('frame.after', for_seq=seq, frame=self.frame(), role=role)
        self.updated.set()
        self.updated = asyncio.Event()

    def frame(self, current=None):
        current = current or self.latest
        if not current or time.time() * 1000 - current['captured_ms'] > FRESH_MS:
            return None
        if 'frame' not in current:
            name = f"frames/{current['captured_ms']}_{current.get('role', 'cam')}.jpg"
            if not self.event('frame.saved', frame=name, jpeg=current['jpeg'], camera=current['camera'],
                              role=current.get('role', 'wrist'), captured_ms=current['captured_ms'],
                              positions=current['positions']):
                return None
            current['frame'] = name
        return current['frame']

    def images(self, refs):
        now = time.time() * 1000
        if not self.latest or now - self.latest['captured_ms'] >= 150:
            return []
        content = []
        role = self.latest.get('role', 'wrist')
        prior = next((item for item in self.frames if item is not self.latest and
                      item.get('role') == role and now - item['captured_ms'] < FRESH_MS), None)
        for item in (prior, self.latest):
            if not item:
                continue
            refs[item['data_url']] = self.frame(item)
            label = {'camera': item.get('role', 'wrist'), 'frame': 'current' if item is self.latest else 'earlier',
                     'captured_ms': item['captured_ms'], 'last_known_positions': item['positions']}
            content.extend([{'type': 'input_text', 'text': json.dumps(label, separators=(',', ':'))},
                            {'type': 'input_image', 'image_url': item['data_url'], 'detail': 'low'}])
        return content

    def before(self, kind, **fields):
        frame = self.frame()
        if not frame:
            fields['frame_missing'] = 'no_fresh_capture' if self.latest else 'no_active_camera'
        return self.event(kind, frame=frame, **fields)

    def after(self, kind, **fields):
        seq = self.event(kind, **fields)
        if not seq:
            return
        if not self.latest:
            self.event('frame.unavailable', for_seq=seq, reason='no_active_camera')
            return
        timer = asyncio.get_running_loop().call_later(FRESH_MS / 1000, self._missing, seq, 'camera_timeout')
        self.pending[seq] = (time.time() * 1000, timer)

    def _missing(self, seq, reason):
        self.pending.pop(seq)[1].cancel()
        self.event('frame.unavailable', for_seq=seq, reason=reason)

    async def next_image(self, expected_role=None):
        after_ms = time.time() * 1000
        if not self.latest:
            raise ValueError('No camera for requested observation')
        try:
            async with asyncio.timeout(FRESH_MS / 1000):
                while not self.closed and (
                    self.latest['captured_ms'] <= after_ms
                    or time.time() * 1000 - self.latest['captured_ms'] >= 150
                    or (expected_role and self.latest.get('role') != expected_role)
                ):
                    await self.updated.wait()
        except TimeoutError as exc:
            raise ValueError('Timed out waiting for a fresh post-action camera frame') from exc
        if self.closed:
            raise ValueError('Camera closed')

    def close(self, reason):
        self.latest = None
        self.frames.clear()
        self.updated.set()
        for seq in list(self.pending):
            self._missing(seq, reason)
        self.event('run.end', reason=reason)
        self.closed = True
