import asyncio
import base64
import hashlib
import os
import re
import secrets
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from moonshine_voice import LineCompleted, ModelArch, Transcriber

VERSION = 'download.moonshine.ai/model/tiny-streaming-en/quantized_26_11_02'
CACHE = Path(os.environ.get('SO101_MODEL_CACHE', Path.home() / '.cache' / 'so101'))
FILES = ('adapter.ort', 'cross_kv.ort', 'decoder_kv.ort', 'encoder.ort', 'frontend.model.ort',
         'frontend.weights.ort', 'streaming_config.json', 'tokenizer.bin')
DIGEST = 'ce857918b584c75d4a0fce335dfb1e1587d51cb2fa2ff2b5583ff6ef279a936e'
STOP = re.compile(r"\b(?:stop(?:ped)?|cancel(?:led|ed)?|freeze|park(?:ed)?|halt|abort|emergency|do not|don't|dont|never|wait)\b", re.I)
QUERY = re.compile(r'\b(?:state|status|telemetry|voltage|temperature|positions?|battery|what do you see|describe)\b', re.I)
ACTION = re.compile(r'\b(?:wave|lift|lower|raise|look|turn|rotate|tilt|pan|reach|grab|grasp|point|pick up|put down|drop|release|hold|push|pull|tap|touch|dance|nod|shake|draw|write|code|open|close|move|go)\b', re.I)
DIRECTION = re.compile(r'\b(?:left|right|up|down|forward|backwards?|back|closer|away|higher|lower)\b', re.I)


def speech_frame(samples):
    return np.mean(samples**2) >= .003**2


def model_path():
    directory = CACHE / VERSION
    checksum = hashlib.sha256()
    for name in FILES:
        with (directory / name).open('rb') as file:
            checksum.update(hashlib.file_digest(file, 'sha256').hexdigest().encode())
    if checksum.hexdigest() != DIGEST:
        raise RuntimeError('Moonshine Tiny model checksum mismatch')
    return directory


def command(text):
    words = ' '.join(re.findall("[a-z0-9']+", text.lower()))
    words = words.removesuffix(' or not')
    if not words or STOP.search(words) or re.search(r"\b(?:not|no|instead of|before you|unless|should|would it|if|maybe|cannot|can't|cant|won't|wouldn't|shouldn't)\b", words):
        return False
    if re.search(r'\b(?:open|close)\b', words) and not re.search(r'\b(?:gripper|hand|claw|fingers|it)\b', words):
        return words in ('open', 'close')
    if re.search(r'\b(?:move|go)\b', words) and not (DIRECTION.search(words) or re.search(r'\b(?:towards?|to) .+', words)):
        return False
    return bool(ACTION.search(words) or QUERY.search(words) or
                (DIRECTION.search(words) and re.search(r'\b(?:little|slightly|bit|more|please|degrees|instead)\b', words)))


class Recognizer:
    name = 'moonshine-tiny'
    label = 'Moonshine Tiny'

    def __init__(self):
        self.model = Transcriber(model_path(), ModelArch.TINY_STREAMING, update_interval=.5)
        self.stream = None
        self.reset()
        with self.model.create_stream() as warm:
            warm.start()
            warm.add_audio([0.] * 9600)
            warm.stop()

    def reset(self):
        if self.stream is not None:
            self.stream.close()
        self.stream = None
        self.lead = deque([bytes(640)] * 15, maxlen=15)
        self.voiced = self.silent = self.frames = 0
        self.events = []
        self.completed = []
        self.error = None

    def event(self, event):
        if getattr(event, 'error', None):
            self.error = event.error
        elif event.line.text.strip():
            text = event.line.text.strip()
            if isinstance(event, LineCompleted):
                self.completed.append(text)
            if not self.events or self.events[-1] != text:
                self.events.append(text)

    def push(self, frame):
        samples = np.frombuffer(frame, dtype='<i2').astype(np.float32) / 32768
        speech = speech_frame(samples)
        if self.stream is None:
            if not speech:
                self.lead.append(frame)
                return [], None
            self.stream = self.model.create_stream()
            self.stream.add_listener(self.event)
            self.stream.start()
            for previous in self.lead:
                self.stream.add_audio((np.frombuffer(previous, dtype='<i2').astype(np.float32) / 32768).tolist())
        self.frames += 1
        self.voiced += int(speech)
        self.silent = 0 if speech else self.silent + 1
        self.stream.add_audio(samples.tolist())
        if self.frames >= 300:
            raise RuntimeError('Voice turn too long or microphone too noisy')
        if self.silent >= 11:
            self.stream.stop()
        if self.error:
            raise RuntimeError('Moonshine inference failed') from self.error
        events, self.events = self.events, []
        if self.silent < 11:
            return events, None
        final = self.completed[0] if self.voiced >= 6 and len(self.completed) == 1 else ''
        self.reset()
        return events, final

    def close(self):
        self.reset()
        self.model.close()


class VoiceInput:
    def __init__(self, controller):
        self.ctrl = controller
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='asr')
        self.engine = None
        self.socket = None
        self.generation = 0
        self.capture = 0
        self.muted = False
        self.drained = asyncio.Event()
        self.drained.set()

    async def fresh_frame(self):
        socket = self.socket
        if socket is None or self.muted or socket.closed:
            raise RuntimeError('Wrist stream is not active')
        if not 0 <= time.time()*1000 - self.capture < 145:
            changed = self.ctrl.run.updated
            try:
                async with asyncio.timeout(.35):
                    await socket.send_json({'type': 'refresh'})
                    await changed.wait()
            except TimeoutError:
                raise RuntimeError('No fresh wrist frame. Repeat your request.') from None
        if self.socket is not socket or self.muted or not 0 <= time.time()*1000 - self.capture < 150:
            raise RuntimeError('No fresh wrist frame. Repeat your request.')

    async def video(self, frames, session):
        while True:
            generation, camera, packet = await frames.get()
            if self.muted or generation != self.generation or session != self.ctrl.active_session_id:
                continue
            captured = struct.unpack_from('>Q', packet, 1)[0]
            if captured <= self.capture or not 0 <= time.time()*1000 - captured < 150:
                continue
            data = 'data:image/jpeg;base64,' + base64.b64encode(memoryview(packet)[9:]).decode('ascii')
            try:
                self.ctrl.ingest_frame(session, camera, captured, data)
            except ValueError:
                continue
            self.capture = captured

    async def work(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, function, *args)

    async def start(self):
        backend = os.environ.get('ASR_BACKEND', 'cohere')
        if backend == 'cohere':
            from cohere_nano_sg import CohereNanoSG
            self.engine = await self.work(CohereNanoSG)
        elif backend == 'moonshine':
            self.engine = await self.work(Recognizer)
        else:
            raise ValueError('ASR_BACKEND must be cohere or moonshine')
        print('ASR ready:', self.engine.name, flush=True)

    async def close(self):
        self.generation += 1
        if self.socket is not None:
            await self.socket.close(code=1001)
            await self.drained.wait()
        if self.engine:
            await self.work(self.engine.close)
        self.executor.shutdown(wait=True, cancel_futures=True)

    async def listen(self, request):
        ctrl = self.ctrl
        if request.host.split(':')[0] not in ('127.0.0.1', 'localhost') or request.headers.get('Origin') != f'http://{request.host}':
            raise web.HTTPForbidden()
        if self.socket is not None or ctrl.active_session_id or ctrl._blocked() or ctrl._busy():
            raise web.HTTPConflict(text='Voice session unavailable')
        socket = self.socket = web.WebSocketResponse(max_msg_size=256*1024, heartbeat=8, compress=False)
        self.drained.clear()
        session = 'voice-' + secrets.token_hex(12)
        queue = asyncio.Queue(maxsize=10)
        frames = asyncio.Queue(maxsize=1)
        tasks = []
        self.capture = 0
        self.muted = False
        camera = ''
        reason = 'voice_disconnect'
        try:
            await socket.prepare(request)
            await self.work(self.engine.reset)
            if ctrl._closing or ctrl._blocked() or ctrl._busy():
                return socket
            ctrl.active_session_id = session
            ctrl.start_run(session, voice_model=self.engine.name)
            ctrl.ui_clients.add(socket)
            await socket.send_json({'type': 'ready', 'session_id': session, 'voice_model': self.engine.label})
            tasks = [asyncio.create_task(self.consume(socket, queue, session)),
                     asyncio.create_task(self.video(frames, session))]
            def failed(task):
                if not task.cancelled() and task.exception() and ctrl.active_session_id == session:
                    ctrl._request_park('voice_failure')
                    asyncio.create_task(socket.close(code=1011))
            for task in tasks:
                task.add_done_callback(failed)
            last_audio = time.monotonic()
            camera_start = time.time() * 1000
            async for message in self.receive(socket):
                if not self.muted and time.monotonic() - last_audio > 1:
                    reason = 'audio_timeout'
                    break
                if not self.muted and time.time() * 1000 - (self.capture or camera_start) > 2300:
                    reason = 'camera_timeout'
                    break
                if message.type == WSMsgType.BINARY and message.data[:1] == b'A' and len(message.data) == 649 and not self.muted:
                    last_audio = time.monotonic()
                    captured = struct.unpack_from('>Q', message.data, 1)[0]
                    if not -2 <= time.time() * 1000 - captured <= 200:
                        reason = 'delayed_audio'
                        break
                    if queue.full():
                        while not queue.empty():
                            queue.get_nowait()
                        self.generation += 1
                        ctrl._request_park('audio_discontinuity')
                    queue.put_nowait((self.generation, ctrl.epoch, captured, message.data[9:]))
                elif message.type == WSMsgType.BINARY and not self.muted and camera and message.data[:1] == b'J' and len(message.data) > 10:
                    if frames.full():
                        frames.get_nowait()
                    frames.put_nowait((self.generation, camera, message.data))
                elif message.type == WSMsgType.TEXT and message.data.startswith('camera:') and not camera:
                    label = message.data[7:200].strip()
                    if not ('shunccm' in label.lower() or ('1bcf' in label.lower() and '2281' in label)):
                        reason = 'wrong_camera'
                        break
                    camera = label
                elif message.type == WSMsgType.TEXT and message.data in ('mute', 'resume', 'end', 'park', 'gap'):
                    if message.data == 'end':
                        reason = 'voice_end'
                        break
                    if message.data in ('park', 'gap'):
                        self.generation += 1
                        ctrl._request_park('media_' + message.data)
                        continue
                    self.muted = message.data == 'mute'
                    last_audio = time.monotonic()
                    camera_start = time.time() * 1000
                    if self.muted:
                        self.generation += 1
                        self.capture = 0
                        ctrl._request_park('voice_mute')
                    ctrl.run.event('voice.mute', muted=self.muted)
                elif message.type != WSMsgType.TEXT or message.data != 'idle' or not self.muted:
                    reason = 'invalid_audio'
                    break
        except TimeoutError:
            reason = 'audio_timeout'
        finally:
            self.generation += 1
            ctrl.ui_clients.discard(socket)
            try:
                if ctrl.active_session_id == session:
                    park = ctrl._request_park(reason)
                    for task in tasks:
                        task.cancel()
                    cook = ctrl.active_cook_task
                    try:
                        await asyncio.shield(asyncio.gather(park, *tasks, *([cook] if cook else []), return_exceptions=True))
                    finally:
                        ctrl.end_run(reason)
                        ctrl.active_session_id = None
            finally:
                self.socket = None
                self.drained.set()
        return socket

    async def receive(self, socket):
        while not socket.closed:
            message = await socket.receive(timeout=2 if self.muted else 1)
            if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                break
            yield message

    async def consume(self, socket, queue, session):
        ctrl = self.ctrl
        previous = ''
        stopped = False
        discard = 0
        current = (self.generation, ctrl.epoch)
        while True:
            generation, epoch, captured, frame = await queue.get()
            if generation != self.generation or epoch != ctrl.epoch or ctrl._blocked():
                continue
            if time.time() * 1000 - captured > 200:
                raise RuntimeError('Delayed audio')
            if (generation, epoch) != current:
                await self.work(self.engine.reset)
                previous, stopped = '', False
                discard = 11
                current = (generation, epoch)
            if discard:
                samples = np.frombuffer(frame, dtype='<i2').astype(np.float32) / 32768
                discard = 11 if speech_frame(samples) else discard - 1
                continue
            partials, final = await self.work(self.engine.push, frame)
            if socket.closed or ctrl.active_session_id != session or ctrl._closing:
                return
            if generation != self.generation or epoch != ctrl.epoch or ctrl._blocked():
                continue
            for text in partials:
                if text == previous or stopped:
                    continue
                detected = time.perf_counter()
                if STOP.search(text) or STOP.search(previous[-10:].rstrip(' .,!?-') + text.lstrip(' .,!?-')):
                    ctrl._request_park('voice_stop', text)
                    latency = (time.perf_counter() - detected) * 1000
                    ctrl.run.event('voice.reflex', transcript=text, signal_ms=round(latency, 3))
                    stopped = True
                    await socket.send_json({'type': 'subtitle', 'text': text, 'final': True})
                    await socket.send_json({'type': 'caption', 'text': 'Parking…'})
                    break
                elif ctrl._busy() and (command(text) or DIRECTION.fullmatch(text.lower().strip(' .,!?'))):
                    ctrl._preempt('new_instruction', text)
                    epoch = ctrl.epoch
                    current = (generation, epoch)
                else:
                    ctrl.run.event('voice.partial', text=text, reason='pending_final' if command(text) else 'unclear')
                previous = text
            if stopped:
                continue
            if final is not None:
                if ctrl._busy() and ctrl.active_cook_task.cancelling():
                    await asyncio.wait([ctrl.active_cook_task], timeout=.1)
                    if socket.closed or generation != self.generation or epoch != ctrl.epoch or ctrl.active_session_id != session:
                        continue
                if final and command(final) and not ctrl._busy() and not ctrl._blocked() and epoch == ctrl.epoch:
                    delegation = secrets.token_hex(12)
                    ctrl._record_transcript('user', final)
                    ctrl.run.event('session.delegation.created', id=delegation, reason='local_final', transcript=final)
                    ctrl._start_cook(final, delegation)
                else:
                    ctrl.run.event('voice.skip', transcript=final, reason='unclear_or_busy')
                    if final:
                        await socket.send_json({'type': 'caption', 'text': 'Unclear command. Please repeat.'})
                previous = ''
            if final:
                await socket.send_json({'type': 'subtitle', 'text': final, 'final': True})
            elif partials:
                for text in partials:
                    await socket.send_json({'type': 'subtitle', 'text': text, 'final': False})
                await socket.send_json({'type': 'refresh'})


if __name__ == '__main__':
    from moonshine_voice.download import download_model_from_info
    download_model_from_info({'model_arch': ModelArch.TINY_STREAMING, 'language': 'en',
                              'download_url': f'https://{VERSION}'}, cache_root=CACHE)
    print('Verified Moonshine Tiny Streaming:', model_path().name)
