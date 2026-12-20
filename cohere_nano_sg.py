import hashlib
import json
import os
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.stt.models.cohere_asr_v2 import Model

REPO = 'injaneity/cohere-transcribe-2.0-nano-sg'
REVISION = 'b668859105599ef42e2273e4bef0cca9ef9ae04c'
CACHE = Path(os.environ.get('SO101_MODEL_CACHE', Path.home() / '.cache' / 'so101')) / REPO / REVISION
FILES = {
    'config.json': '253a901c6c4de5c8b8512a90bdeba60fa29589dc359134ba61b6a583a67d1a54',
    'processor_config.json': '21c6aae7fec5de8e036425055ff92a6978b781eff62328307e3d7bcbb42005b5',
    'tokenizer.json': 'e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5',
    'model.safetensors': '06ad75a8989f97e4a4bc5b5062eae905cada1fbb32bd221b6f7054f50e57a196',
}


def verify():
    for name, checksum in FILES.items():
        with (CACHE / name).open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != checksum:
                raise RuntimeError(f'Invalid Cohere Nano SG file: {name}')


class CohereNanoSG:
    name = 'cohere-transcribe-2.0-nano-sg'
    label = 'Cohere Nano SG'

    def __init__(self):
        verify()
        self.model = Model(json.loads((CACHE / 'config.json').read_text()))
        tensors = mx.load(str(CACHE / 'model.safetensors'))
        weights = self.model.sanitize({key.removeprefix('model.'): value for key, value in tensors.items()})
        self.model.load_weights(list(weights.items()), strict=True)
        Model.post_load_hook(self.model, CACHE)
        self.model.eval()
        self.model._frontend.config.dither = 0
        warm = np.random.default_rng(0).integers(-600, 600, 32000, dtype='<i2')
        for length in (8000, 13760, 17600, 32000):
            self.decode(warm[:length].tobytes())

    def decode(self, pcm):
        samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
        return self.model.generate(samples, language='auto', transcript_mode='verbatim', max_tokens=48).text.strip()

    def push(self, snapshot):
        pcm, final = snapshot
        text = self.decode(pcm) if pcm else ''
        return [text] if text else [], text if final else None

    def close(self):
        self.model = None
        mx.clear_cache()


class SpeechWindow:
    def __init__(self, owner):
        self.owner = owner
        self.turn = self.discard = 0
        self.reset()

    def reset(self):
        self.lead = deque([bytes(640)] * 5, maxlen=5)
        self.frames = []
        self.voiced = self.silent = self.next_partial = 0

    def feed(self, frame, owner):
        if self.owner != owner:
            self.owner = owner
            self.reset()
            self.discard = 11
        samples = np.frombuffer(frame, dtype='<i2').astype(np.float32) / 32768
        speech = np.mean(samples**2) >= .003**2
        if self.discard:
            self.discard = 11 if speech else self.discard - 1
            return None
        if not self.frames:
            if not speech:
                self.lead.append(frame)
                return None
            self.frames.extend(self.lead)
            self.next_partial = len(self.frames) + 20
        self.frames.append(frame)
        self.voiced += int(speech)
        if speech and self.voiced == 6:
            self.turn += 1
        self.silent = 0 if speech else self.silent + 1
        if len(self.frames) >= 305:
            raise RuntimeError('Voice turn too long or microphone too noisy')
        if self.silent >= 11:
            pcm = b''.join(self.frames[:-7]) if self.voiced >= 6 else b''
            self.reset()
            return (pcm, True) if pcm else None
        if len(self.frames) >= self.next_partial and speech and self.voiced >= 8:
            self.next_partial = len(self.frames) + 18
            return b''.join(self.frames), False
        return None


if __name__ == '__main__':
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REVISION, local_dir=CACHE, allow_patterns=[*FILES, 'LICENSE'])
    verify()
    print('Verified', REPO, REVISION)
