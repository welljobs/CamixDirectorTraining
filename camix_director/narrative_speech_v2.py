"""Local trailing speech windows. Never emit a transcript, token IDs or per-mic audio."""
import importlib.metadata
import math
from pathlib import Path

import numpy as np
import torch

from .perception_v2 import Perception
from .shared_asd_v2 import mixed_audio
from .storage import digest_file
from .weights_v2 import ASSETS

HOP = 2.
LATENCY = .5  # Declared offline publication budget, not a hardware benchmark.
WINDOW = 6
PROMPTS = {
    'explain': ('Let me explain my view on this subject.', '我先解释一下我的想法。'),
    'question': ('What do you think? Can you answer this question?', '你怎么看？能回答这个问题吗？'),
    'response': ('Yes, I agree with you. That is a good point.', '对，我同意你的看法，很有道理。'),
    'show': ('Look here, I will show you how it works on the board.', '请看这里，我在白板上给大家演示一下。'),
    'detail': ('Look at this small part, this button on the device.', '看一下这个零件和设备上的按钮细节。'),
    'transition': ('To sum up, now we move on to the next topic.', '总结一下，现在我们进入下一个话题。')
}
SPEECH = ('present','context_known','topic_distance',*PROMPTS)
FILES = {k:v for k,v in ASSETS.items() if k.startswith(('text/','whisper/'))}


def spec(language):
    if language not in ('en','zh','auto'):
        raise ValueError('Invalid narrative language')
    return dict(language=language,fields=list(SPEECH),hop_s=HOP,publication_s=LATENCY,window_s=WINDOW,assets=FILES,
                code={k:digest_file(Path(__file__).with_name(k)) for k in
                      ('narrative_speech_v2.py','perception_v2.py','shared_asd_v2.py','media.py')},
                versions={k:importlib.metadata.version(k) for k in
                          ('faster-whisper','ctranslate2','transformers','safetensors','tokenizers','torch','numpy','av')})


class SpeechProbe:
    """Only the ASR and sentence encoder from the local perception pipeline."""
    def __init__(self,root,language):
        from faster_whisper import WhisperModel
        from transformers import AutoModel, AutoTokenizer
        self.root = Path(root).resolve()
        self.language = spec(language)['language']
        directory = self.root/'data/perception_v2/assets'
        for k,v in FILES.items():
            p = directory/k
            if not p.resolve().is_relative_to(self.root/'data') or not p.is_file() or digest_file(p)!=v:
                raise ValueError('Missing or altered narrative asset: '+k)
        for sub in ('text','whisper'):
            if any(p.relative_to(directory).as_posix() not in FILES for p in (directory/sub).iterdir()):
                raise ValueError('Unexpected unpinned speech files')
        self.asr = WhisperModel(str(directory/'whisper'),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(directory/'text',local_files_only=True,trust_remote_code=False)
        self.text = AutoModel.from_pretrained(directory/'text',local_files_only=True,
                                              trust_remote_code=False,use_safetensors=True).eval()
        with torch.inference_mode():
            tokens = self.tokenizer([s for pair in PROMPTS.values() for s in pair],padding=True,return_tensors='pt')
            mask = tokens['attention_mask'].unsqueeze(-1)
            vectors = (self.text(**tokens).last_hidden_state*mask).sum(1)/mask.sum(1).clamp_min(1)
            self.anchors = torch.nn.functional.normalize(vectors).reshape(len(PROMPTS),2,-1).numpy()

    def read(self,cameras,end):
        # Keep the read bounded even several hours into the event. One mixed channel.
        start = max(0.,end-WINDOW)
        cams = [dict(c,audio_offset_s=c['audio_offset_s']+start) for c in cameras]
        pcm,ok = mixed_audio(self.root,cams,np.arange(1,end-start+1))
        if not ok.all():
            return None
        vector,_ = Perception.speech(self,pcm.reshape(-1))
        return vector


class SpeechClock:
    """One sequential event. The slow topic centroid sees each published window just once."""
    def __init__(self,probe,cameras):
        self.probe = probe
        self.cameras = cameras
        self.lag = max([c['video_delay_s'] for c in cameras]+[c['audio_delay_s'] for c in cameras if c['audio']])
        self.last = self.centroid = self.last_word = None
        self.end = 0.
        self.value = np.zeros(len(SPEECH),np.float32)

    def step(self,cutoff,duration,audio_end,valid,stop_file=None):
        if not math.isfinite(cutoff) or (self.last is not None and cutoff<=self.last):
            raise ValueError('Narrative speech clock reversed')
        if self.last is not None and cutoff-self.last>1.01:
            self.centroid = self.last_word = None
            self.value.fill(0)
        self.last = cutoff
        if stop_file and Path(stop_file).exists():
            raise InterruptedError('Narrative speech stopped')
        end = math.floor((cutoff-self.lag-LATENCY+1e-7)/HOP)*HOP
        if not valid or end<4 or end>=duration or end>audio_end+1e-6:
            self.value.fill(0)
            return self.value.copy(),0.
        if not math.isfinite(audio_end) or audio_end>cutoff+1e-6 or end+self.lag+LATENCY>cutoff+1e-6:
            raise ValueError('Unpublished narrative audio')
        if self.end==end:
            return self.value.copy(),end
        self.end = end
        self.value.fill(0)
        v = self.probe.read(self.cameras,end)
        if v is not None:
            if not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1.,atol=1e-4):
                raise ValueError('Invalid narrative embedding')
            known = self.centroid is not None and end-self.last_word<=12.
            distance = 0.
            if known:
                distance = 1.-float(v@self.centroid)
                keep = math.exp(-(end-self.last_word)/20.)
                avg = self.centroid*keep+v*(1.-keep)
                self.centroid = avg/max(np.linalg.norm(avg),1e-6)
            else:
                self.centroid = v.copy()
            self.last_word = end
            similarities = (self.probe.anchors@v).max(axis=1)
            self.value[:] = [1.,float(known),np.clip(distance,0.,1.),*np.clip(similarities,-1.,1.)]
        return self.value.copy(),end
