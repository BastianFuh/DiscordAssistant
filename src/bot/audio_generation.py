import io
import logging
from multiprocessing import Process, Queue

import librosa
import numpy as np
import soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from torch import Tensor, mul

logger = logging.getLogger(__name__)


class AudioGeneration(Process):
    def __init__(self, input_queue: Queue, output_queue: Queue):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue

    def run(self):
        multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

        while True:
            text = self.input_queue.get()
            # Placeholder for audio generation logic
            generated_audio: Tensor = multilingual_model.generate(
                text, language_id="de", audio_prompt_path="kane_short_mono.wav"
            )
            logger.info("Generated audio")

            # tensor: (1, samples) float32 [-1,1] -> (samples,) numpy
            audio = generated_audio.squeeze(0).detach().cpu().numpy()

            resampled_audio = librosa.resample(
                audio, orig_sr=multilingual_model.sr, target_sr=48000
            )

            pcm_audio = (resampled_audio * 32767).astype(np.int16)

            pcm_audio_stereo = np.repeat(pcm_audio[:, None], 2, axis=1)

            self.output_queue.put(pcm_audio_stereo)
