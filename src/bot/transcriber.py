import logging
from multiprocessing import Process, Queue

import nemo.collections.asr as nemo_asr
import torch

logger = logging.getLogger(__name__)


class Transcriber(Process):
    def __init__(self, input_queue: Queue, output_queue: Queue):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue

    def run(self):
        model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")

        if torch.cuda.is_available():
            logger.info("CUDA is available. Using GPU for transcription.")
            model = model.cuda()  # type: ignore

        while True:
            user_id, audio_data = self.input_queue.get()

            output = model.transcribe([audio_data])  # type: ignore

            output_text = output[0].text

            if output_text.strip() == "":
                logger.info(f"No transcribable audio for user {user_id}, skipping.")
                continue
            logger.info(f"Transcribed audio for user {user_id}: {output_text}")
            self.output_queue.put((user_id, output_text))
