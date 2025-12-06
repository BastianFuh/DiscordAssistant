import logging
from email.mime import audio
from multiprocessing import Process, Queue
from typing import Iterable, Tuple

import faster_whisper
import faster_whisper.transcribe
import nemo.collections.asr as nemo_asr
import numpy as np

logger = logging.getLogger(__name__)


class Transcriber(Process):
    def __init__(self, input_queue: Queue, output_queue: Queue):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue

    def run(self):
        # self.transcriber = faster_whisper.WhisperModel(
        #    "large-v3-turbo", device="cuda", compute_type="float32", num_workers=2
        # )

        test = nemo_asr.models.ASRModel.from_pretrained(
            "nvidia/parakeet-tdt-0.6b-v3"
        ).cuda()

        while True:
            user_id, audio_data = self.input_queue.get()
            # # Placeholder for transcription logic
            # output: Tuple[
            #     Iterable[faster_whisper.transcribe.Segment],
            #     faster_whisper.transcribe.TranscriptionInfo,
            # ] = self.transcriber.transcribe(
            #     audio_data.astype(np.float32),
            #     beam_size=10,
            #     language="de",
            #     condition_on_previous_text=False,
            # )
            #
            # if output[1].language_probability < 0.8:
            #     logger.info(
            #         f"Low confidence transcription for user {user_id}, skipping."
            #     )
            #     continue  # Skip low-confidence transcriptions

            output = test.transcribe([audio_data])

            output_text = output[0].text

            # output_text = ""
            # for segment in output[0]:
            #     output_text += segment.text

            logger.info(f"Transcribed audio for user {user_id}: {output_text}")
            self.output_queue.put((user_id, output_text))
