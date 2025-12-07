from multiprocessing import Process, Queue
from queue import Empty

import numpy as np


class AudioCache(Process):
    def __init__(
        self,
        input_queue: Queue,
        event_queue: Queue,
        output_queue: Queue,
        sampling_rate: int,
        segment_length: float,
    ):
        super().__init__()
        self.audio_data = {}
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.event_queue = event_queue

        self.target_segment_samples = int(sampling_rate * segment_length)

    def check_segment_complete(self):
        clear_list = []
        for user_id, audio in self.audio_data.items():
            if len(audio) >= self.target_segment_samples:
                clear_list.append(user_id)
                self.output_queue.put((user_id, audio))

        for user_id in clear_list:
            del self.audio_data[user_id]

    def run(self):
        while True:
            try:
                # Short time out so that the second queue can be checked
                item = self.input_queue.get(timeout=0.1)
                user_id, audio_chunk = item
                if user_id not in self.audio_data:
                    self.audio_data[user_id] = np.array([], dtype="<i2")
                self.audio_data[user_id] = np.concatenate(
                    (self.audio_data[user_id], audio_chunk)
                )
            except Empty:
                pass

            if not self.event_queue.empty():
                user_id, event = self.event_queue.get()
                if event == "stopped_speaking":
                    for user_id, audio in self.audio_data.items():
                        self.output_queue.put((user_id, audio))
                    self.audio_data.clear()

            # self.check_segment_complete()
