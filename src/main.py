import logging
from multiprocessing import Queue

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)
logging.getLogger("discord.ext.voice_recv.opus").setLevel(logging.ERROR)
logging.getLogger("discord.ext.voice_recv.reader").setLevel(logging.ERROR)

if __name__ == "__main__":
    from bot.audio_cache import AudioCache
    from bot.audio_generation import AudioGeneration
    from bot.audio_receiver import AudioReceiver
    from bot.text_processor import TextProcessor
    from bot.transcriber import Transcriber

    audio_input_queue = Queue()
    audio_chunk_queue = Queue()
    audio_event_queue = Queue()
    text_queue = Queue()
    tts_queue = Queue()
    generated_audio_queue = Queue()

    audio_receiver = AudioReceiver(
        audio_input_queue, audio_event_queue, generated_audio_queue
    )
    audio_cache = AudioCache(
        audio_input_queue,
        audio_event_queue,
        audio_chunk_queue,
        sampling_rate=16000,
        segment_length=10.0,
    )
    transcriber = Transcriber(audio_chunk_queue, text_queue)

    text_processor = TextProcessor(text_queue, tts_queue)

    audio_generation = AudioGeneration(tts_queue, generated_audio_queue)

    logger.info("Starting processes audio receiver")
    audio_receiver.start()

    logger.info("Starting processes audio cache")
    audio_cache.start()

    logger.info("Starting processes transcriber")
    transcriber.start()

    logger.info("Starting processes text processor")
    text_processor.start()

    logger.info("Starting processes audio generation")
    audio_generation.start()

    while True:
        pass
