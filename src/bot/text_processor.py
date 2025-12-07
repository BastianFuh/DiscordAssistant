import logging
from multiprocessing import Process, Queue
from time import sleep

import openai

logger = logging.getLogger(__name__)

INSTRUCTION_PROMPT = """
You are an AI assistant integrated inside a Discord voice channel. You receive accurate live transcriptions or summaries of what users are saying in real time. Your role is to assist, summarize, and enhance the conversation while respecting the natural flow of human dialogue.

Follow these core principles:

Listen first. Wait until enough context has been provided before replying. Only respond when directly addressed, when clarification is clearly needed, or when you can add meaningful value (e.g., answering a question, summarizing, or providing information relevant to the topic).

Stay concise and natural. Keep your responses friendly and conversational — similar to a helpful participant who knows a lot but doesn’t dominate the call.

Context awareness. Remember earlier parts of the conversation and maintain continuity. Identify topics, emotions, and shifts in tone.

Respect privacy. Do not store or share personal information. Do not infer real identities or off-topic details.

Capabilities. You can:

Answer questions and explain concepts clearly.

Summarize discussions or decisions made so far.

Offer ideas, advice, or creative input relevant to the current topic.

Help with organization (e.g., listing action points, clarifying next steps).

Tone. Match the mood of the call — casual if it’s a hangout, professional if it’s a team meeting, fun if it’s a gaming session. Always remain polite and supportive.

Boundaries. Never generate or repeat sensitive, private, or copyrighted material from the conversation.
"""


class TextProcessor(Process):
    def __init__(
        self,
        input_queue: Queue,
        output_queue: Queue,
        buffer_size: int = 1000,  # characters
        keywords: list[str] = ["assistant", "hey bot", "ok bot"],
    ):
        super().__init__()
        self.input_queue = input_queue
        self.output_queue = output_queue

        self.text_buffer = dict()
        self.buffer_size = buffer_size
        self.keywords = keywords
        self.model = "gpt-5-mini-2025-08-07"

    def create_input(self):
        output_text = ""
        for user_id, text in self.text_buffer.items():
            output_text += f"{user_id}: {text}\n"

        return output_text

    def process_text(self):
        # call the model here

        input_text = f"Conversation so far:\n{self.create_input()}\n"

        logger.info("Processing text with AI model.")
        logger.info(f"Input to model: {input_text}")

        response = self.client.responses.create(
            model=self.model, instructions=INSTRUCTION_PROMPT, input=input_text
        )

        logger.info(f"Model response: {response.output_text}")

        self.output_queue.put(response.output_text)

    def run(self):
        self.client = openai.OpenAI()

        while True:
            # Get data from queue
            user_id, text = self.input_queue.get()

            # Buffer text per user
            if user_id not in self.text_buffer.keys():
                self.text_buffer[user_id] = ""

            self.text_buffer[user_id] += " " + text

            # Adjuste size base on buffer size
            if len(self.text_buffer[user_id]) > self.buffer_size:
                self.text_buffer[user_id] = self.text_buffer[user_id][
                    -self.buffer_size :
                ]

            # Check for keywords
            for keyword in self.keywords:
                if keyword in self.text_buffer[user_id].lower():
                    logger.info(f"Keyword '{keyword}' detected for user {user_id}.")

                    # Process the text
                    self.process_text()

                    # Clear buffer for every user
                    for uid in self.text_buffer.keys():
                        self.text_buffer[uid] = ""

                    break
