import logging
import os
from multiprocessing import Process, Queue

import discord
import numpy as np
import scipy
import scipy.signal
from discord.ext import commands, voice_recv
from discord.opus import Decoder as OpusDecoder

logger = logging.getLogger(__name__)


class CustomAudioSink(voice_recv.AudioSink):
    def __init__(self, queue: Queue):
        super().__init__()
        self.queue = queue

    def wants_opus(self) -> bool:
        return False

    def write(
        self, user: discord.User | discord.Member | None, data: voice_recv.VoiceData
    ):
        if user is None:
            return
        pcm = np.frombuffer(data.pcm, dtype="<i2")
        stereo = pcm.reshape(-1, 2)

        left_channel = stereo[:, 0]

        num_samples = int(len(left_channel) * 16e3 / OpusDecoder.SAMPLING_RATE)
        resampled_audio = scipy.signal.resample(left_channel, num_samples).astype(
            np.float32
        )

        self.queue.put((user.id, resampled_audio))

    def cleanup(self): ...


class AssistantBot(commands.Bot):
    def __init__(
        self,
        intents: discord.Intents,
        queue: Queue,
        sync_commands: bool = False,
    ):
        super().__init__(command_prefix="/", intents=intents)
        self.queue = queue
        self.sync_commands = sync_commands

    async def on_ready(self):
        if self.sync_commands:
            logger.info("Syncing commands...")
            synced_commands = await self.tree.sync()
            logger.info(f"Synced {len(synced_commands)} commands.")

        logger.info(f"Logged on as {self.user}!")


class AudioReceiver(Process):
    def __init__(
        self,
        queue: Queue,
        sync_commands: bool = False,
    ):
        super().__init__()
        self.queue = queue
        self.sync_commands = sync_commands

    def run(self):
        # Initialize the bot
        bot = AssistantBot(discord.Intents.all(), self.queue)

        @bot.tree.command(name="connect", description="Connect to a voice channel")
        async def connect(interaction: discord.Interaction):
            if interaction.user.voice is None or interaction.user.voice.channel is None:
                await interaction.response.send_message(
                    "You are not connected to a voice channel.", ephemeral=True
                )
                return

            voice_channel = interaction.user.voice.channel

            voice_client: voice_recv.VoiceRecvClient = await voice_channel.connect(
                cls=voice_recv.VoiceRecvClient
            )

            voice_client.listen(CustomAudioSink(interaction.client.queue))

            await interaction.response.send_message(
                f"Connected to voice channel: {voice_channel.name}", ephemeral=True
            )

        @bot.tree.command(
            name="disconnect", description="Disconnect from the voice channel"
        )
        async def disconnect(interaction: discord.Interaction):
            if interaction.user.voice is None or interaction.user.voice.channel is None:  # type: ignore
                await interaction.response.send_message(
                    "You are not connected to a voice channel.", ephemeral=True
                )
                return

            voice_client: voice_recv.VoiceRecvClient | None = None
            for vc in interaction.client.voice_clients:
                if vc.channel.id == interaction.user.voice.channel.id:
                    voice_client = vc
                    break

            if voice_client is None or not voice_client.is_connected():
                await interaction.response.send_message(
                    "I am not connected to your voice channel.", ephemeral=True
                )
                return

            voice_client.stop_listening()
            await voice_client.disconnect()

            await interaction.response.send_message(
                "Disconnected from the voice channel.", ephemeral=True
            )

        # Get the bot token from environment variable and run the bot
        token = os.getenv("DISCORD_ASSISTANT_BOT_TOKEN")
        if token is None:
            raise ValueError("DISCORD_ASSISTANT_BOT_TOKEN is not set")
        else:
            bot.run(token)
