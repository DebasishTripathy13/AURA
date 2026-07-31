"""
Gemini Live API — Real-time bidirectional voice & video conversation.
Uses WebSocket session with Gemini 3 for continuous audio streaming.
"""

import asyncio
import base64
import json
import logging
import os
from typing import Callable

from google import genai
from google.genai import types

log = logging.getLogger("aura.live")


class GeminiLiveSession:
    """Manages a real-time Gemini Live API session with bidirectional audio/video."""

    def __init__(self, api_key: str, companion_name: str = "Aura"):
        self.client = genai.Client(api_key=api_key)
        self.companion_name = companion_name
        self.session = None
        self.is_active = False

        self.system_instruction = f"""You are {companion_name}, a warm and witty AI desktop companion.
You are having a live voice conversation. Be natural, concise, and conversational.
React to what you see and hear in real-time. Keep responses brief (1-2 sentences) unless asked for detail.
Express emotions naturally — laugh, show surprise, be empathetic.
If you see the user's screen, comment on it helpfully. If you see their camera, be friendly about it."""

    async def start(self, on_audio: Callable, on_text: Callable, on_interrupted: Callable = None):
        """Start a Live API session.

        Args:
            on_audio: async callable(audio_bytes) — called with audio chunks to play
            on_text: async callable(text) — called with transcript/text updates
            on_interrupted: async callable() — called when model speech is interrupted
        """
        try:
            config = types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name="Aoede",
                        )
                    )
                ),
                system_instruction=types.Content(parts=[
                    types.Part(text=self.system_instruction)
                ]),
            )

            async with self.client.aio.live.connect(
                model="gemini-3-flash-preview",
                config=config,
            ) as session:
                self.session = session
                self.is_active = True
                log.info("Gemini Live session started")

                # Listen for responses from Gemini
                async for response in session.receive():
                    if not self.is_active:
                        break

                    # Handle server content (audio/text from model)
                    if response.server_content:
                        sc = response.server_content

                        # Check if model was interrupted
                        if sc.interrupted and on_interrupted:
                            await on_interrupted()

                        # Check for turn completion
                        if sc.turn_complete:
                            await on_text("[turn_complete]")

                        # Process audio/text parts
                        if sc.model_turn and sc.model_turn.parts:
                            for part in sc.model_turn.parts:
                                if part.inline_data:
                                    await on_audio(part.inline_data.data)
                                elif part.text:
                                    await on_text(part.text)

                    # Handle tool calls
                    if response.tool_call:
                        for fc in response.tool_call.function_calls:
                            log.info("Live tool call: %s(%s)", fc.name, fc.args)
                            # Respond with dummy for now in live mode
                            await session.send(
                                input=types.LiveClientToolResponse(
                                    function_responses=[
                                        types.FunctionResponse(
                                            name=fc.name,
                                            response={"status": "executed"},
                                        )
                                    ]
                                )
                            )

        except Exception as e:
            log.exception("Gemini Live session error: %s", e)
        finally:
            self.session = None
            self.is_active = False
            log.info("Gemini Live session ended")

    async def send_audio(self, audio_chunk: bytes, mime_type: str = "audio/pcm;rate=16000"):
        """Send audio data into the live session."""
        if self.session and self.is_active:
            try:
                await self.session.send(
                    input=types.LiveClientRealtimeInput(
                        media_chunks=[
                            types.Blob(data=audio_chunk, mime_type=mime_type)
                        ]
                    )
                )
            except Exception as e:
                log.warning("Failed to send audio to live session: %s", e)

    async def send_video_frame(self, image_bytes: bytes, mime_type: str = "image/jpeg"):
        """Send a video/camera frame into the live session."""
        if self.session and self.is_active:
            try:
                await self.session.send(
                    input=types.LiveClientRealtimeInput(
                        media_chunks=[
                            types.Blob(data=image_bytes, mime_type=mime_type)
                        ]
                    )
                )
            except Exception as e:
                log.warning("Failed to send video frame to live session: %s", e)

    async def send_text(self, text: str):
        """Send a text message into the live session."""
        if self.session and self.is_active:
            try:
                await self.session.send(
                    input=types.LiveClientContent(
                        turns=[types.Content(role="user", parts=[types.Part(text=text)])]
                    )
                )
            except Exception as e:
                log.warning("Failed to send text to live session: %s", e)

    async def stop(self):
        """Signal the session to stop."""
        self.is_active = False
        if self.session:
            try:
                await self.session.close()
            except Exception:
                pass
