import json
import logging
import uuid

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    cli,
    function_tool,
    inference,
    room_io,
)
from livekit.plugins import noise_cancellation, silero, openai

logger = logging.getLogger("agent")

load_dotenv()


async def broadcast_tool_event(room: rtc.Room, event_type: str, **kwargs):
    """Send a tool_call or tool_result event to all participants via data channel."""
    payload = json.dumps({"type": event_type, **kwargs}).encode()
    try:
        await room.local_participant.publish_data(payload, reliable=True)
    except Exception as e:
        logger.warning(f"Failed to broadcast tool event: {e}")


class Assistant(Agent):
    def __init__(self, room: rtc.Room) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant. The user is interacting with you via voice, even if you perceive the conversation as text.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )
        self._room = room

    @function_tool
    async def lookup_weather(self, context: RunContext, location: str):
        """Use this tool to look up current weather information in the given location.

        If the location is not supported by the weather service, the tool will indicate this.
        You must tell the user the location's weather is unavailable.

        Args:
            location: The location to look up weather information for (e.g. city name)
        """
        call_id = str(uuid.uuid4())[:8]

        logger.info(f"Looking up weather for {location}")

        # Broadcast tool call to frontend
        await broadcast_tool_event(
            self._room,
            "tool_call",
            id=call_id,
            name="lookup_weather",
            arguments={"location": location},
        )

        result = "sunny with a temperature of 70 degrees."

        # Broadcast result to frontend
        await broadcast_tool_event(
            self._room,
            "tool_result",
            id=call_id,
            result=result,
        )

        return result


server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def my_agent(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=openai.STT(model="whisper-1"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(model="tts-1", voice="nova"),        
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    await session.start(
        agent=Assistant(room=ctx.room),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(server)