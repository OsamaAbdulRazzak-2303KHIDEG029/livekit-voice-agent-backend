import os
import random
from datetime import timedelta
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from livekit.api import AccessToken, VideoGrants
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY    = os.getenv("LIVEKIT_API_KEY")
API_SECRET = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")


def create_token(identity: str, name: str, room: str) -> str:
    token = AccessToken(API_KEY, API_SECRET)
    token = token.with_identity(identity)
    token = token.with_name(name)
    token = token.with_ttl(timedelta(minutes=15))
    token = token.with_grants(VideoGrants(
        room=room,
        room_join=True,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    ))
    return token.to_jwt()


@app.post("/token")
async def generate_token(request: Request):
    if not LIVEKIT_URL:
        raise HTTPException(status_code=500, detail="LIVEKIT_URL not set")
    if not API_KEY:
        raise HTTPException(status_code=500, detail="LIVEKIT_API_KEY not set")
    if not API_SECRET:
        raise HTTPException(status_code=500, detail="LIVEKIT_API_SECRET not set")

    identity = f"user_{random.randint(0, 9999)}"
    room     = f"room_{random.randint(0, 9999)}"
    name     = "user"

    token = create_token(identity, name, room)

    print(f"✅ Token issued | room={room} identity={identity}")

    return JSONResponse(
        content={
            "serverUrl":        LIVEKIT_URL,
            "roomName":         room,
            "participantName":  name,
            "participantToken": token,
        },
        headers={"Cache-Control": "no-store"},
    )