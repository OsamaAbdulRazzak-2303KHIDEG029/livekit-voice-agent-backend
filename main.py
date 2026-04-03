"""
Xender's LiveKit Token Server
==============================
POST /token
Body (JSON, all required):
  {
    "session_token": "abc123",   ← Xender's session token (from backend)
    "user_id":       "usr_42",   ← user / waiter ID
    "table_id":      "table_3"   ← table identifier
  }

Returns:
  { "participantToken": "...", "serverUrl": "...", "roomName": "..." }
"""

import json
import os
from datetime import timedelta

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from livekit.api import AccessToken, CreateRoomRequest, LiveKitAPI, VideoGrants
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY     = os.getenv("LIVEKIT_API_KEY")
API_SECRET  = os.getenv("LIVEKIT_API_SECRET")
LIVEKIT_URL = os.getenv("LIVEKIT_URL")


class TokenRequest(BaseModel):
    session_token: str   # Xender's session token — validated by order API
    user_id:       str   # user / waiter identity
    table_id:      str   # table identifier


@app.post("/token")
async def generate_token(req: TokenRequest):
    # ── Validate env ────────────────────────────────────────────────────────
    missing = [k for k, v in {
        "LIVEKIT_URL": LIVEKIT_URL,
        "LIVEKIT_API_KEY": API_KEY,
        "LIVEKIT_API_SECRET": API_SECRET,
    }.items() if not v]
    if missing:
        raise HTTPException(status_code=500,
                            detail=f"Missing env vars: {missing}")

    # ── Validate input ───────────────────────────────────────────────────────
    if not req.session_token.strip():
        raise HTTPException(status_code=400, detail="session_token is required")
    if not req.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required")
    if not req.table_id.strip():
        raise HTTPException(status_code=400, detail="table_id is required")

    # ── Room name — stable per session_token so all users at a table share it
    room_name = f"xenders-{req.table_id}-{req.session_token}"

    # ── Metadata the agent reads via ctx.room.metadata ──────────────────────
    metadata = json.dumps({
        "user_id":       req.user_id,
        "table_id":      req.table_id,
        "session_token": req.session_token,   # agent passes this to order API
    })

    # ── Create room with metadata via LiveKit Server API ────────────────────
    # This is the ONLY way ctx.room.metadata gets populated in the agent.
    # Participant .with_metadata() is different — we set both for safety.
    try:
        async with LiveKitAPI(
            url=LIVEKIT_URL,
            api_key=API_KEY,
            api_secret=API_SECRET,
        ) as lkapi:
            await lkapi.room.create_room(
                CreateRoomRequest(
                    name=room_name,
                    metadata=metadata,
                )
            )
    except Exception as exc:
        # Room may already exist — that's fine, metadata is already set.
        print(f"⚠️  create_room: {exc}")

    # ── Participant token ────────────────────────────────────────────────────
    token = (
        AccessToken(API_KEY, API_SECRET)
        .with_identity(req.user_id)
        .with_name(req.user_id)
        .with_ttl(timedelta(minutes=60))
        .with_metadata(metadata)          # fallback if room metadata missing
        .with_grants(VideoGrants(
            room=room_name,
            room_join=True,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
        ))
        .to_jwt()
    )

    print(f"✅ Token | room={room_name} user={req.user_id} "
          f"table={req.table_id} session={req.session_token}")

    return JSONResponse(
        content={
            "participantToken": token,
            "serverUrl":        LIVEKIT_URL,
            "roomName":         room_name,
        },
        headers={"Cache-Control": "no-store"},
    )