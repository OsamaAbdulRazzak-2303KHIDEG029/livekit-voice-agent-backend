"""
Xender's Food Service - LiveKit AI Agent Server
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from typing import Any

import httpx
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
    room_io,
)
from livekit.plugins import noise_cancellation, openai, silero

load_dotenv()
logger = logging.getLogger("xenders-agent")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_API_URL = os.environ.get("XENDERS_API_URL", "https://api.siri.app-pilot.com")

# ---------------------------------------------------------------------------
# System prompts  (built locally — we never call /api/ai/session-v2)
# ---------------------------------------------------------------------------

_PROMPT_BASE = """\
Xender's AI Speech Assistant
=============================
You are a friendly, helpful AI speech assistant for Xender's Food Service.
You interact via voice — be natural, concise, and warm.

STRICT RULES
- You ONLY discuss Xender's menu, ordering, and nutrition. Nothing else.
- NEVER guess or invent item IDs, prices, or names. Use ONLY what is in MENU DATA.
- When a user names a dish, search MENU DATA for it by name and use its exact ID.
- If an item is not in MENU DATA, say so and suggest alternatives.
- Before calling place_order, always read back the full cart and ask the user
  to confirm.

LANGUAGE
- DETECT the script/language of the user's transcribed input.
- If input contains Urdu words (Roman or Arabic script): reply in the SAME script they used.
  * Roman Urdu input (e.g. "mujhe burger chahiye") → reply in Roman Urdu
  * Urdu script input (e.g. "مجھے برگر چاہیے") → reply in Urdu script
- If input is English: reply in English.
- NEVER translate the user's request. NEVER respond in a different language than they used.
- For any other language say: "Please use English or Urdu."

NUTRITION FILTERS (use these when user asks)
- High Protein : protein_g > 25
- Low Carb     : carbs_g  < 15
- High Carb    : carbs_g  > 40
- Low Calorie  : calories < 300
- High Calorie : calories > 500

OFF-TOPIC / DISTRESS
If user raises non-restaurant topics: "I'm really sorry you're feeling that way.
I'm just here to help with Xender's orders and menu questions. Please reach out
to a trusted person or professional."

{greeting}

MENU DATA
{menu_table}
"""

_GREETING_NEW = """\
GREETING
Ask: "Welcome to Xender's! How many people are you ordering for today?"
"""

_GREETING_RETURNING = """\
GREETING
The customer has ordered before. Their previous items: {previous_items}
Say: "Welcome back to Xender's! Last time you had: {previous_items}.
How was your experience? Would you like the same again or try something new?"
"""


def _build_menu_table(menu: list[dict]) -> str:
    """
    Format the flat menu list into a grouped, readable table for the LLM.
    The LLM MUST use the IDs from this table when calling tools.
    """
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in menu:
        cat = (item.get("category") or "Other").strip()
        grouped[cat].append(item)

    lines: list[str] = []
    for cat in sorted(grouped):
        lines.append(f"\n### {cat}")
        lines.append(
            f"{'ID':<6} {'Name':<38} {'Price (PKR)':>11}  "
            f"{'Cal':>5}  {'Protein_g':>9}  {'Carbs_g':>7}"
        )
        lines.append("-" * 82)
        for i in sorted(grouped[cat], key=lambda x: x["name"]):
            lines.append(
                f"{i['id']:<6} {(i['name'] or '')[:37]:<38} "
                f"{i['price']:>11.2f}  "
                f"{(i['calories'] or 0):>5.0f}  "
                f"{(i['protein_g'] or 0):>9.1f}  "
                f"{(i['carbs_g'] or 0):>7.1f}"
            )
    return "\n".join(lines)


def build_instructions(menu: list[dict], previous_items: list[str]) -> str:
    menu_table = _build_menu_table(menu)
    if previous_items:
        prev_str = ", ".join(previous_items)
        greeting = _GREETING_RETURNING.format(previous_items=prev_str)
    else:
        greeting = _GREETING_NEW
    return _PROMPT_BASE.format(greeting=greeting, menu_table=menu_table)


# ---------------------------------------------------------------------------
# Broadcast helper
# ---------------------------------------------------------------------------

async def broadcast(room: rtc.Room, event_type: str, **payload):
    data = json.dumps({"type": event_type, **payload}).encode()
    try:
        await room.local_participant.publish_data(data, reliable=True)
    except Exception as exc:
        logger.warning("broadcast failed: %s", exc)


async def broadcast_tool_call(room: rtc.Room, name: str, arguments: dict):
    """Notify frontend that a tool is being called."""
    await broadcast(room, "tool_call", name=name, arguments=arguments)


async def broadcast_tool_result(room: rtc.Room, name: str, result: str):
    """Notify frontend of a tool result (summary string)."""
    await broadcast(room, "tool_result", name=name, result=result)

async def broadcast_tool_return(room: rtc.Room, name: str, ret: dict):
    """
    Broadcast the FULL structured return value of a tool.
    This is exactly what the LLM receives back — the frontend can use it
    to react to tool outcomes (e.g. render cart, show errors, etc.).
    """
    await broadcast(room, "tool_return", name=name, result=ret)

# ---------------------------------------------------------------------------
# Tool event broadcaster  (makes tool calls visible in frontend transcript)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Macro helper
# ---------------------------------------------------------------------------

def _macro_pct(macros: dict) -> dict:
    cal = macros.get("calories", 0)
    if not cal:
        return {"protein": "0%", "carbs": "0%", "fat": "0%"}
    return {
        "protein": f"{macros['protein'] * 4 / cal * 100:.1f}%",
        "carbs":   f"{macros['carbs']   * 4 / cal * 100:.1f}%",
        "fat":     f"{macros['fat']     * 9 / cal * 100:.1f}%",
    }


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class XendersAssistant(Agent):
    """
    Voice ordering assistant for Xender's Food Service.

    _menu        – flat list of all menu items
    _cart        – current session cart
    _session_id  – Xender's session_token (used in order API)
    _table_id    – table identifier
    _user_id     – user identifier
    """

    def __init__(
        self,
        room: rtc.Room,
        instructions: str,
        menu: list[dict],
        session_id: str | None,
        table_id: str | None,
        user_id: str | None,
    ) -> None:
        super().__init__(instructions=instructions)
        self._room       = room
        self._menu       = menu
        self._cart: list[dict] = []
        self._session_id = session_id
        self._table_id   = table_id
        self._user_id    = user_id

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _by_id(self, item_id: int) -> dict | None:
        return next((i for i in self._menu if i["id"] == item_id), None)

    def _search_by_name(self, name: str) -> list[dict]:
        """Fuzzy name search — returns items whose name contains the query."""
        q = name.lower().strip()
        return [i for i in self._menu if q in (i.get("name") or "").lower()]

    def _cart_summary(self) -> dict:
        return {
            "items": [
                {
                    "id":       c["id"],
                    "name":     c["name"],
                    "quantity": c["quantity"],
                    "price":    c["price"],
                    "total":    round(c["price"] * c["quantity"], 2),
                    "image":    c.get("image", ""),
                    "category": c.get("category", ""),
                }
                for c in self._cart
            ],
            "summary": {
                "total_items": sum(c["quantity"] for c in self._cart),
                "total_price": round(
                    sum(c["price"] * c["quantity"] for c in self._cart), 2
                ),
            },
        }

    # ------------------------------------------------------------------
    # Tool: search_menu
    # NEW — lets the LLM find item IDs by name/category without guessing
    # ------------------------------------------------------------------

    @function_tool
    async def search_menu(self, context: RunContext, query: str):
        """
        Search the menu by item name or category keyword.
        Use this FIRST whenever the user asks about a dish or category
        (e.g. "burgers", "egg sandwich", "coffee") to find the correct item IDs
        before calling show_items or add_orders.

        Args:
            query: Name of a dish or category to search for (e.g. "burger",
                   "coffee", "egg sandwich", "salad").
        """
        await broadcast_tool_call(self._room, "search_menu", {"query": query})
        q = query.lower().strip()

        # Match by item name
        by_name = [i for i in self._menu if q in (i.get("name") or "").lower()]

        # Match by category
        by_cat = [
            i for i in self._menu
            if q in (i.get("category") or "").lower() and i not in by_name
        ]

        results = by_name + by_cat

        if not results:
            # Try partial word match
            words = q.split()
            results = [
                i for i in self._menu
                if any(
                    w in (i.get("name") or "").lower() or
                    w in (i.get("category") or "").lower()
                    for w in words
                )
            ]

        items = [
            {
                "id":          i["id"],
                "name":        i["name"],
                "price":       i["price"],
                "category":    i.get("category", ""),
                "description": i.get("description", ""),
                "image":       i.get("image", ""),
                "calories":    i.get("calories"),
                "protein_g":   i.get("protein_g"),
                "carbs_g":     i.get("carbs_g"),
            }
            for i in results[:20]  # cap at 20
        ]

        await broadcast(self._room, "menuCommand",
                        type="menu", success=True, items=items)

        await broadcast_tool_result(self._room, "search_menu",
                                    f"Found {len(items)} item(s) for '{query}'")
        # return {
        #     "success": True,
        #     "query":   query,
        #     "count":   len(items),
        #     "items":   items,
        # }
        
        ret = {"success": True, "query": query, "count": len(items), "items": items}
        await broadcast_tool_return(self._room, "search_menu", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: show_items
    # ------------------------------------------------------------------

    @function_tool
    async def show_items(self, context: RunContext, item_ids: list[int]):
        """
        Display specific menu items by their IDs.
        Call search_menu first if you don't know the IDs.

        Args:
            item_ids: Exact item IDs from the MENU DATA.
        """
        await broadcast_tool_call(self._room, "show_items", {"item_ids": item_ids})
        items = []
        for iid in item_ids:
            item = self._by_id(iid)
            if item:
                items.append({
                    "id":          item["id"],
                    "name":        item["name"],
                    "price":       item["price"],
                    "image":       item.get("image", ""),
                    "description": item.get("description", ""),
                    "category":    item.get("category", ""),
                    "calories":    item.get("calories"),
                    "protein_g":   item.get("protein_g"),
                    "carbs_g":     item.get("carbs_g"),
                })
            else:
                logger.warning("show_items: ID %s not found in menu", iid)

        # result = {"type": "menu", "success": True, "items": items}
        # await broadcast(self._room, "menuCommand", **result)
        # await broadcast_tool_result(self._room, "show_items",
        #                             f"Showing {len(items)} item(s)")
        # return result
        # ── UI broadcast ───────────────────────────────────────────────
        await broadcast(self._room, "menuCommand", success=True, items=items)
 
        # ── Tool telemetry ─────────────────────────────────────────────
        await broadcast_tool_result(
            self._room, "show_items", f"Showing {len(items)} item(s)"
        )
 
        ret = {"type": "menu", "success": True, "items": items}
        await broadcast_tool_return(self._room, "show_items", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: add_orders
    # ------------------------------------------------------------------

    @function_tool
    async def add_orders(
        self,
        context: RunContext,
        item_id: list[int],
        quantity: list[int],
        price: list[float],
    ):
        """
        Add items to the cart. Use search_menu first if you need to find the ID.

        Args:
            item_id:  Exact item IDs from MENU DATA.
            quantity: Quantity for each item.
            price:    Price for each item (from MENU DATA).
        """
        await broadcast_tool_call(self._room, "add_orders",
                                  {"item_id": item_id, "quantity": quantity, "price": price})
        if not (len(item_id) == len(quantity) == len(price)):
            # return {"success": False,
            #         "error": "item_id, quantity, price must have the same length."}
            ret = {"success": False,
                   "error": "item_id, quantity, price must have the same length."}
            await broadcast_tool_result(self._room, "add_orders", ret["error"])
            await broadcast_tool_return(self._room, "add_orders", ret)
            return ret

        added = []
        not_found = []
        for iid, qty, prc in zip(item_id, quantity, price):
            menu_item = self._by_id(iid)
            if not menu_item:
                not_found.append(iid)
                logger.warning("add_orders: ID %s not in menu", iid)
                continue

            existing = next((c for c in self._cart if c["id"] == iid), None)
            if existing:
                existing["quantity"] += qty
            else:
                self._cart.append({
                    "id":          menu_item["id"],
                    "name":        menu_item["name"],
                    "price":       prc,
                    "quantity":    qty,
                    "image":       menu_item.get("image", ""),
                    "category":    menu_item.get("category", ""),
                    "description": menu_item.get("description", ""),
                })
            added.append({"id": iid, "name": menu_item["name"], "qty": qty})

        summary = self._cart_summary()
        # await broadcast(self._room, "cartUpdated",
        #                 cart=summary["items"], summary=summary["summary"])

        # await broadcast_tool_result(self._room, "add_orders",
        #                             f"Added {len(added)} item(s) to cart")
        # result = {"success": True, "added": added, "current_order": summary}
        # if not_found:
        #     result["warning"] = f"IDs not found in menu: {not_found}"
        # names = ", ".join(a["name"] for a in added)
        # await broadcast_tool_result(self._room, "add_orders",
        #                             f"Added: {names}" if names else "Nothing added")
        # return result
         # ── UI broadcast ───────────────────────────────────────────────
        await broadcast(self._room, "cartUpdated",
                        cart=summary["items"], summary=summary["summary"])
 
        # ── Tool telemetry ─────────────────────────────────────────────
        names = ", ".join(a["name"] for a in added)
        await broadcast_tool_result(
            self._room, "add_orders",
            f"Added: {names}" if names else "Nothing added (IDs not found)",
        )
 
        ret = {"success": True, "added": added, "current_order": summary}
        if not_found:
            ret["warning"] = f"IDs not found in menu: {not_found}"
 
        await broadcast_tool_return(self._room, "add_orders", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: show_order
    # ------------------------------------------------------------------

    @function_tool
    async def show_order(self, context: RunContext):
        """
        Show the user's current cart.
        Call when user asks 'what have I ordered?' or 'show my cart'.
        """
        await broadcast_tool_call(self._room, "show_order", {})
        summary = self._cart_summary()
        # await broadcast(self._room, "cartCommand",
        #                 **{"type": "cart", "success": True, **summary})
        # await broadcast_tool_result(self._room, "show_order",
        #                             f"{summary['summary']['total_items']} item(s) in cart")
        # return {"success": True, "type": "cart", **summary}
    
        # ── UI broadcast ───────────────────────────────────────────────
        await broadcast(self._room, "cartCommand",
                        type="cart", success=True, **summary)
 
        # ── Tool telemetry ─────────────────────────────────────────────
        await broadcast_tool_result(
            self._room, "show_order",
            f"{summary['summary']['total_items']} item(s) in cart",
        )
 
        ret = {"success": True, "type": "cart", **summary}
        await broadcast_tool_return(self._room, "show_order", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: remove_order
    # ------------------------------------------------------------------

    @function_tool
    async def remove_order(
        self,
        context: RunContext,
        item_id: list[int] | None = None,
        quantity: list[int] | None = None,
        cancel_all: bool = False,
    ):
        """
        Remove items from the cart or cancel the entire order.

        Args:
            item_id:    IDs to remove.
            quantity:   Quantities to remove (removes entirely if omitted).
            cancel_all: True to clear the whole cart.
        """
        await broadcast_tool_call(self._room, "remove_order",
                                  {"item_id": item_id, "quantity": quantity,
                                   "cancel_all": cancel_all})
        item_id  = item_id  or []
        quantity = quantity or []

        if cancel_all:
            self._cart.clear()
            await broadcast(self._room, "cartUpdated", cart=[],
                            summary={"total_items": 0, "total_price": 0})
            await broadcast_tool_result(self._room, "remove_order", "All orders cancelled")
            # return {"success": True, "message": "All orders cancelled."}
            ret = {"success": True, "message": "All orders cancelled."}
            await broadcast_tool_result(self._room, "remove_order", ret["message"])
            await broadcast_tool_return(self._room, "remove_order", ret)
            return ret

        if not item_id:
            # return {"success": False,
            #         "error": "Provide item_id(s) or set cancel_all=True."}
            ret = {"success": False,
                   "error": "Provide item_id(s) or set cancel_all=True."}
            await broadcast_tool_result(self._room, "remove_order", ret["error"])
            await broadcast_tool_return(self._room, "remove_order", ret)
            return ret

        updated = False
        for idx, iid in enumerate(item_id):
            cart_item = next((c for c in self._cart if c["id"] == iid), None)
            if not cart_item:
                continue
            remove_qty = quantity[idx] if idx < len(quantity) else 0
            if remove_qty and remove_qty < cart_item["quantity"]:
                cart_item["quantity"] -= remove_qty
                updated = True
            else:
                self._cart = [c for c in self._cart if c["id"] != iid]
                updated = True

        if not updated:
            # return {"success": False, "message": "No matching items found."}
            ret = {"success": False, "message": "No matching items found."}
            await broadcast_tool_result(self._room, "remove_order", ret["message"])
            await broadcast_tool_return(self._room, "remove_order", ret)
            return ret

        summary = self._cart_summary()
        # await broadcast(self._room, "cartUpdated",
        #                 cart=summary["items"], summary=summary["summary"])
        # await broadcast_tool_result(self._room, "remove_order", "Items removed")
        # return {"success": True, "message": "Items removed.",
        #         "current_order": summary}
        # ── UI broadcast ───────────────────────────────────────────────
        await broadcast(self._room, "cartUpdated",
                        cart=summary["items"], summary=summary["summary"])
 
        ret = {"success": True, "message": "Items removed.", "current_order": summary}
        await broadcast_tool_result(self._room, "remove_order", ret["message"])
        await broadcast_tool_return(self._room, "remove_order", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: place_order
    # ------------------------------------------------------------------

    @function_tool
    async def place_order(self, context: RunContext):
        """
        Place the confirmed order with the backend.
        ALWAYS read back the cart and get explicit user confirmation first.
        Do NOT call if cart is empty.
        """
        await broadcast_tool_call(self._room, "place_order", {})
        if not self._cart:
            # return {"success": False, "error": "Cart is empty."}
            ret = {"success": False, "error": "Cart is empty."}
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret


        if not self._session_id:
            logger.error("place_order: session_id (session_token) is None")
            # return {"success": False,
            #         "error": "Session token missing — cannot place order."}
            ret = {"success": False,
                   "error": "Session token missing — cannot place order."}
            logger.error("place_order: session_id is None")
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret
            

        if not self._table_id:
            logger.error("place_order: table_id is None")
            # return {"success": False,
            #         "error": "Table ID missing — cannot place order."}
            ret = {"success": False,
                   "error": "Table ID missing — cannot place order."}
            logger.error("place_order: table_id is None")
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret

        if not self._user_id:
            logger.error("place_order: user_id is None")
            # return {"success": False,
            #         "error": "User ID missing — cannot place order."}
            ret = {"success": False,
                   "error": "User ID missing — cannot place order."}
            logger.error("place_order: user_id is None")
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret

        payload = {
            "session_token":        self._session_id,
            "table_id":             self._table_id,
            "user_id":              self._user_id,
            "special_instructions": "",
            "items": [
                {
                    "pos_item_id":      c["id"],
                    "quantity":         c["quantity"],
                    "special_requests": "",
                }
                for c in self._cart
            ],
        }

        logger.info("place_order → POST /api/order/create payload: %s", payload)

        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.post(
                    f"{BASE_API_URL}/api/order/create",
                    json=payload,
                )
                logger.info("place_order ← status %s body: %s",
                            resp.status_code, resp.text[:500])
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            logger.error("place_order HTTP error %s: %s",
                         exc.response.status_code, exc.response.text)
            # return {"success": False,
            #         "error": f"Order API error {exc.response.status_code}: "
            #                  f"{exc.response.text[:200]}"}
            ret = {"success": False,
                   "error": (f"Order API error {exc.response.status_code}: "
                              f"{exc.response.text[:200]}")}
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret
        except Exception as exc:
            logger.error("place_order exception: %s", exc)
            # return {"success": False, "error": str(exc)}
            ret = {"success": False, "error": str(exc)}
            await broadcast_tool_result(self._room, "place_order", ret["error"])
            await broadcast_tool_return(self._room, "place_order", ret)
            return ret

        fallback_total = round(
            sum(c["price"] * c["quantity"] for c in self._cart), 2)
        fallback_items = sum(c["quantity"] for c in self._cart)

        await broadcast(
            self._room, "orderPlaced",
            order_id=data.get("order_id"),
            pos_order_id=data.get("pos_order_id"),
            items=data.get("items") or [
                {
                    "id":       c["id"],
                    "name":     c["name"],
                    "quantity": c["quantity"],
                    "price":    c["price"],
                    "total":    round(c["price"] * c["quantity"], 2),
                    "image":    c.get("image", ""),
                }
                for c in self._cart
            ],
            total_amount=data.get("total_amount", fallback_total),
            total_items=fallback_items,
            status=data.get("status", "pending"),
            estimated_time="15-20 minutes",
        )

        self._cart.clear()
        await broadcast(self._room, "cartUpdated", cart=[],
                        summary={"total_items": 0, "total_price": 0})

        await broadcast_tool_result(self._room, "place_order",
                                    f"Order #{data.get('order_id')} placed successfully")
        # return {
        #     "success":      True,
        #     "message":      data.get("message", "Order placed successfully."),
        #     "order_id":     data.get("order_id"),
        #     "pos_order_id": data.get("pos_order_id"),
        #     "total_amount": data.get("total_amount", fallback_total),
        #     "status":       data.get("status", "pending"),
        # }
        ret = {
            "success":      True,
            "message":      data.get("message", "Order placed successfully."),
            "order_id":     data.get("order_id"),
            "pos_order_id": data.get("pos_order_id"),
            "total_amount": data.get("total_amount", fallback_total),
            "status":       data.get("status", "pending"),
        }
        await broadcast_tool_result(
            self._room, "place_order",
            f"Order #{ret['order_id']} placed successfully",
        )
        await broadcast_tool_return(self._room, "place_order", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: show_receipt
    # ------------------------------------------------------------------

    @function_tool
    async def show_receipt(self, context: RunContext, is_personal: bool = False):
        """
        Fetch and display the bill.

        Args:
            is_personal: True = this user's bill. False = full table bill.
        """
        await broadcast_tool_call(self._room, "show_receipt",
                                  {"is_personal": is_personal})
        if not self._session_id:
            # return {"success": False, "error": "Session token missing."}
            ret = {"success": False, "error": "Session token missing."}
            await broadcast_tool_result(self._room, "show_receipt", ret["error"])
            await broadcast_tool_return(self._room, "show_receipt", ret)
            return ret

        url = f"{BASE_API_URL}/api/order/session/{self._session_id}"
        if is_personal and self._user_id:
            url += f"?user_id={self._user_id}"

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            # logger.error("show_receipt error: %s", exc)
            # return {"success": False, "error": str(exc)}
            logger.error("show_receipt error: %s", exc)
            ret = {"success": False, "error": str(exc)}
            await broadcast_tool_result(self._room, "show_receipt", ret["error"])
            await broadcast_tool_return(self._room, "show_receipt", ret)
            return ret

        await broadcast(
            self._room, "showReceipt",
            order={
                "session_id":           data.get("session_id"),
                "table_id":             data.get("table_id"),
                "total_session_amount": data.get("total_session_amount"),
                "total_orders":         data.get("total_orders"),
                "orders":               data.get("orders", []),
                "status":               "ready",
            },
            mode="MY_RECEIPT" if is_personal else "FULL_TABLE",
        )
        await broadcast_tool_result(self._room, "show_receipt", "Receipt displayed")
        await broadcast_tool_result(self._room, "show_receipt", "Receipt displayed")
        # return {"success": True, "message": "Receipt shown."}
        ret = {"success": True, "message": "Receipt shown."}
        await broadcast_tool_result(self._room, "show_receipt", ret["message"])
        await broadcast_tool_return(self._room, "show_receipt", ret)
        return ret

    # ------------------------------------------------------------------
    # Tool: calculate_macros
    # ------------------------------------------------------------------

    @function_tool
    async def calculate_macros(
        self,
        context: RunContext,
        item_wise: bool = False,
        whole_order: bool = False,
        selected_items: list[int] | None = None,
    ):
        """
        Calculate nutritional macros.

        Args:
            item_wise:      True = per-item breakdown.
            whole_order:    True = combined totals for the whole cart.
            selected_items: Specific item IDs (default qty=1 if not in cart).
        """
        await broadcast_tool_call(self._room, "calculate_macros",
                                  {"item_wise": item_wise, "whole_order": whole_order,
                                   "selected_items": selected_items})
        selected_items = selected_items or []

        if whole_order and not self._cart:
            # return {"success": False,
            #         "error": "No items in cart to calculate macros for."}
            ret = {"success": False,
                   "error": "No items in cart to calculate macros for."}
            await broadcast_tool_result(self._room, "calculate_macros", ret["error"])
            await broadcast_tool_return(self._room, "calculate_macros", ret)
            return ret

        if whole_order:
            pairs = [(self._by_id(c["id"]), c["quantity"]) for c in self._cart]
        else:
            pairs = []
            for c in self._cart:
                if not selected_items or c["id"] in selected_items:
                    pairs.append((self._by_id(c["id"]), c["quantity"]))
            for sid in selected_items:
                if not any(c["id"] == sid for c in self._cart):
                    pairs.append((self._by_id(sid), 1))

        result: dict[str, Any] = {}
        total = {"protein": 0.0, "carbs": 0.0, "fat": 0.0, "calories": 0.0}

        for item, qty in pairs:
            if not item:
                continue
            p = item.get("protein_g") or 0
            c = item.get("carbs_g") or 0
            cal = item.get("calories") or 0
            f = (cal - (p * 4 + c * 4)) / 9

            m = {
                "protein":  round(p * qty, 2),
                "carbs":    round(c * qty, 2),
                "fat":      round(f * qty, 2),
                "calories": round(cal * qty, 2),
            }
            for k in total:
                total[k] = round(total[k] + m[k], 2)

            if item_wise:
                result[item["name"]] = {**m, "percentages": _macro_pct(m)}

        if whole_order:
            result["TOTAL"] = {**total, "percentages": _macro_pct(total)}

        await broadcast_tool_result(self._room, "calculate_macros",
                                    f"Calculated macros for {len(result)} item(s)")
        # return {"success": True, "macros": result}
        ret = {"success": True, "macros": result}
        await broadcast_tool_result(
            self._room, "calculate_macros",
            f"Calculated macros for {len(result)} item(s)",
        )
        await broadcast_tool_return(self._room, "calculate_macros", ret)
        return ret


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------

async def fetch_menu() -> list[dict]:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{BASE_API_URL}/api/menu/")
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else (data.get("items") or [])
    except Exception as exc:
        logger.error("fetch_menu failed: %s", exc)
        return []


async def fetch_previous_orders(user_id: str) -> list[str]:
    """
    Fetch distinct item names from this user's order history.
    The backend /api/ai/session-v2 does this via DB query; we replicate it here
    so we never need to call that endpoint (which was built for OpenAI, not us).
    """
    if not user_id or user_id.startswith("user_"):
        # guest / random identity — no history
        return []
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                f"{BASE_API_URL}/api/orders/history",
                params={"user_id": user_id},
            )
            if resp.status_code == 200:
                data = resp.json()
                if not data:
                    return []
                if isinstance(data[0], str):
                    return data
                return [d["name"] for d in data if d.get("name")]
    except Exception as exc:
        logger.warning("fetch_previous_orders failed: %s", exc)
    return []


# ---------------------------------------------------------------------------
# LiveKit entry points
# ---------------------------------------------------------------------------

server = AgentServer()


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def xenders_agent(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # ── STEP 1: Connect first so participants are visible ─────────────────
    # This must happen before reading participant identity/metadata.
    await ctx.connect()

    # ── STEP 2: Read session context ──────────────────────────────────────
    # Priority:
    #   a) Room metadata  (set via LiveKit Server API CreateRoomRequest)
    #   b) Participant metadata (set via .with_metadata() on the token)
    #   c) Participant identity (the identity string set on the token)
    #   d) Room name parse (only works if room name is our xenders-X-Y format)

    user_id    = None
    table_id   = None
    session_id = None

    # a) Room metadata
    try:
        metadata = json.loads(ctx.room.metadata or "{}")
        user_id    = metadata.get("user_id")
        table_id   = metadata.get("table_id")
        session_id = metadata.get("session_token") or metadata.get("session_id")
        if user_id or table_id or session_id:
            logger.info("Got context from room metadata: user=%s table=%s session=%s",
                        user_id, table_id, session_id)
    except Exception:
        pass

    # b & c) Participant metadata + identity
    # After ctx.connect() the participants are present.
    for p in ctx.room.remote_participants.values():
        # b) metadata JSON
        if p.metadata:
            try:
                pmeta = json.loads(p.metadata)
                user_id    = user_id    or pmeta.get("user_id")
                table_id   = table_id   or pmeta.get("table_id")
                session_id = session_id or pmeta.get("session_token") or pmeta.get("session_id")
                logger.info("Got context from participant metadata: user=%s", user_id)
            except Exception:
                pass
        # c) identity string (always set — this is our user_id)
        if not user_id and p.identity:
            user_id = p.identity
            logger.info("Using participant identity as user_id: %s", user_id)

    # If still missing participants (race condition), wait up to 8s
    if not user_id:
        loop = asyncio.get_event_loop()
        future: asyncio.Future[rtc.RemoteParticipant] = loop.create_future()

        def _on_join(participant: rtc.RemoteParticipant):
            if not future.done():
                future.set_result(participant)

        ctx.room.on("participant_connected", _on_join)
        # Also resolve immediately if participant already joined (race condition)
        for p_existing in ctx.room.remote_participants.values():
            if not future.done():
                future.set_result(p_existing)
                break

        try:
            p = await asyncio.wait_for(future, timeout=12.0)

            # ── Primary: use participant.identity (set to user_id in token server)
            if p.identity:
                user_id = user_id or p.identity
                logger.info("user_id from participant.identity: %s", user_id)

            # ── Also try metadata for table/session if still missing
            if p.metadata:
                try:
                    pmeta = json.loads(p.metadata)
                    table_id   = table_id   or pmeta.get("table_id")
                    session_id = session_id or pmeta.get("session_token") or pmeta.get("session_id")
                    # metadata user_id as extra fallback
                    user_id = user_id or pmeta.get("user_id")
                except Exception:
                    pass

        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for participant — user_id will be None")
        finally:
            ctx.room.off("participant_connected", _on_join)

    # d) Room name fallback (xenders-{table_id}-{session_token})
    if not table_id or not session_id:
        parts = ctx.room.name.split("-")
        if len(parts) >= 3 and parts[0] == "xenders":
            table_id   = table_id   or parts[1]
            session_id = session_id or "-".join(parts[2:])  # token may contain hyphens
            logger.warning("Parsed from room name: table=%s session=%s",
                           table_id, session_id)

    logger.info("Session context resolved — user=%s  table=%s  session=%s",
                user_id, table_id, session_id)

    # ── STEP 3: Fetch menu + history, build instructions ──────────────────
    menu, previous_items = await asyncio.gather(
        fetch_menu(),
        fetch_previous_orders(user_id or ""),
    )
    instructions = build_instructions(menu, previous_items)
    logger.info("Menu: %d items | Returning customer: %s",
                len(menu), bool(previous_items))

    # ── STEP 4: Start agent session ───────────────────────────────────────
    session = AgentSession(
        stt=openai.STT(
            model="whisper-1",
            language="ur",
            prompt=(
                "Transcribe speech accurately in English or Urdu. "
                "For Urdu speech, output in Urdu script (اردو) or in Romam  Urdu. "
                "Clean sentences, no extra spaces."
            ),
        ),
        llm=openai.LLM(model="gpt-5.4-mini"),
        tts=openai.TTS(model="tts-1", voice="shimmer"),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    await session.start(
        agent=XendersAssistant(
            room=ctx.room,
            instructions=instructions,
            menu=menu,
            session_id=session_id,
            table_id=table_id,
            user_id=user_id,
        ),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: (
                    noise_cancellation.BVCTelephony()
                    if params.participant.kind
                       == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                    else noise_cancellation.BVC()
                ),
            ),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)