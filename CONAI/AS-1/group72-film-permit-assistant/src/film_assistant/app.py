"""Service wiring and the Flask application (callable API + web chat UI)."""
from __future__ import annotations

import hmac
import logging
import re
import uuid
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .config import Settings, load_settings
from .db import Database
from .dialogue import DialogueManager
from .registry import PermitRegistry
from .state import StateStore
from .tools import ToolBox

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class Services:
    settings: Settings
    db: Database
    registry: PermitRegistry
    tools: ToolBox
    store: StateStore
    dialogue: DialogueManager


def configure_logging(settings: Settings) -> None:
    logger = logging.getLogger("film_assistant")
    if logger.handlers:
        return
    logger.setLevel(logging.INFO)
    Path(settings.log_path).parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(settings.log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)


def build_services(settings: Settings | None = None, log_to_file: bool = True) -> Services:
    settings = settings or load_settings()
    if log_to_file:
        configure_logging(settings)
    db = Database(settings.db_path)
    db.init(seed=True)
    registry = PermitRegistry(db, online=not settings.registry_force_down)
    tools = ToolBox(db, registry, settings)
    store = StateStore(db)
    return Services(settings, db, registry, tools, store, DialogueManager(tools, store, settings))


def create_app(services: Services | None = None) -> Flask:
    svc = services or build_services()
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    def error(message: str, code: int):
        return jsonify({"error": message}), code

    def admin_ok() -> bool:
        token = svc.settings.admin_token
        supplied = request.headers.get("X-Admin-Token", "")
        return bool(token) and hmac.compare_digest(token.encode(), supplied.encode())

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "permit_registry_online": svc.registry.online, "today": svc.settings.today().isoformat()})

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "message" not in payload:
            return error("Send JSON like {\"message\": \"...\", \"session_id\": \"optional\"}.", 400)
        session_id = payload.get("session_id") or uuid.uuid4().hex
        if not isinstance(session_id, str) or not SESSION_RE.match(session_id):
            return error("session_id must be 1-64 characters of letters, digits, '_' or '-'.", 400)
        reply = svc.dialogue.handle(session_id, payload["message"])
        if reply.intent == "INVALID_INPUT":
            return jsonify({"session_id": session_id, "reply": reply.text, "intent": reply.intent, "statuses": []}), 400
        return jsonify({
            "session_id": session_id, "reply": reply.text, "intent": reply.intent, "statuses": reply.statuses,
            "awaiting": reply.awaiting, "entities": reply.entities, "latency_ms": round(reply.latency_ms, 2),
        })

    @app.get("/api/sessions/<session_id>")
    def session_state(session_id: str):
        if not SESSION_RE.match(session_id):
            return error("Invalid session id.", 400)
        return jsonify(svc.store.load(session_id).snapshot())

    @app.get("/api/locations")
    def locations():
        return jsonify(svc.tools.list_locations())

    @app.post("/api/admin/registry")
    def admin_registry():
        if not admin_ok():
            return error("Admin endpoints are disabled or the token is wrong.", 403)
        body = request.get_json(silent=True) or {}
        if not isinstance(body.get("online"), bool):
            return error("Send {\"online\": true|false}.", 400)
        svc.registry.set_online(body["online"])
        return jsonify({"permit_registry_online": svc.registry.online})

    @app.post("/api/admin/permits/<int:permit_id>/decide")
    def admin_decide(permit_id: int):
        if not admin_ok():
            return error("Admin endpoints are disabled or the token is wrong.", 403)
        body = request.get_json(silent=True) or {}
        try:
            changed = svc.registry.decide(permit_id, str(body.get("decision", "")))
        except ValueError as exc:
            return error(str(exc), 400)
        return jsonify({"permit_id": permit_id, "updated": changed}), (200 if changed else 404)

    return app
