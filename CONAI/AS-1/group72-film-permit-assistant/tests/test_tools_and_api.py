"""Tests for tools, state persistence and the Flask API."""
import pytest

from film_assistant.app import create_app
from film_assistant.models import ActionStatus
from film_assistant.registry import RegistryUnavailable


def test_state_persists_across_manager_instances(svc, chat):
    chat("I'm with Monsoon Diaries")
    chat("Is Harbour Warehouse approved for 15 Jan 2027?")
    state = svc.store.load("s1")
    assert state.production_title == "Monsoon Diaries"
    assert state.location_id == "L1" and state.date == "2027-01-15"


def test_sessions_are_isolated(svc, chat):
    chat("I'm with Monsoon Diaries", "a")
    assert svc.store.load("b").production_id is None


def test_reset_clears_context(svc, chat):
    chat("I'm with Monsoon Diaries")
    chat("reset")
    assert svc.store.load("s1").production_id is None


def test_book_tool_is_revalidated_and_refuses_unapproved(svc):
    loc = svc.tools.get_location("L3")
    prod = svc.tools.production_id("Monsoon Diaries")
    res = svc.tools.book("t", prod, loc, "2027-02-10", 10, {})
    assert res.status is ActionStatus.BLOCKED
    with svc.db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 3


def test_unique_index_stops_double_booking(svc):
    loc = svc.tools.get_location("L1")
    prod = svc.tools.production_id("Monsoon Diaries")
    assert svc.tools.book("t", prod, loc, "2027-01-15", 10, {}).status is ActionStatus.SUCCESS
    with svc.db.connect() as conn:
        with pytest.raises(Exception):
            conn.execute("INSERT INTO bookings(production_id, location_id, shoot_date, crew_size, status, created_at, updated_at)"
                         " VALUES (1,'L1','2027-01-15',5,'CONFIRMED','x','x')")


def test_registry_offline_raises(svc):
    svc.registry.set_online(False)
    with pytest.raises(RegistryUnavailable):
        svc.registry.fetch(1, "L1")


def test_approved_application_unlocks_booking(svc, chat):
    chat("I'm with Monsoon Diaries")
    chat("apply for the missing permits for City Market Street on 20 Feb 2027")
    chat("yes")
    with svc.db.connect() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM permits WHERE status='PENDING' AND location_id='L4'")]
    assert len(ids) == 2
    for pid in ids:
        assert svc.registry.decide(pid, "approve")
    reply = chat("Book City Market Street on 20 Feb 2027 with 30 crew")
    assert "Please confirm" in reply.text, reply.text


def test_audit_log_records_statuses(svc, chat):
    chat("I'm with Monsoon Diaries")
    chat("Book Harbour Warehouse for 15 Jan 2027 with 20 crew")
    chat("yes")
    with svc.db.connect() as conn:
        rows = {(r["action"], r["status"]) for r in conn.execute("SELECT action, status FROM audit_log")}
    assert ("book", "SUCCESS") in rows and ("notify_owner", "SIMULATED") in rows


@pytest.fixture
def client(svc):
    svc.settings.admin_token = "secret-token"
    return create_app(svc).test_client()


def test_api_chat_roundtrip(client):
    r = client.post("/api/chat", json={"message": "help", "session_id": "abc"})
    assert r.status_code == 200 and r.json["intent"] == "HELP"


def test_api_creates_session_id(client):
    r = client.post("/api/chat", json={"message": "hello"})
    assert r.status_code == 200 and len(r.json["session_id"]) >= 8


@pytest.mark.parametrize("payload", [None, {}, {"message": 5}, {"message": ""}, {"message": "x" * 501}])
def test_api_rejects_bad_input(client, payload):
    r = client.post("/api/chat", json=payload) if payload is not None else client.post("/api/chat", data="not json")
    assert r.status_code == 400


def test_api_rejects_bad_session_id(client):
    assert client.post("/api/chat", json={"message": "hi", "session_id": "../etc"}).status_code == 400


def test_admin_requires_token(client):
    assert client.post("/api/admin/registry", json={"online": False}).status_code == 403
    r = client.post("/api/admin/registry", json={"online": False}, headers={"X-Admin-Token": "secret-token"})
    assert r.status_code == 200 and r.json["permit_registry_online"] is False


def test_admin_disabled_without_configured_token(svc):
    svc.settings.admin_token = None
    c = create_app(svc).test_client()
    assert c.post("/api/admin/registry", json={"online": False}, headers={"X-Admin-Token": ""}).status_code == 403


def test_api_failed_status_when_registry_offline(client):
    client.post("/api/admin/registry", json={"online": False}, headers={"X-Admin-Token": "secret-token"})
    client.post("/api/chat", json={"message": "I'm with Monsoon Diaries", "session_id": "s"})
    r = client.post("/api/chat", json={"message": "Is Harbour Warehouse approved for 15 Jan 2027?", "session_id": "s"})
    assert r.json["statuses"] == ["FAILED"]


def test_ui_served_and_security_headers(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["X-Content-Type-Options"] == "nosniff"
