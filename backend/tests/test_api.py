"""End-to-end API tests over the real router stack."""

from __future__ import annotations

from fastapi.testclient import TestClient

API = "/api/v1"


def test_health_reports_providers(client: TestClient):
    body = client.get(f"{API}/health").json()
    assert body["status"] == "ok"
    assert body["providers"]["llm_provider"] == "mock"


def test_register_login_and_me(client: TestClient):
    registered = client.post(
        f"{API}/auth/register",
        json={"email": "a@b.com", "full_name": "A B", "password": "password123"},
    )
    assert registered.status_code == 201
    token = registered.json()["access_token"]

    duplicate = client.post(
        f"{API}/auth/register",
        json={"email": "a@b.com", "full_name": "A B", "password": "password123"},
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "conflict"

    logged_in = client.post(f"{API}/auth/login", json={"email": "a@b.com", "password": "password123"})
    assert logged_in.status_code == 200

    wrong = client.post(f"{API}/auth/login", json={"email": "a@b.com", "password": "nope12345"})
    assert wrong.status_code == 401

    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["email"] == "a@b.com"


def test_protected_routes_reject_anonymous_callers(client: TestClient):
    for path in ("/auth/me", "/memories", "/insights/dashboard"):
        assert client.get(f"{API}{path}").status_code == 401


def test_onboarding_builds_the_profile(auth_client: TestClient):
    response = auth_client.post(
        f"{API}/personality/onboarding",
        json={
            "display_name": "Arjun",
            "bio": "Student in Pune.",
            "answers": {"o1": 5, "o2": 5, "o3": 1, "n1": 5},
            "writing_samples": [
                {
                    "label": "journal",
                    "content": (
                        "ok so today was fine i guess. worked on the thing, got stuck, "
                        "went for a walk and it sorted itself out lol. classic."
                    ),
                }
            ],
            "values": ["honesty"],
            "interests": ["trekking", "machine learning"],
            "seed_memories": ["I am a final year student in Pune."],
        },
    )
    assert response.status_code == 200
    profile = response.json()["profile"]
    assert profile["display_name"] == "Arjun"
    assert profile["big_five"]["openness"] > 50
    assert profile["style_rules"]
    assert profile["sample_word_count"] > 0
    # one seed memory + one per interest
    assert response.json()["memories_created"] == 3


def test_questionnaire_bank_is_served(auth_client: TestClient):
    body = auth_client.get(f"{API}/personality/questionnaire").json()
    assert len(body["items"]) == 25
    assert len(body["scale"]) == 5


def test_memory_crud_roundtrip(auth_client: TestClient):
    created = auth_client.post(
        f"{API}/memories",
        json={"content": "I keep a paper notebook for everything.", "kind": "preference"},
    )
    assert created.status_code == 201
    memory_id = created.json()["id"]

    updated = auth_client.patch(
        f"{API}/memories/{memory_id}", json={"importance": 9.0, "tags": ["notebook"]}
    )
    assert updated.json()["importance"] == 9.0

    listed = auth_client.get(f"{API}/memories", params={"tag": "notebook"}).json()
    assert listed["total"] == 1

    assert auth_client.delete(f"{API}/memories/{memory_id}").status_code == 200
    assert auth_client.get(f"{API}/memories/{memory_id}").status_code == 404


def test_memory_search_returns_score_breakdown(auth_client: TestClient):
    auth_client.post(f"{API}/memories", json={"content": "My sister Aditi lives in Bangalore."})
    auth_client.post(f"{API}/memories", json={"content": "I fixed the parser bug on Friday."})

    results = auth_client.post(
        f"{API}/memories/search", json={"query": "where does Aditi live", "limit": 2}
    ).json()
    assert results
    top = results[0]
    assert "Aditi" in top["memory"]["content"]
    assert set(top) >= {"score", "semantic", "recency", "importance", "keyword"}


def test_chat_turn_produces_both_messages_and_a_trace(auth_client: TestClient):
    auth_client.post(f"{API}/memories", json={"content": "I love trekking in the Sahyadris."})

    response = auth_client.post(
        f"{API}/chat",
        json={"message": "I'm feeling really low about the deadline.", "include_debug": True},
    )
    assert response.status_code == 200
    body = response.json()

    assert body["user_message"]["role"] == "user"
    assert body["twin_message"]["role"] == "twin"
    assert body["twin_message"]["content"]
    assert body["emotion"]["valence"] < 0

    debug = body["debug"]
    assert debug["provider"] == "mock"
    assert debug["live"] is False
    assert "## WHAT YOU REMEMBER" in debug["system_prompt"]
    assert debug["latency_ms"] >= 0


def test_conversation_continues_and_is_listed(auth_client: TestClient):
    first = auth_client.post(f"{API}/chat", json={"message": "Hey, how are we doing today?"}).json()
    conversation_id = first["conversation_id"]

    second = auth_client.post(
        f"{API}/chat", json={"message": "Right, and what about tomorrow?", "conversation_id": conversation_id}
    ).json()
    assert second["conversation_id"] == conversation_id

    messages = auth_client.get(f"{API}/chat/conversations/{conversation_id}/messages").json()
    assert messages["total"] == 4

    conversations = auth_client.get(f"{API}/chat/conversations").json()
    assert conversations["total"] == 1
    assert conversations["items"][0]["title"] != "New conversation"


def test_conversations_are_owner_scoped(client: TestClient):
    def register(email: str) -> str:
        response = client.post(
            f"{API}/auth/register",
            json={"email": email, "full_name": "X", "password": "password123"},
        )
        return response.json()["access_token"]

    owner = register("owner@example.com")
    intruder = register("intruder@example.com")

    conversation_id = client.post(
        f"{API}/chat", json={"message": "Private thoughts."}, headers={"Authorization": f"Bearer {owner}"}
    ).json()["conversation_id"]

    blocked = client.get(
        f"{API}/chat/conversations/{conversation_id}/messages",
        headers={"Authorization": f"Bearer {intruder}"},
    )
    assert blocked.status_code == 404


def test_dashboard_and_timeline(auth_client: TestClient):
    auth_client.post(f"{API}/chat", json={"message": "Honestly I'm thrilled about this project!"})

    dashboard = auth_client.get(f"{API}/insights/dashboard").json()
    assert dashboard["message_count"] >= 2
    assert 0.0 <= dashboard["twin_readiness"] <= 1.0
    assert len(dashboard["activity"]) == 31

    timeline = auth_client.get(f"{API}/insights/emotions").json()
    assert timeline["points"]
    assert timeline["summary"]["sample_size"] >= 1


def test_recommendations_are_generated_with_rationales(auth_client: TestClient):
    auth_client.post(f"{API}/chat", json={"message": "I feel completely overwhelmed and stressed."})

    recommendations = auth_client.get(f"{API}/insights/recommendations").json()
    assert recommendations
    assert all(item["rationale"] for item in recommendations)

    updated = auth_client.patch(
        f"{API}/insights/recommendations/{recommendations[0]['id']}", json={"status": "accepted"}
    )
    assert updated.json()["status"] == "accepted"


def test_memory_graph_shape(auth_client: TestClient):
    for text in (
        "I trek in the Sahyadris every monsoon.",
        "Trekking with friends is my favourite weekend plan.",
        "I am learning to play the guitar.",
    ):
        auth_client.post(f"{API}/memories", json={"content": text})

    graph = auth_client.get(f"{API}/insights/memory-graph").json()
    assert len(graph["nodes"]) == 3
    node_ids = {node["id"] for node in graph["nodes"]}
    assert all(edge["source"] in node_ids and edge["target"] in node_ids for edge in graph["edges"])


def test_validation_errors_use_the_shared_envelope(auth_client: TestClient):
    response = auth_client.post(f"{API}/memories", json={"content": "x"})
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
