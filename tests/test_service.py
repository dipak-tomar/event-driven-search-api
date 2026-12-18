import asyncio

from aiokafka import AIOKafkaProducer
from sqlalchemy import select, text, update
from starlette.concurrency import run_in_threadpool

from app import embeddings, pipeline, security
from app.api import app
from app.config import settings
from app.models import Chunk, User
from app.tasks import index_document
from tests.conftest import signed_in


def test_chunks_overlap_and_cover_the_text():
    pieces = embeddings.chunk(" ".join(str(i) for i in range(250)))
    assert len(pieces) == 3 and pieces[0].split()[-20:] == pieces[1].split()[:20]
    assert pieces[-1].split()[-1] == "249"


def test_passwords_are_salted_and_verified():
    first, second = security.hash_password("secret-pass"), security.hash_password("secret-pass")
    assert first != second and security.verify_password("secret-pass", first)
    assert not security.verify_password("wrong", first)


async def test_auth_is_required_and_emails_are_unique(client):
    assert (await client.get("/search", params={"q": "x"})).status_code == 401
    await signed_in(client, "a@example.com")
    again = await client.post("/users", json={"email": "A@example.com", "password": "correct-horse"})
    assert again.status_code == 409


async def publish_and_index() -> int:
    await pipeline.ensure_topic()
    producer = AIOKafkaProducer(bootstrap_servers=settings().kafka_bootstrap)
    await producer.start()
    try:
        await pipeline.relay_once(app.state.sessions, producer)
    finally:
        await producer.stop()
    received: list[int] = []
    await pipeline.consume(received.append, group=f"g-{settings().kafka_topic}", stop_after_idle_ms=2000)
    for document_id in received:
        await run_in_threadpool(index_document.run, document_id)
    return len(received)


async def test_document_flows_from_outbox_through_kafka_to_vector_search(client):
    alice, bob = await signed_in(client, "alice@example.com"), await signed_in(client, "bob@example.com")
    empty = (await client.get("/search", params={"q": "kafka consumer groups"}, headers=alice)).json()
    assert empty == {"cached": False, "results": []}

    for title, body in (("Kafka notes", "consumer groups share topic partitions"),
                        ("Cooking", "simmer the lentils with turmeric")):
        response = await client.post("/documents", json={"title": title, "body": body}, headers=alice)
        assert response.status_code == 202
    assert await publish_and_index() == 2
    assert await publish_and_index() == 0  # published rows are not sent again

    # Indexing bumped the version, so the empty cached answer is not served.
    found = (await client.get("/search", params={"q": "kafka consumer groups"}, headers=alice)).json()
    assert found["cached"] is False and found["results"][0]["title"] == "Kafka notes"
    cached = (await client.get("/search", params={"q": "kafka consumer groups"}, headers=alice)).json()
    assert cached["cached"] is True
    assert (await client.get("/search", params={"q": "kafka"}, headers=bob)).json()["results"] == []

    status = (await client.get("/documents/1", headers=alice)).json()
    assert status["status"] == "indexed"
    assert [e["event"] for e in status["events"]] == ["accepted", "indexed"]
    assert (await client.get("/documents/1", headers=bob)).status_code == 404


async def test_indexing_twice_does_not_duplicate_chunks(client):
    alice = await signed_in(client, "alice@example.com")
    await client.post("/documents", json={"title": "T", "body": "some words here"}, headers=alice)
    for _ in range(2):
        await run_in_threadpool(index_document.run, 1)
    async with app.state.sessions() as db:
        assert len((await db.scalars(select(Chunk))).all()) == 1


async def test_only_an_admin_can_delete(client):
    alice = await signed_in(client, "alice@example.com")
    await client.post("/documents", json={"title": "T", "body": "text"}, headers=alice)
    assert (await client.delete("/documents/1", headers=alice)).status_code == 403
    async with app.state.sessions() as db, db.begin():
        await db.execute(update(User).values(role="admin"))
    assert (await client.delete("/documents/1", headers=alice)).status_code == 204  # role is read live
    async with app.state.sessions() as db, db.begin():
        await db.execute(update(User).values(role="member"))
    assert (await client.delete("/documents/1", headers=alice)).status_code == 403


async def test_password_guessing_is_throttled_even_in_parallel(client):
    await signed_in(client, "victim@example.com")
    bad = {"username": "victim@example.com", "password": "wrong-password"}
    responses = await asyncio.gather(*(client.post("/token", data=bad) for _ in range(25)))
    codes = [r.status_code for r in responses]
    assert codes.count(401) == 10 and codes.count(429) == 15


async def test_a_correct_password_clears_the_count(client):
    await signed_in(client, "a@example.com")
    good = {"username": "a@example.com", "password": "correct-horse"}
    bad = {**good, "password": "wrong-password"}
    for _ in range(2):
        for _ in range(9):
            assert (await client.post("/token", data=bad)).status_code == 401
        assert (await client.post("/token", data=good)).status_code == 200


async def test_one_client_cannot_spray_many_accounts(client):
    codes = [(await client.post("/token", data={"username": f"u{i}@example.com", "password": "password1"})).status_code
             for i in range(31)]
    assert codes[:30] == [401] * 30 and codes[30] == 429


async def test_rate_limit_returns_retry_after(client):
    alice = await signed_in(client, "alice@example.com")
    responses = [await client.get("/documents/999", headers=alice) for _ in range(41)]
    assert responses[-1].status_code == 429 and int(responses[-1].headers["Retry-After"]) > 0


async def test_hnsw_index_exists(client):
    async with app.state.sessions() as db:
        definition = await db.scalar(text(
            "select indexdef from pg_indexes where indexname = 'chunks_embedding_hnsw'"))
    assert "hnsw" in definition and "vector_cosine_ops" in definition
