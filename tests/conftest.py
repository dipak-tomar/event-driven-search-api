"""Integration tests against the services in docker-compose.yml. They use their own
database, Redis index, Mongo database and Kafka topic, and empty them."""
import os
import uuid

os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret")
os.environ["EMBEDDER"] = "hash"
os.environ["POSTGRES_URL"] = os.getenv("TEST_POSTGRES_URL",
                                       "postgresql+asyncpg://postgres:postgres@127.0.0.1:5441/search_test")
os.environ["REDIS_URL"] = os.getenv("TEST_REDIS_URL", "redis://127.0.0.1:6391/14")
os.environ["BROKER_URL"] = os.getenv("TEST_BROKER_URL", "redis://127.0.0.1:6391/15")
os.environ["MONGO_DB"] = "search_test"
os.environ["KAFKA_TOPIC"] = f"test-{uuid.uuid4().hex[:8]}"
os.environ["RATE_LIMIT_PER_MINUTE"] = "40"

import pytest  # noqa: E402
from asgi_lifespan import LifespanManager  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.api import app  # noqa: E402


@pytest.fixture
async def client():
    async with LifespanManager(app):
        async with app.state.sessions() as db, db.begin():
            await db.execute(text("truncate chunks, outbox, documents, users restart identity cascade"))
        await app.state.redis.flushdb()
        await app.state.mongo["search_test"].events.delete_many({})
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield http


async def signed_in(client, email: str) -> dict:
    await client.post("/users", json={"email": email, "password": "correct-horse"})
    token = (await client.post("/token", data={"username": email, "password": "correct-horse"})).json()
    return {"Authorization": f"Bearer {token['access_token']}"}
