# Event-driven search API

A personal demo backend: documents are accepted over an **async FastAPI** API, indexed in the
background through **Kafka** and **Celery**, and searched with a **pgvector HNSW** index.

Python, FastAPI, Pydantic, SQLAlchemy 2.0 (async), Postgres + pgvector, MongoDB, Redis, Apache
Kafka, Celery, OAuth2 password flow with JWT and roles, pytest, Docker Compose. Not a production
system; it has not been load tested.

```
POST /documents ─► Postgres: document + outbox row (one transaction)
                                   │
        relay ── publishes ─► Kafka topic (3 partitions) ─► consumer group ─► Celery (Redis broker)
                                                                                  │
          chunk + embed (fastembed, bge-small) ─► pgvector (HNSW, cosine) ◄───────┘
GET /search ─► Redis cache (per-user version key) ─► vector query filtered to the owner
GET /documents/{id} ─► status from Postgres, processing history from MongoDB
```

## Design notes

- **Outbox**: the event row commits with the document, so a Kafka outage delays indexing instead of
  losing it. The relay claims rows with `FOR UPDATE SKIP LOCKED`.
- **At-least-once delivery**: offsets are committed after tasks are handed to the broker. The task
  locks the document row and replaces its chunks, so repeats are harmless.
- **Async where it matters**: database, Redis and Mongo calls are awaited; scrypt hashing and query
  embedding are CPU-bound and run in a thread pool so they do not block the event loop.
- **Filtered HNSW**: `hnsw.iterative_scan` keeps scanning when the owner filter drops candidates.
- **Auth**: scrypt password hashes, one-hour JWTs; members see only their own documents, deleting
  needs the `admin` role, read from the database
  on each call. Login attempts are counted before the password
  check, per client and account, per client, and (much higher) per account; sign-ups per address. Behind
  a proxy you would need to configure the real client address.
- **Limits**: fixed window per user in Redis, `429` with `Retry-After`.

## Run it

Needs Python 3.11 and Docker.

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
docker compose up -d --wait
export JWT_SECRET=$(openssl rand -hex 24)

.venv/bin/uvicorn app.api:app --port 8200                        # terminal 1
.venv/bin/python -m app.pipeline relay                           # terminal 2
.venv/bin/python -m app.pipeline consume                         # terminal 3
.venv/bin/celery -A app.tasks worker --loglevel=info --pool=solo # terminal 4
```

Interactive docs are at `http://localhost:8200/docs`. The first indexing run downloads the
embedding model.

## Tests

```bash
docker compose up -d --wait && .venv/bin/python -m pytest
```

The 11 tests run against the real Postgres, Redis, MongoDB and Kafka containers. They cover auth,
the outbox to Kafka to search flow, cache invalidation, owner isolation, idempotent indexing, the
admin-only delete, login throttling, rate limiting and the HNSW index. They use the offline `hash` embedder and call
the Celery task function directly; the worker process itself was checked by hand.

## Not covered

The per-account login limit is a trade-off: someone sending 100 attempts a minute at one address can
delay its owner. A real deployment would add a CAPTCHA or device trust instead of a hard `429`.
No schema migrations (tables are created at start-up), no dead-letter topic, no token revocation,
and Redis, MongoDB and Kafka run without authentication on localhost only.
