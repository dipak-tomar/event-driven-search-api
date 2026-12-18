"""Async FastAPI service.

    uvicorn app.api:app --port 8200
"""
import hashlib
import json
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from pymongo import AsyncMongoClient
from redis.asyncio import Redis
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from starlette.concurrency import run_in_threadpool

from app import embeddings, security
from app.config import settings
from app.models import Chunk, Document, Outbox, User, create_schema


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = create_async_engine(settings().postgres_url, pool_size=10)
    await create_schema(engine)
    app.state.sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.redis = Redis.from_url(settings().redis_url, decode_responses=True)
    app.state.mongo = AsyncMongoClient(settings().mongo_url)
    yield
    await app.state.redis.aclose()
    await app.state.mongo.close()
    await engine.dispose()


app = FastAPI(title="Event-driven search", lifespan=lifespan)


async def session(request: Request):
    async with request.app.state.sessions() as db:
        yield db


async def count_hit(redis: Redis, key: str, limit: int) -> int:
    """Fixed one-minute window. Raises 429 once the limit is passed, else returns what is left."""
    async with redis.pipeline() as pipe:
        count, _, ttl = await pipe.incr(key).expire(key, 60, nx=True).ttl(key).execute()
    if count > limit:
        raise HTTPException(429, "rate limit exceeded", {"Retry-After": str(max(ttl, 1))})
    return limit - count


async def limited_user(request: Request, response: Response,
                       user: dict = Depends(security.current_user)) -> dict:
    remaining = await count_hit(request.app.state.redis, f"rate:{user['id']}",
                                settings().rate_limit_per_minute)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    return user


def client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def require_admin(user: dict = Depends(security.current_user), db: AsyncSession = Depends(session)) -> dict:
    # Read the role now, not from the token, so revoking it takes effect immediately.
    account = await db.get(User, user["id"])
    if account is None or account.role != "admin":
        raise HTTPException(403, "admin only")
    return user


class Registration(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=254)
    password: str = Field(min_length=8, max_length=128)


class NewDocument(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=50_000)


@app.post("/users", status_code=201)
async def register(body: Registration, request: Request, db: AsyncSession = Depends(session)):
    await count_hit(request.app.state.redis, f"signup:{client_address(request)}",
                    settings().auth_attempts_per_minute)
    hashed = await run_in_threadpool(security.hash_password, body.password)  # scrypt blocks
    user = User(email=body.email.lower(), password_hash=hashed)
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as error:
        raise HTTPException(409, "email already registered") from error
    return {"id": user.id, "role": user.role}


@app.post("/token")
async def token(request: Request, form: OAuth2PasswordRequestForm = Depends(),
                db: AsyncSession = Depends(session)):
    email = form.username.lower()
    if len(email) > 254:
        raise HTTPException(401, "wrong email or password")
    redis: Redis = request.app.state.redis
    limits = settings()
    # Attempts are counted atomically before the password is checked, so parallel requests cannot
    # slip past a limit. The narrow limit is per client and account; the per-account one is much
    # higher, so that guessing from many addresses is capped without making lockout easy.
    pair = f"auth-pair:{client_address(request)}:{email}"
    await count_hit(redis, f"auth-ip:{client_address(request)}", limits.auth_ip_attempts_per_minute)
    await count_hit(redis, pair, limits.auth_attempts_per_minute)
    await count_hit(redis, f"auth-account:{email}", limits.auth_account_attempts_per_minute)
    user = await db.scalar(select(User).where(User.email == form.username.lower()))
    # Hash even when the account does not exist, so timing does not reveal which emails are registered.
    stored = user.password_hash if user else security.DUMMY_HASH
    matches = await run_in_threadpool(security.verify_password, form.password, stored)
    if user is None or not matches:
        raise HTTPException(401, "wrong email or password")
    await redis.delete(pair)  # a correct password clears this client's count for the account
    return {"access_token": security.create_token(user.id, user.role), "token_type": "bearer"}


@app.post("/documents", status_code=202)
async def create_document(body: NewDocument, request: Request, user: dict = Depends(limited_user),
                          db: AsyncSession = Depends(session)):
    document = Document(owner_id=user["id"], title=body.title, body=body.body)
    db.add(document)
    await db.flush()
    db.add(Outbox(document_id=document.id))  # same transaction: no row without its event
    await db.commit()
    await request.app.state.mongo[settings().mongo_db].events.insert_one(
        {"document_id": document.id, "event": "accepted"})
    return {"id": document.id, "status": document.status}


async def owned(document_id: int, user: dict, db: AsyncSession) -> Document:
    document = await db.get(Document, document_id)
    if document is None or (document.owner_id != user["id"] and user["role"] != "admin"):
        raise HTTPException(404, "no such document")
    return document


@app.get("/documents/{document_id}")
async def read_document(document_id: int, request: Request, user: dict = Depends(limited_user),
                        db: AsyncSession = Depends(session)):
    document = await owned(document_id, user, db)
    cursor = request.app.state.mongo[settings().mongo_db].events.find(
        {"document_id": document_id}, {"_id": 0, "document_id": 0}).sort("_id")
    return {"id": document.id, "title": document.title, "status": document.status,
            "events": [event async for event in cursor]}


@app.get("/search")
async def search(q: str, request: Request, limit: int = 5, user: dict = Depends(limited_user),
                 db: AsyncSession = Depends(session)):
    limit = max(1, min(limit, 20))
    redis: Redis = request.app.state.redis
    # The worker bumps the owner's version after indexing, so old entries stop being read.
    version = await redis.get(f"version:{user['id']}") or "0"
    key = f"search:{user['id']}:{version}:{limit}:{hashlib.sha256(q.encode()).hexdigest()}"
    if cached := await redis.get(key):
        return {"cached": True, "results": json.loads(cached)}
    vector = (await run_in_threadpool(embeddings.embed, [q]))[0]
    distance = Chunk.embedding.cosine_distance(vector)
    # Keep scanning the HNSW graph when the owner filter discards candidates (pgvector 0.8+).
    await db.execute(text("set local hnsw.iterative_scan = strict_order"))
    rows = await db.execute(
        select(Document.id, Document.title, Chunk.content, distance.label("distance"))
        .join(Chunk, Chunk.document_id == Document.id)
        .where(Document.owner_id == user["id"])
        .order_by(distance).limit(limit))
    results = [{"document_id": r.id, "title": r.title, "snippet": r.content[:200],
                "score": round(1 - r.distance, 4)} for r in rows]
    await redis.set(key, json.dumps(results), ex=300)
    return {"cached": False, "results": results}


@app.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: int, request: Request, _: dict = Depends(require_admin),
                          db: AsyncSession = Depends(session)):
    document = await db.get(Document, document_id)
    if document is None:
        raise HTTPException(404, "no such document")
    owner = document.owner_id
    await db.delete(document)
    await db.commit()
    await request.app.state.redis.incr(f"version:{owner}")
