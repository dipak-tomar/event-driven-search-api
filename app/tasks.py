"""Celery task that indexes a document. Safe to run more than once.

    celery -A app.tasks worker --loglevel=info --pool=solo
"""
from functools import lru_cache

from celery import Celery
from pymongo import MongoClient
from redis import Redis
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import Session

from app import embeddings
from app.config import settings
from app.models import Chunk, Document

celery = Celery("search", broker=settings().broker_url)
celery.conf.update(task_acks_late=True, task_reject_on_worker_lost=True, worker_prefetch_multiplier=1)


@lru_cache
def clients():
    return (create_engine(settings().sync_postgres_url, pool_pre_ping=True),
            MongoClient(settings().mongo_url), Redis.from_url(settings().redis_url))


@celery.task(name="index_document", autoretry_for=(Exception,), retry_backoff=True, max_retries=5)
def index_document(document_id: int) -> int:
    engine, mongo, redis = clients()
    with Session(engine) as db, db.begin():
        # Row lock: two deliveries of the same event index one after the other.
        document = db.get(Document, document_id, with_for_update=True)
        if document is None:
            return 0
        pieces = embeddings.chunk(f"{document.title}. {document.body}")
        vectors = embeddings.embed(pieces)
        db.execute(delete(Chunk).where(Chunk.document_id == document_id))
        db.add_all(Chunk(document_id=document_id, position=i, content=c, embedding=v)
                   for i, (c, v) in enumerate(zip(pieces, vectors)))
        document.status = "indexed"
        owner = document.owner_id
    redis.incr(f"version:{owner}")
    mongo[settings().mongo_db].events.insert_one(
        {"document_id": document_id, "event": "indexed", "chunks": len(pieces)})
    return len(pieces)
