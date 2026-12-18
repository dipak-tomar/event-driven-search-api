"""Outbox relay (Postgres -> Kafka) and consumer group (Kafka -> Celery).

    python -m app.pipeline relay
    python -m app.pipeline consume      # run several: partitions are shared by the group

Both deliver at least once. A crash between publishing and marking, or between
dispatching and committing the offset, repeats an event; the indexing task is
idempotent, so a repeat is harmless.
"""
import asyncio
import json
import sys

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.models import Outbox, create_schema


async def ensure_topic(partitions: int = 3) -> None:
    admin = AIOKafkaAdminClient(bootstrap_servers=settings().kafka_bootstrap)
    await admin.start()
    try:
        await admin.create_topics([NewTopic(settings().kafka_topic, num_partitions=partitions,
                                            replication_factor=1)])
    except TopicAlreadyExistsError:
        pass
    finally:
        await admin.close()


async def relay_once(sessions, producer, batch: int = 100) -> int:
    async with sessions() as db, db.begin():
        # skip_locked lets several relays run without publishing the same row together.
        rows = (await db.scalars(select(Outbox).where(Outbox.published.is_(False)).order_by(Outbox.id)
                                 .limit(batch).with_for_update(skip_locked=True))).all()
        for row in rows:
            await producer.send_and_wait(settings().kafka_topic,
                                         json.dumps({"document_id": row.document_id}).encode(),
                                         key=str(row.document_id).encode())
            row.published = True
    return len(rows)


async def relay() -> None:
    await ensure_topic()
    engine = create_async_engine(settings().postgres_url)
    await create_schema(engine)
    sessions = async_sessionmaker(engine)
    producer = AIOKafkaProducer(bootstrap_servers=settings().kafka_bootstrap, acks="all",
                                enable_idempotence=True)
    await producer.start()
    try:
        while True:
            if not await relay_once(sessions, producer):
                await asyncio.sleep(0.5)
    finally:
        await producer.stop()


async def consume(dispatch, group: str = "indexers", stop_after_idle_ms: int | None = None) -> int:
    consumer = AIOKafkaConsumer(settings().kafka_topic, bootstrap_servers=settings().kafka_bootstrap,
                                group_id=group, enable_auto_commit=False, auto_offset_reset="earliest")
    await consumer.start()
    handled = 0
    try:
        while True:
            batch = await consumer.getmany(timeout_ms=stop_after_idle_ms or 1000, max_records=100)
            if not batch:
                if stop_after_idle_ms is not None and consumer.assignment():
                    return handled
                continue
            for records in batch.values():
                for record in records:
                    dispatch(json.loads(record.value)["document_id"])
                    handled += 1
            await consumer.commit()  # only after every task is handed to the broker
    finally:
        await consumer.stop()


async def main(command: str) -> None:
    if command == "relay":
        await relay()
    else:
        from app.tasks import index_document

        await ensure_topic()
        await consume(index_document.delay)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"relay", "consume"}:
        sys.exit("usage: python -m app.pipeline relay|consume")
    asyncio.run(main(sys.argv[1]))
