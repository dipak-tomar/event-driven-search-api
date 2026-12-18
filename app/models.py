"""SQLAlchemy 2.0 models. Chunk embeddings are indexed with pgvector HNSW."""
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, String, Text, func, text
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DIMENSIONS = 384  # BAAI/bge-small-en-v1.5


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(20), default="member")


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="queued")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Outbox(Base):
    """Events written in the same transaction as the row they describe."""

    __tablename__ = "outbox"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int]
    published: Mapped[bool] = mapped_column(default=False)

    __table_args__ = (Index("outbox_unpublished", "id", postgresql_where=text("not published")),)


class Chunk(Base):
    __tablename__ = "chunks"

    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(DIMENSIONS))

    __table_args__ = (
        Index("chunks_embedding_hnsw", "embedding", postgresql_using="hnsw",
              postgresql_with={"m": 16, "ef_construction": 64},
              postgresql_ops={"embedding": "vector_cosine_ops"}),
    )


async def create_schema(engine: AsyncEngine) -> None:
    """Called by every process that needs the tables, so start-up order does not matter."""
    async with engine.begin() as conn:
        await conn.execute(text("select pg_advisory_xact_lock(424242)"))  # one creator at a time
        await conn.execute(text("create extension if not exists vector"))
        await conn.run_sync(Base.metadata.create_all)
