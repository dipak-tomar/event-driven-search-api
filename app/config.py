from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    jwt_secret: str = Field(min_length=32)  # required: there is no default secret
    postgres_url: str = "postgresql+asyncpg://postgres:postgres@127.0.0.1:5441/search"
    mongo_url: str = "mongodb://127.0.0.1:27018"
    mongo_db: str = "search"
    redis_url: str = "redis://127.0.0.1:6391/0"
    broker_url: str = "redis://127.0.0.1:6391/1"
    kafka_bootstrap: str = "127.0.0.1:9092"
    kafka_topic: str = "documents.created"
    embedder: str = "fastembed"  # or "hash" for tests and offline use
    rate_limit_per_minute: int = 60
    auth_attempts_per_minute: int = 10  # one client guessing one account
    auth_ip_attempts_per_minute: int = 30  # one client, any account: also caps scrypt work
    auth_account_attempts_per_minute: int = 100  # one account, any client

    @property
    def sync_postgres_url(self) -> str:
        return self.postgres_url.replace("+asyncpg", "+psycopg")


@lru_cache
def settings() -> Settings:
    return Settings()
