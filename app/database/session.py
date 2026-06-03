from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def _engine_url() -> str:
    return get_settings().database_url


engine = create_engine(_engine_url(), pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def create_db_and_tables() -> None:
    from app.database import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_existing_tables_have_new_columns()


def _ensure_existing_tables_have_new_columns() -> None:
    """Small MVP compatibility shim until Alembic is added."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            existing_columns = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing_columns:
                    continue
                column_type = column.type.compile(engine.dialect)
                nullable = "" if column.nullable else " NOT NULL"
                default = _sql_default_for(column_type, nullable)
                connection.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {column_type}{default}"))


def _sql_default_for(column_type: str, nullable_clause: str) -> str:
    if not nullable_clause:
        return ""
    lowered = column_type.lower()
    if "int" in lowered:
        return " NOT NULL DEFAULT 0"
    if "float" in lowered or "real" in lowered or "double" in lowered:
        return " NOT NULL DEFAULT 0"
    if "bool" in lowered:
        return " NOT NULL DEFAULT 0"
    if "json" in lowered:
        return " NOT NULL DEFAULT '{}'"
    return " NOT NULL DEFAULT ''"


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
