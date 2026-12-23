from sqlalchemy.engine import Engine


def test_database_fixture_probe(db_engine: Engine) -> None:
    assert db_engine is not None
