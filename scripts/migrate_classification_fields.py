from sqlalchemy import inspect, text

from app.storage.database import engine


NEW_COLUMNS = {
    "attack_type": "VARCHAR(100)",
    "classification_source": "VARCHAR(50)",
    "severity_level": "VARCHAR(20)",
    "explanation": "TEXT"
}


def migrate():
    inspector = inspect(engine)

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("detections")
    }

    with engine.begin() as connection:
        for column_name, column_type in NEW_COLUMNS.items():

            if column_name not in existing_columns:
                connection.execute(
                    text(
                        f"ALTER TABLE detections "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
                )

                print(f"Added column: {column_name}")

            else:
                print(f"Already exists: {column_name}")

    print("\nDatabase migration completed.")


if __name__ == "__main__":
    migrate()