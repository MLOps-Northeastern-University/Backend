"""Delete ALL tables and data, then create them again. Laptop only."""
from app import models  # noqa: F401  (loads the table descriptions)
from app.db import Base, engine

Base.metadata.drop_all(engine)
Base.metadata.create_all(engine)
print("All tables deleted and created again.")
