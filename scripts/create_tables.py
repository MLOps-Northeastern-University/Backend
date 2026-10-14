from app import models  # noqa: F401  (loads the table descriptions)
from app.db import Base, engine

Base.metadata.create_all(engine)
print("Tables created.")
