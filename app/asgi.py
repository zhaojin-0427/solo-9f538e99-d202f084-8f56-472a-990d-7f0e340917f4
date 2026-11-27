import os

from app.main import create_app

app = create_app(os.environ.get("CURLING_DB", "curling.db"))
