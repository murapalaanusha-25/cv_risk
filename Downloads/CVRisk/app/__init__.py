from flask import Flask
from pymongo import MongoClient

def create_app():
    app = Flask(__name__)
    app.secret_key = "super-secret-key"

    client = MongoClient("mongodb://localhost:27017/")
    app.db = client["cvrisk_db"]

    from .app import main
    app.register_blueprint(main)

    return app