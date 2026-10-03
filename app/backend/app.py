from flask import Flask
from flask_socketio import SocketIO


# Website
app = Flask(__name__)
socketio = SocketIO(app, async_mode='eventlet', cors_allowed_origins="*")

@app.route("/ping")
def ping():
    return {"status": "ok"}