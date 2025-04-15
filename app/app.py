import eventlet
eventlet.monkey_patch()

from flask import Flask, render_template
from flask_socketio import SocketIO


# Website
app = Flask(__name__)
socketio = SocketIO(app, async_mode='eventlet')

@app.route("/")
def home():
    return render_template("index.html")