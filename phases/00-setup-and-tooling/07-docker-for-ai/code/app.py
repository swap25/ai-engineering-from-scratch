from flask import Flask, jsonify

app = Flask(__name__)


@app.get("/")
def root():
    return jsonify(message="AI dev container API", status="ok")


@app.get("/api/health")
def health():
    return jsonify(status="healthy")
