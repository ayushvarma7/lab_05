"""Toxicity moderation API. Runs on ONNX Runtime only: no PyTorch in this image.

  GET  /health      liveness (used by the Docker HEALTHCHECK)
  GET  /model/info  size / latency report produced at build time
  GET  /            small web page
  POST /predict     {"text": "..."} -> toxicity score and flagged yes/no
"""
import json
import os
import time

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, render_template, request
from tokenizers import Tokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "/artifacts")
VARIANT = os.getenv("VARIANT", "int8")      # int8 | fp32  (set with docker run -e VARIANT=fp32)

app = Flask(__name__)
meta = json.load(open(os.path.join(MODEL_DIR, "meta.json")))
tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
tokenizer.enable_truncation(max_length=meta["max_len"])
session = ort.InferenceSession(os.path.join(MODEL_DIR, f"model_{VARIANT}.onnx"),
                               providers=["CPUExecutionProvider"])


def toxicity(text):
    enc = tokenizer.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.ones_like(ids)
    logits = session.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    e = np.exp(logits - logits.max())
    return float((e / e.sum())[meta["toxic_index"]])


@app.route("/health")
def health():
    return jsonify({"status": "ok", "variant": VARIANT})


@app.route("/model/info")
def model_info():
    return jsonify({"serving": VARIANT, **json.load(open(os.path.join(MODEL_DIR, "report.json")))})


@app.route("/")
def home():
    return render_template("index.html", variant=VARIANT)


@app.route("/predict", methods=["POST"])
def predict():
    text = (request.get_json(silent=True) or {}).get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "send JSON like {\"text\": \"your comment\"}"}), 400
    start = time.perf_counter()
    p = toxicity(text)
    return jsonify({"toxicity": round(p, 4), "flagged": p >= meta["threshold"],
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1), "variant": VARIANT})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
