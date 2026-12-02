"""Builder-stage script: take a pretrained toxicity model, export it to ONNX,
quantize it to INT8, and measure what each step buys (size, latency, agreement).

No training here: the point of this lab is how the model gets packaged and served.
"""
import json
import os
import shutil
import time

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_MODEL = os.getenv("BASE_MODEL", "s-nlp/roberta_toxicity_classifier")  # RoBERTa-base, 125M params
OUT = os.getenv("MODEL_DIR", "/artifacts")
MAX_LEN = 128

SAMPLES = [
    "Thanks for sharing this, it was really helpful.",
    "I disagree with your argument, but I appreciate the discussion.",
    "You are a complete idiot and nobody wants you here.",
    "Shut up, you worthless moron.",
    "The meeting is moved to 3pm tomorrow.",
    "What a stupid, pathetic take. Go away.",
    "Great article, learned a lot from the examples.",
    "Nobody cares about your garbage opinion, loser.",
]


class LogitsOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def p50_ms(fn, n=60):
    for _ in range(5):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
    return round(float(np.percentile(t, 50)), 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    hf = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL).eval()
    labels = [hf.config.id2label[i] for i in range(hf.config.num_labels)]
    toxic_idx = next(i for i, l in enumerate(labels) if "toxic" in l.lower() and "non" not in l.lower())

    fp32, int8 = os.path.join(OUT, "model_fp32.onnx"), os.path.join(OUT, "model_int8.onnx")
    dummy = tok(["hello world"] * 2, return_tensors="pt", padding=True)
    torch.onnx.export(
        LogitsOnly(hf).eval(), (dummy["input_ids"], dummy["attention_mask"]), fp32,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=14)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    tok.save_pretrained("/tmp/tok")          # writes tokenizer.json, which the runtime image reads
    shutil.copy("/tmp/tok/tokenizer.json", os.path.join(OUT, "tokenizer.json"))

    # ---- measure what each step buys ----
    enc = tok(SAMPLES, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    one = tok(SAMPLES[2], truncation=True, max_length=MAX_LEN, return_tensors="pt")
    ids, mask = enc["input_ids"].numpy(), enc["attention_mask"].numpy()
    ids1, mask1 = one["input_ids"].numpy(), one["attention_mask"].numpy()

    sessions = {n: ort.InferenceSession(p, providers=["CPUExecutionProvider"])
                for n, p in (("ONNX fp32", fp32), ("ONNX INT8", int8))}
    runs = {"PyTorch fp32": lambda i, m: hf(input_ids=torch.from_numpy(i),
                                            attention_mask=torch.from_numpy(m)).logits.detach().numpy()}
    for n, s in sessions.items():
        runs[n] = lambda i, m, s=s: s.run(None, {"input_ids": i, "attention_mask": m})[0]

    pt_bytes = sum(p.numel() * 4 for p in hf.parameters())
    sizes = {"PyTorch fp32": pt_bytes, "ONNX fp32": os.path.getsize(fp32), "ONNX INT8": os.path.getsize(int8)}
    ref = None
    report = {"base_model": BASE_MODEL, "labels": labels, "toxic_index": toxic_idx, "variants": {}}
    for name, fn in runs.items():
        with torch.inference_mode():
            prob = softmax(fn(ids, mask))[:, toxic_idx]
            lat = p50_ms(lambda: fn(ids1, mask1))
        ref = prob if ref is None else ref
        report["variants"][name] = {
            "size_mb": round(sizes[name] / 1e6, 1), "latency_p50_ms": lat,
            "same_decisions_as_pytorch": f"{int(((prob >= .5) == (ref >= .5)).sum())}/{len(SAMPLES)}",
            "max_prob_drift": round(float(np.abs(prob - ref).max()), 4)}
        print(name, report["variants"][name])

    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump({"max_len": MAX_LEN, "threshold": 0.5, "toxic_index": toxic_idx, "labels": labels}, f)
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
