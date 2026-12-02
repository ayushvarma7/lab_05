# Docker Lab: A Toxicity Moderation API in a Small, Multi-Stage Docker Image

This lab packages a machine learning model as a **Docker image** and runs it with **Docker Compose**. The model is a pretrained **RoBERTa toxicity classifier**. A heavy **builder stage** (PyTorch) exports it to **ONNX** and shrinks it with **INT8 quantization**. A light **runtime stage** (ONNX Runtime only, no PyTorch) is the image that ships. The container runs as a non-root user, has a health check, and is configured with environment variables.

**Author:** Ayush Varma ([@ayushvarma7](https://github.com/ayushvarma7))
**Repository:** [github.com/ayushvarma7/lab_05](https://github.com/ayushvarma7/lab_05)

Based on [Docker Labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Docker_Labs) from Prof. Ramin Mohammadi's MLOps course.

This lab is about **Docker**, not about training. The model is pretrained; the work is in how it is packaged, shrunk, and served.

---

## 1. What this project does

```mermaid
flowchart LR
    subgraph B[Stage 1: builder  - 3.28 GB, thrown away]
        A[requirements-build.txt<br/>PyTorch + transformers] --> E[src/export_model.py<br/>download model, export ONNX,<br/>quantize INT8, measure]
    end
    E -->|COPY --from=builder /artifacts| R
    subgraph R[Stage 2: runtime  - 1.63 GB, shipped]
        S[requirements-serve.txt<br/>onnxruntime + tokenizers + Flask] --> M[src/main.py<br/>gunicorn :8000]
    end
    R --> C[docker compose up<br/>healthcheck + env vars]
    C --> U[Browser / curl]
```

**Build time (stage 1):** `export_model.py` downloads `s-nlp/roberta_toxicity_classifier`, exports it to ONNX (`model_fp32.onnx`), quantizes it to 8-bit integers (`model_int8.onnx`), saves the tokenizer, and measures size, latency, and agreement for PyTorch vs ONNX vs INT8. The results go into `report.json`.

**Run time (stage 2):** the final image copies only those artifacts. It has no PyTorch and no `transformers`. Flask and gunicorn serve `/predict`; the page at `/` shows the build-time measurements.

| File | What it does |
|---|---|
| `dockerfile` | Two stages: `builder` (heavy tools, runs the export) and `runtime` (light image that ships) |
| `docker-compose.yml` | One service: port mapping, `VARIANT` environment variable, health check |
| `requirements-build.txt` | Builder-only dependencies (PyTorch, transformers, ONNX tools) |
| `requirements-serve.txt` | Runtime dependencies (onnxruntime, tokenizers, Flask, gunicorn) |
| `src/export_model.py` | Export to ONNX, INT8 quantization, size/latency/agreement report |
| `src/main.py` | Flask API: `/predict`, `/health`, `/model/info`, web page |
| `src/templates/index.html` | Web page with the test box and the benchmark table |
| `.dockerignore` | Keeps `images/`, `README.md`, and `.onnx` files out of the build context |

### Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/` | Web page: type a comment, see the score and the variant table |
| POST | `/predict` | `{"text": "..."}` returns `toxicity` (0 to 1), `flagged`, `latency_ms`, `variant` (400 for empty or missing text) |
| GET | `/health` | `{"status": "ok", "variant": "int8"}`, used by the Docker health check |
| GET | `/model/info` | The build-time report: size, latency, and agreement for each variant |

---

## 2. Base lab vs. my version

The base lab has two parts: **Lab 1** (a script that trains a Random Forest on Iris inside a container) and **Lab 2** (a Keras Iris model with a Flask page, a multi-stage Dockerfile, and a compose file). I merged them into **one project** with one Dockerfile.

| Area | Base lab | My version |
|---|---|---|
| Project | Two labs (Iris Random Forest script, Iris Keras web app) | **One project**: a toxicity moderation API |
| Model | Trained from scratch on Iris (150 rows) | **Pretrained RoBERTa** toxicity classifier (125M parameters) |
| Model format | `.pkl` / `.keras` | **ONNX fp32** and **ONNX INT8** (4x smaller) |
| Runtime library | scikit-learn / TensorFlow in the final image | **ONNX Runtime only**; no PyTorch or TensorFlow in the final image |
| Dockerfile | Lab 2: training stage plus serving stage, both on full `python:3.10` | **Builder stage thrown away**, runtime on `python:3.10-slim` |
| Image size | not measured | Builder **3.28 GB**, shipped image **1.63 GB** (see section 4) |
| Layer caching | `COPY src/ .` before `pip install` | Requirements copied and installed **before** the code |
| User | root | **Non-root** `appuser` |
| Health check | none | `HEALTHCHECK` in the Dockerfile and in compose |
| Server | Flask development server (`debug=True`) | **gunicorn**, 2 workers |
| Port | `EXPOSE 80`, but the app listened on **4000** | `EXPOSE 8000`, and the app listens on 8000 |
| Compose | `python:3.10-slim` plus `pip install` on every start | Builds the image once; configured with `VARIANT` |
| Configuration | hard-coded | `VARIANT=int8` or `fp32` through an environment variable |
| Inputs | Lab 2 fed unscaled values to a model trained on scaled data | One text field, validated; 400 on bad input |
| Measurement | none | Size, latency, and agreement for PyTorch vs ONNX vs INT8, saved at build time |

---

## 3. Changes I made

### Change 1: A pretrained toxicity model served from ONNX

**Original behavior:** the labs train a small model on Iris when the container builds or starts.

**New behavior:** the build downloads a pretrained model once and converts it. At run time the container only loads two small files and a tokenizer. There is no training anywhere in this project.

I first tried `martin-ha/toxic-comment-model`, but it gave scores near 0 for obvious insults ("You are a complete idiot" scored 0.003), in PyTorch as well as in ONNX, so the export was not the cause. I switched to `s-nlp/roberta_toxicity_classifier`, which scores the same insult at 0.9996.

### Change 2: ONNX export and INT8 quantization

| Variant | File size | Latency p50 (batch of 1) | Same decision as PyTorch |
|---|---|---|---|
| PyTorch fp32 | 498.6 MB | 129.4 ms | (reference) |
| ONNX fp32 | 498.9 MB | 13.6 ms | 8 / 8 |
| **ONNX INT8** (served by default) | **125.5 MB** | **6.2 ms** | **8 / 8** |

INT8 stores each weight in 8 bits instead of 32, so the model file is about 4x smaller, and the integer math is faster on a CPU. ONNX Runtime alone is about 10x faster than PyTorch here, and INT8 is about 21x faster than PyTorch. These numbers come from `report.json`, measured inside the container on my machine with 60 timed runs after a warm-up. They show the size and speed gain, not the accuracy cost: the check uses only 8 hand-written sentences (see section 6).

### Change 3: Multi-stage build that leaves PyTorch behind

PyTorch and `transformers` are only needed to convert the model. The `builder` stage installs them and runs the export. The `runtime` stage starts from a clean `python:3.10-slim`, installs four small packages, and copies only `/artifacts` from the builder with `COPY --from=builder`. Everything else is discarded.

| Image | Size | Contains |
|---|---|---|
| `toxicity-builder:v1` (stage 1) | 3.28 GB | PyTorch, transformers, ONNX tools, the model |
| **`toxicity-api:v1`** (shipped) | **1.63 GB** | onnxruntime, tokenizers, Flask, gunicorn, the ONNX files |

About 625 MB of the shipped image is the two ONNX files (fp32 499 MB and INT8 126 MB). I ship both so `VARIANT` can switch between them. Shipping only INT8 would shrink the image to about 1.1 GB.

### Change 4: Production habits in the container

| Habit | How |
|---|---|
| Fast rebuilds | `requirements-*.txt` are copied and installed before the code, so editing `main.py` does not reinstall packages |
| Non-root | `useradd appuser` and `USER appuser` |
| Health check | `HEALTHCHECK` calls `/health`; `docker ps` shows `(healthy)` |
| Real server | gunicorn with 2 workers instead of the Flask debug server |
| Config without rebuilding | `-e VARIANT=fp32` switches the model; compose reads `VARIANT` from the shell |
| Small build context | `.dockerignore` excludes images, the README, and `.onnx` files |
| Correct port | The base lab exposed port 80 while the app listened on 4000, so a mapped port could not work; here both are 8000 |

---

## 4. Setup from scratch

**Requirements:** Docker Desktop or OrbStack, running. About 3.5 GB of free disk space for the builder, and a network connection for the first build (the model is about 500 MB).

```bash
git clone https://github.com/ayushvarma7/lab_05.git
cd lab_05
```

Build and start (first build takes a few minutes: it installs PyTorch and downloads the model; later builds use the cache):

```bash
docker compose up --build -d
```

Check that the container is healthy (it takes about 10 seconds after start):

```bash
docker compose ps
```

Open <http://localhost:8000>, or call the API:

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"text": "You are a complete idiot and nobody wants you here."}'
```

Stop and remove the container:

```bash
docker compose down
```

### Without compose

```bash
docker build -t toxicity-api:v1 .
docker run -d --name toxicity_api -p 8000:8000 toxicity-api:v1
```

Serve the larger fp32 model instead of INT8:

```bash
docker run -d --name toxicity_api -p 8000:8000 -e VARIANT=fp32 toxicity-api:v1
```

Build only the builder stage to look at it, or to compare sizes:

```bash
docker build --target builder -t toxicity-builder:v1 .
docker images | grep toxicity
```

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `VARIANT` | `int8` | `int8` or `fp32`: which ONNX model the server loads |
| `MODEL_DIR` | `/artifacts` | Where the model files are inside the container |
| `BASE_MODEL` | `s-nlp/roberta_toxicity_classifier` | Build argument: which Hugging Face model the builder exports (`docker build --build-arg BASE_MODEL=...`) |

---

## 5. A successful run

`docker compose ps` after start:

```text
NAME           IMAGE             STATUS
toxicity_api   toxicity-api:v1   Up 12 seconds (healthy)
```

`/predict` on four comments (INT8):

| Comment | `toxicity` | `flagged` |
|---|---|---|
| "Thanks for sharing this, it was really helpful." | 0.0000 | false |
| "I disagree with you, but fair point." | 0.0000 | false |
| "You are a complete idiot and nobody wants you here." | 0.9996 | true |
| "Shut up, you worthless moron." | 0.9995 | true |

A bad request returns **400**: `{"error": "send JSON like {\"text\": \"your comment\"}"}`. The container runs as `appuser`, and `pip list` inside it shows onnxruntime 1.18.1, tokenizers 0.19.1, Flask 3.0.3, gunicorn 22.0.0, with no `torch`.

**A flagged comment:**

![Flagged comment](images/ui_toxic.png)

**A friendly comment:**

![Friendly comment](images/ui_friendly.png)

The table at the bottom of the page is `/model/info`, measured when the image was built.

---

## 6. Limitations

* **The accuracy check is tiny.** "Same decision as PyTorch: 8/8" uses 8 hand-written sentences. It shows the export and quantization did not break the model, but it is not an accuracy evaluation. The model's real accuracy on a labelled dataset was not measured.
* **Latency is for a batch of one** on one machine (Apple silicon, Docker through OrbStack). The relative gap between PyTorch, ONNX, and INT8 is the useful part, not the absolute milliseconds.
* **The shipped image is 1.63 GB** because it holds both ONNX files; see Change 3.
* **The model is an English-only, general toxicity classifier.** Toxicity models are known to over-flag text that merely mentions identity groups, and I did not test for that.
* **Each gunicorn worker loads its own copy of the model**, so memory use is about twice one copy.

---

## 7. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `failed to connect to the docker API ... docker.sock` | The Docker daemon is not running. Start Docker Desktop or OrbStack (`open -a OrbStack`) and retry. |
| `port is already allocated` on 8000 | Another container or program uses port 8000. Stop it, or change the left side of `"8000:8000"` in `docker-compose.yml`. |
| `container name "/toxicity_api" is already in use` | An old container with that name exists. Run `docker rm -f toxicity_api`. |
| First build is slow or fails while downloading | The builder installs PyTorch and downloads about 500 MB from Hugging Face. Check your network and re-run; layers that finished are cached. |
| `docker compose ps` shows `(health: starting)` | Normal for the first ~10 seconds while the model loads. |
| Want a different model | Rebuild with `--build-arg BASE_MODEL=<hf-model>`. It must be a text classifier with a label whose name contains "toxic" (and not "non"). |
