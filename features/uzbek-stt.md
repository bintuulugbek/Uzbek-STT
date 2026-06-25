# Spec: Uzbek Speech-to-Text Service

**Status:** Draft for review · **Author:** Bahor · **Date:** 2026-06-23
**Type:** Greenfield portfolio project — deployable Uzbek STT service with public API + demo UI + benchmark.

> **Originality note.** This project's *code is written from scratch.* It follows senior structural
> patterns that are standard FastAPI craft (app factory, Protocol-based provider seam, problem+json
> errors, single-source settings, layered `core/routers/schemas/services`). Those patterns are
> industry conventions — not anyone's property. No code is copied from any other repository.

---

## 1. Why this exists (the one-paragraph pitch)

A deployed, evaluable Uzbek speech-to-text **service** — not a notebook, not a model dump. What a
reviewer opens is a **live URL** with documented API endpoints (`/docs`), a working demo, and an
honest benchmark. The model is a *component*; the **production engineering is the point.** Built
under a hard constraint — **$0: no paid server, no paid API** — on an underserved language.

**The 60-second proof:** open the URL → click a preloaded Uzbek example → see a transcript **and a
real WER** against known ground truth.

---

## 2. Goals / Non-goals

### Goals
- A **real REST API** (FastAPI) with OpenAPI docs, deployed to a public URL, fully free.
- A **demo UI** (Gradio, mounted on the same app) anyone can use without setup.
- An **honest benchmark**: 3 engines on FLEURS uz_uz, WER/CER + error analysis, **re-measured by us**.
- **Clean, defensible architecture**: a Protocol-based engine seam reused by both API and benchmark;
  dependency rule respected (services/engines never import FastAPI).
- Docs that let a reviewer evaluate by reading.

### Non-goals (v1)
- **No auth / login** — deliberate (§7.4).
- **No long-audio chunking** — v1 caps at ~30s; long-audio is the **v2 milestone**.
- **No training** — deploy verified off-the-shelf Uzbek models.
- **No GPU** — must run on free HF Spaces CPU (16 GB).
- **No DB / Celery / WebSocket** — the service is **stateless**; we don't need persistence.
- **No CC-BY-NC models** (MMS excluded on purpose).

---

## 3. Architecture

```mermaid
flowchart TD
    U[User: mic / upload / API call] -->|audio| FE[Gradio UI '/']
    U -->|POST audio| API[FastAPI '/api/*']
    FE --> SVC
    API --> SVC[TranscriptionService]
    SVC --> SEAM[Engine seam - Protocol]
    SEAM --> E1[whisper-small-uz  FAST]
    SEAM --> E2[rubaistt_v2_medium  ACCURATE]
    API --> DOCS[OpenAPI '/docs']
    subgraph Offline [Benchmark - offline / CI]
        BM[benchmark harness] --> SEAM
        BM --> E3[xls-r-uzbek  benchmark-only]
        BM --> M[(metrics.csv + plots)]
        M --> RPT[report + error dashboard]
    end
    RPT -.published.-> README[README + UI Benchmark tab]
    subgraph Deploy [HF Spaces - Docker SDK - FREE]
        API
        FE
        DOCS
    end
```

**Layering (dependency rule — imports point inward only):**
`routers → services → engines → models`. The Gradio UI calls the **service layer directly** (not HTTP)
to avoid a self-call. The benchmark calls the **same engine seam** the API uses — one source of
inference truth. **No engine/service module imports `fastapi`; no router contains inference logic.**

---

## 4. Repository layout (senior structure, our own code)

```
uzbek-stt/
├── app/
│   ├── main.py              # create_app() factory + lifespan (model warmup)
│   ├── core/               # cross-cutting, framework-adjacent
│   │   ├── settings.py     # get_settings() single-source config
│   │   ├── errors.py       # AppError hierarchy + problem+json handlers
│   │   ├── logging.py      # configure_logging()
│   │   └── middleware.py   # request-id + rate limit
│   ├── routers/            # HTTP endpoints only — no business logic
│   │   ├── health.py
│   │   ├── transcription.py
│   │   └── benchmark.py
│   ├── schemas/            # Pydantic request/response models (the API contract)
│   │   ├── transcription.py
│   │   └── benchmark.py
│   ├── services/           # business logic — NEVER imports fastapi
│   │   ├── transcription.py  # TranscriptionService
│   │   └── examples.py       # bundled FLEURS example loader + WER
│   ├── engines/            # the provider seam — NEVER imports fastapi
│   │   ├── base.py         # Engine Protocol + frozen dataclass results
│   │   ├── whisper.py      # WhisperEngine (covers fast + accurate via model id)
│   │   └── factory.py      # select engine by name; single place models load
│   ├── audio.py            # decode/resample to 16k mono, duration/size guards
│   └── ui/
│       └── gradio_app.py   # 4-tab Gradio UI, mounted at '/'
├── benchmark/
│   ├── run_benchmark.py    # WER/CER on FLEURS uz_uz across 3 engines
│   └── error_analysis.py   # confused chars, WER-vs-length, latency plots
├── data/examples/          # ~5 bundled FLEURS clips + references.json
├── tests/                  # pytest — engine seam, audio guards, contracts
├── Dockerfile              # the deployment artifact (HF Spaces Docker SDK)
├── pyproject.toml          # deps, ruff, mypy config
├── README.md               # architecture diagram + metrics + "why"
└── INVENTORY.md            # spec-coverage map
```

*Differences from `studio-qiroat` (by design):* no `models/` (no DB), no `workers/` (no Celery),
no `ws/` (no realtime), no `alembic/` (no migrations). We're stateless — simpler on purpose.

---

## 5. The engine seam (the architectural keystone)

A `Protocol` so any model is one swappable class — API and benchmark both depend on the abstraction,
never on a concrete model. **ML libraries (`transformers`, `torch`) are imported only inside
`app/engines/`** — the dependency-discipline rule, our analogue of studio-qiroat's "never import the
SDK outside its service module."

```python
# app/engines/base.py  (shape, written by us)
# UNIT CONVENTION: all times are integer MILLISECONDS, everywhere — at this seam
# AND in the public API JSON (§6). No seconds anywhere, no per-field ambiguity.
@dataclass(frozen=True, slots=True)
class RecognizedWord:
    word: str
    start_ms: int
    end_ms: int

@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    words: list[RecognizedWord]   # MAY be empty — see "Word timings" note below
    engine: str           # e.g. "fast:whisper-small-uz"
    audio_ms: int         # decoded audio duration; the engine owns this value
    inference_ms: int     # wall-clock spent inside transcribe()

class Engine(Protocol):
    name: str
    def transcribe(self, audio: AudioInput) -> Transcript: ...
```

**Word timings.** `Transcript.words` **may be empty** and that is a valid result. The two
deployed Whisper engines (fast + accurate) populate it via the HF pipeline's
`return_timestamps="word"`. The benchmark-only `xls-r` (CTC) does **not** emit word timings —
it returns `words=[]`, which is fine because the benchmark scores text (WER/CER), not timings.
Consumers must treat `words` as optional, never assume it is non-empty.

| Role | Model ID | Params | Deployed? | Notes |
|---|---|---|---|---|
| **Fast** (UI default) | `BlueRaccoon/whisper-small-uz` | 244M | ✅ live | publishes WER on named FLEURS+CV sets; snappy on CPU |
| **Accurate** | `islomov/rubaistt_v2_medium` | 769M | ✅ live | most-adopted Uzbek model (10.2k dl/mo); slow on CPU (10–30s) |
| **Baseline** (other arch) | `lucio/xls-r-uzbek-cv8` | 300M | ❌ benchmark-only | wav2vec2/CTC; KenLM dep too heavy for live image |

Card WER numbers are measured on *different* splits and are **not comparable** — the benchmark
re-measures all three on FLEURS uz_uz. That re-measurement *is* the analysis.

---

## 6. API contracts

> Errors follow **RFC 9457 `application/problem+json`** via an `AppError` hierarchy (our own classes).
> Every error has a stable `type`, `title`, `status`, `detail`. Two correctness rules the
> implementation MUST follow (both flagged by review of the started `errors.py`):
> 1. The body is always serialized through `jsonable_encoder(...)` before `JSONResponse` —
>    validation errors carry non-JSON-native objects and a raw `JSONResponse` crashes the handler.
> 2. Per-error extra data goes under a nested `"params": {...}` envelope — it must **never**
>    be merged at top level where it could shadow a reserved member (`type`/`title`/`status`/`detail`/`instance`).

### `POST /api/transcribe`
- **Request:** multipart `audio` (wav/mp3/m4a/ogg) + optional `engine` ∈ {`fast`,`accurate`} (default `fast`).
- **200** (all times integer ms; `words` may be `[]`):
  ```json
  { "text": "...", "engine": "fast", "audio_ms": 7200, "inference_ms": 1840,
    "words": [{ "word": "salom", "start_ms": 120, "end_ms": 540 }] }
  ```
- **Error inventory** (each is an `AppError` subclass → problem+json):

  | Status | Type slug | When |
  |---|---|---|
  | `413` | `payload-too-large` | upload exceeds the **byte-size** cap (§7.1) |
  | `422` | `unsupported-audio` | unreadable / empty / unsupported format |
  | `400` | `audio-too-long` | decoded **duration** exceeds the cap (§7.1) |
  | `429` | `rate-limited` | per-IP rate limit hit (§7.3); includes `Retry-After` |
  | `503` | `engine-not-ready` | requested engine's weights not yet loaded (§7.2) |

  Size→`413` and duration→`400` are **distinct** and must not be conflated (§7.1 matches this table).

### `GET /api/examples`
- Bundled FLEURS clips: `[{ id, audio_url, reference }]`.

### `POST /api/transcribe_example`  (`id`, `engine`)
- Transcribes a bundled example → transcript **+ per-clip WER/CER vs its reference** (powers one-click demo).

### `GET /api/benchmark`
- Latest benchmark as JSON: per-engine WER/CER on FLEURS + metadata (date, n, set).

### `GET /api/health`
- `{ "ready": true, "engines_loaded": ["fast"], "version": "..." }` — `ready` is `true` **only after**
  the default engine warms up (honest HF Spaces cold-start handling).

---

## 7. Cross-cutting decisions

### 7.1 Audio handling (`app/audio.py`)
- **Decode path is the `ffmpeg` binary** (installed as a system package in the Dockerfile — see §10),
  wrapped from Python, resampling to **16 kHz mono** (model requirement). `librosa`/`soundfile` alone
  cannot reliably decode `m4a`/`ogg`; the ffmpeg binary is a hard, non-pip deploy dependency.
- **Two distinct caps, two distinct errors:**
  - byte-size cap (`max_upload_bytes`, default ~10 MB) → **`413`** `payload-too-large`, checked *before* decode.
  - duration cap (`max_audio_seconds`, default **30s**) → **`400`** `audio-too-long`, checked *after* decode.
- Word timings come from the Whisper pipeline (`return_timestamps="word"`) for the deployed engines;
  the contract allows `words=[]` (§5 "Word timings").

### 7.2 Model loading / warmup (`lifespan`)
- **Fast engine weights are baked into the Docker image at build time** (§10) → deterministic,
  offline-safe cold-start with no first-request download penalty.
- **Accurate engine is lazy**: downloaded from HF Hub on first use into the HF cache dir, then reused
  for the life of the running Space (re-downloaded only after a rebuild). The **first** accurate call
  after a cold-start is therefore slow — documented, and surfaced in the UI.
- `/health.ready` means "**fast engine weights present and warmed**" — not merely "process up." It must
  account for "weights still downloading," so a cold Space never 500s mid-load.

### 7.3 Rate limiting & abuse (load-bearing — it is the whole no-auth safety argument)
- **Library:** `slowapi` (Starlette-native limiter).
- **Client identity:** real caller IP from the **first hop of `X-Forwarded-For`** (HF Spaces sits behind
  a proxy; using the socket peer would lump every caller into one bucket). Fall back to the socket peer
  if the header is absent.
- **Limit:** `rate_limit` (default **30 requests/minute/IP**) on `POST /api/transcribe` and `/api/transcribe_example`.
- **Store:** in-process / in-memory. It resets on cold-start and is per-worker — **acceptable for a
  single-worker demo Space; stated explicitly, not hidden.**
- **On limit:** `429` `rate-limited` problem+json with a `Retry-After` header.

### 7.4 Why no auth (documented, not forgotten)
- Auth is friction that suppresses evaluation; no user data to protect; Space is public anyway.
  Abuse handled by §7.3. README states this. A future API-key mode is a noted non-v1 extension.

### 7.5 Loud failures
- App **refuses to start** if a *deployed* engine fails to load (fail fast). Benchmark-only engine
  failures degrade the report, not the service.

### 7.6 Type & quality discipline (the senior bar)
- Full type hints; `Protocol` for seams; frozen `@dataclass(slots=True)` for value objects;
  Pydantic v2 at the HTTP boundary. No `# type: ignore` without a reason comment.
- `ruff format && ruff check` + `mypy app` clean before commit. Tests alongside non-trivial logic.
- **All tunables live on `Settings` (single-source), never hardcoded in modules:**
  `max_upload_bytes`, `max_audio_seconds`, `rate_limit`, plus the engine model IDs. `app/audio.py`
  and the limiter read them from `get_settings()`.

---

## 8. Benchmark & error dashboard

- **Set:** `google/fleurs`, config `uz_uz`, **test** split (~350 clips). Secondary: Common Voice 17 test.
- **Metrics:** WER + CER per engine (jiwer); normalization (lowercase, punctuation strip) documented.
- **One normalizer, shared:** the Examples tab (§9) and the benchmark MUST call the *same* normalization
  function before scoring — bundled example references are stored raw and normalized at eval time, so a
  single source of truth prevents the demo WER and the benchmark WER from diverging.
- **Error dashboard (the "analysis" axis):** most-confused characters · WER vs audio length ·
  per-engine CPU latency (the story behind the Fast/Accurate selector).
- **Outputs:** `metrics.csv`, plots, `report.md` → README **and** UI Benchmark tab.
- **Honesty rule:** publish n, set, normalization, date. No card-number quoting, no cherry-picking.

---

## 9. Frontend (Gradio, 4 tabs, mounted at `/`)

1. **Transcribe** — mic/upload + Fast/Accurate selector → transcript, word timestamps, latency.
2. **Examples** — preloaded FLEURS clips → prediction vs reference + per-clip WER (the 60-second wow).
3. **Benchmark** — metrics table + plots + error dashboard.
4. **About** — architecture diagram, GitHub link, `/docs` link, "$0 stack", "why no auth".

---

## 10. Deployment

- **Target:** Hugging Face Spaces, **Docker SDK** (arbitrary Dockerfile, free CPU, 16 GB, public URL, no card).
- **One deployment** serves `/` (UI), `/api/*` (REST), `/docs` (OpenAPI).
- **Dockerfile must `apt-get install ffmpeg`** (the §7.1 decode dependency) and run as the non-root
  `user` (UID 1000) HF Spaces expects, with `HOME`/HF cache pointed at a writable dir.
- **Model weights — explicit policy:** the **fast** engine is downloaded **at image-build time** and
  baked in (deterministic cold-start). The **accurate** engine is **not** baked (keeps the image lean);
  it lazy-downloads on first use into the HF cache (§7.2). README carries the HF Spaces YAML header.

---

## 11. Acceptance criteria (v1 done)

- [ ] `GET /api/health` → `ready:true` on the live Space.
- [ ] `POST /api/transcribe` returns correct-shape JSON for a real Uzbek clip, both engines.
- [ ] Examples tab: one click → transcript + WER against bundled reference.
- [ ] `/docs` renders all endpoints with schemas on the live URL.
- [ ] `python -m benchmark.run_benchmark` reproduces `metrics.csv` (WER/CER, 3 engines, FLEURS uz_uz).
- [ ] Error dashboard renders the 3 plots.
- [ ] README: diagram + metrics table + "why this design" + "$0 stack" + "why no auth".
- [ ] Caps enforced: oversized/overlong/empty audio → documented problem+json codes.
- [ ] `ruff`, `mypy`, `pytest` all green.
- [ ] Repo public on GitHub; live URL linked from README.

---

## 12. Milestones (deploy-first)

- **M1 — Skeleton, deployed empty:** `create_app()` + `/health` + Dockerfile live on HF Spaces. *URL before the model.*
- **M2 — One engine live:** engine seam + `/api/transcribe` returns real Uzbek text (fast).
- **M3 — UI + examples:** Gradio 4-tab, Fast/Accurate selector, one-click FLEURS examples + WER.
- **M4 — Benchmark + dashboard:** 3-engine WER/CER on FLEURS, error plots, wired to README + UI.
- **M5 — Docs polish:** diagram, metrics table, INVENTORY, "why" sections.
- **v2 (post-ship) — long-audio chunking** as a visible roadmap item.

---

## 13. Risks & mitigations

| Risk | Mitigation |
|---|---|
| HF Space cold-start / sleeps | `/health` gates readiness; warm fast engine at startup; document first-call latency |
| `rubaistt` medium slow on CPU | it's the opt-in "Accurate" engine; latency shown as a feature, not hidden |
| FLEURS WER worse than card numbers | expected (domain shift); honesty is the point — publish our own measurement |
| Docker image too big / build timeout | pin deps, cache models, keep xls-r/KenLM out of the live image |
| Scope creep (chunking, training) | explicitly v2/out-of-scope (§2) |

---

## 14. Open questions (need a human decision)

1. **Repo / project name** (working name `uzbek-stt`) — memorable brand vs descriptive?
2. **Hugging Face account** for the Space + model cache — do you have one? (free, needed at M1.)
3. **GitHub repo** under `bintuulugbek` — confirm name and public-from-day-one.
4. Bundle the ~5 FLEURS example clips **in the repo** (a few MB) or fetch at runtime? (Lean: bundle.)
