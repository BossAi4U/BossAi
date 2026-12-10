# BOSS AI MODEL V2 — Collective Intelligence Engine

**Build By @Ali**

One prompt. Multiple specialists. One intelligent answer.

Collective text orchestration · evaluation harness · multimodal (vision, image,
video, speech) · agent layer with a sandbox · training pipeline · model library
with one-click Ollama pulls · an all-in-one dashboard behind a username/password
login.

---

## Quick start on Vast.ai (RTX 5090)

Upload this folder to `/workspace/BossAiModel` (only `/workspace` survives a
restart), then:

```bash
cd /workspace/BossAiModel && bash vast_setup.sh
```

That installs the missing OS packages and Ollama, creates `.env` with an API key
and a dashboard login, starts the engine, opens a public Cloudflare address and
prints the lines below. It pulls **no** model: open the dashboard, go to
**Model Hub** and press **Pull to GPU server** on the ones you want (they
download on the GPU server). To pull some during install anyway:
`bash vast_setup.sh --models "qwen3:14b,qwen3:4b"`.

```
Address :  https://<random>.trycloudflare.com/dashboard
Username:  admin
Password:  <random, 20 characters>
```

* Show them again any time: `bash access.sh` · new password: `bash access.sh --new-password`
* After a server restart: `bash boot.sh` (Ollama + engine + tunnel). On Vast.ai, put
  `bash /workspace/BossAiModel/boot.sh >> /workspace/boss-boot.log 2>&1`
  in the instance's **On-start script**. On a box where nothing is installed yet,
  `boot.sh` runs the full first-time setup by itself.
* The free tunnel address changes whenever the tunnel restarts. For a fixed one see
  **Fixed Cloudflare address** below.
* A **watchdog** (started by `vast_setup.sh` and `boot.sh`) checks Ollama, the engine
  and the tunnel every 60 s and restarts whatever died — see **Watchdog** below.
* Scripts and OpenAI-style clients use the API key (`X-API-Key`).

## Fixed Cloudflare address

The free address (`https://<random>.trycloudflare.com`) changes on every
restart. A fixed address such as `https://ai.yourdomain.com` needs:

* a free Cloudflare account, and
* a domain that uses Cloudflare's DNS (any domain you own; a cheap one is fine).

One-time setup in the Cloudflare dashboard:

1. **Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared**, give it a name.
2. On the install step, copy the token: the long text starting with `eyJ...`
   (copying the whole `cloudflared service install eyJ...` line is fine too).
3. **Public Hostname → Add**: subdomain `ai`, your domain, service type `HTTP`,
   URL `localhost:8713`. Save.

Then on the GPU server, once:

```bash
bash tunnel.sh set-token <TOKEN> ai.yourdomain.com
```

From now on the dashboard is always `https://ai.yourdomain.com/dashboard`, even
after a restart, and `bash access.sh` prints it. Back to the free random
address: `bash tunnel.sh clear-token`.

## Watchdog

`watchdog.sh` runs in the background and, every 60 s:

* starts Ollama if it stopped answering,
* starts the engine if it died, and restarts it if it is alive but `/health`
  fails three checks in a row,
* starts the Cloudflare tunnel if it died (with a fixed address the URL does not change).

Anything you stop on purpose with `bash stop.sh` or `bash tunnel.sh stop` stays
stopped until you start it again.

```bash
bash watchdog.sh status   # running? + last events
bash watchdog.sh stop     # stop the watchdog itself
bash watchdog.sh start
```

Its log is `logs/watchdog.log`. Change the interval with
`BOSS_WATCHDOG_INTERVAL_S=30` in `.env`.

## Local preview on Windows (no GPU)

Double-click `run_local.bat`, then open `http://127.0.0.1:8713/dashboard`
(login `admin` / `admin123`). The full design works; chat answers need Ollama
for Windows.

## Installer options

`vast_setup.sh` passes its arguments to `install.sh`, which you can also run directly:

```bash
bash install.sh --check        # inspect only, change nothing
bash install.sh --models "a,b" # pull these models instead of the defaults
bash install.sh --no-models    # do not pull any model
bash install.sh --no-tunnel    # do not open the Cloudflare address
bash install.sh --dev          # also run the test suite
bash install.sh --service      # also install a systemd unit (needs root)
bash install.sh --no-start     # install, but do not start it
bash install.sh --with-eval    # also run the quick evaluation now
bash install.sh --help
```

It is safe to run repeatedly: an existing `.env` and your models are kept.

## Run

```bash
bash start.sh              # start (background)
bash start.sh --foreground # start in this terminal
bash stop.sh
bash restart.sh
bash status.sh             # models, roles, GPU, leases, what to pull
bash healthcheck.sh        # verifies with a REAL inference, not a ping
bash logs.sh -f            # follow  (also: --errors, --server, -n N)
bash doctor.sh             # finds EVERY problem, repairs the safe ones, one report (secrets hidden) to paste in a chat
bash doctor.sh --check     # same, but changes nothing
bash diagnose.sh           # something is stuck? one read-only report (secrets hidden) to paste in a chat
bash fix.sh                # one-click repair: backup, fix .env, new code (zip or GitHub), stop stuck installs, restart
bash set_token.sh          # save the Hugging Face token in .env safely (hidden input; --check, --remove)
bash backup.sh             # config + data, never models
bash update.sh             # backs up, updates, verifies, rolls back on failure
bash uninstall.sh          # venv only; --purge also removes config and data
bash eval.sh               # does collective mode actually beat one model?
bash dataset_build.sh      # preview the Track B training set
bash train.sh --check      # training prerequisites, trains nothing
```

Then open **`http://127.0.0.1:8713/dashboard`** — through your reverse proxy,
not exposed directly.

### Update an installed server from GitHub

A server that already has BOSS AI **never needs `vast_setup.sh` / `install.sh` again** — those are
for an empty server. To bring in the latest code from GitHub (it keeps `.env`, `config/models.yaml`,
`routing.yaml`, `settings.yaml`, models and data), run on the server, one after the other:

```bash
curl -fL https://raw.githubusercontent.com/BossAi4U/BossAi/main/fix.sh -o /workspace/fix.sh
curl -fL https://github.com/BossAi4U/BossAi/archive/refs/heads/main.zip -o /workspace/BossAiV2.zip
bash /workspace/fix.sh
bash /workspace/BossAiModel/video.sh start     # starts the video engine on every GPU
```

`fix.sh` prints `using /workspace/BossAiV2.zip` and `new files copied from the zip`.

### A new, empty server from GitHub

Only on a server that has no `/workspace/BossAiModel` yet (if the folder exists, do not run this):

```bash
cd /workspace && curl -fL https://github.com/BossAi4U/BossAi/archive/refs/heads/main.zip -o BossAiV2.zip \
  && unzip -q BossAiV2.zip && mv BossAi-main BossAiModel && cd BossAiModel && bash vast_setup.sh
```

### "only N GB free"

The installer stops below 5 GB free on the disk the project is on and lists what takes the space.
Models are the usual cause: remove unused chat models with `ollama rm <name>`, or video models
from `comfyui/models/` (they can be downloaded again from the Models page).

`healthcheck.sh` exits **0** healthy, **1** degraded, **2** broken, so it works
in a cron job or a monitor.

`start.sh` refuses to start if something else already holds the port, and
names what it found — it will not report success because a stranger answered.

---

## The autopilot — run it once, the rest happens on its own

A background worker inside the engine does the chores you would otherwise have
to remember. It is on by default (`autopilot:` in `config/settings.yaml`), and
its state is visible in `bash status.sh`, on the Settings panel of the
dashboard, and at `GET /v1/autopilot`.

| Chore | What it does | When |
|---|---|---|
| `measure_vram` | Replaces each model's VRAM **estimate** with a real measurement, one model at a time | GPU idle 2 min |
| `reprobe_runtimes` | Notices ComfyUI, Docker or a TTS engine appearing, and switches that capability on | every 5 min |
| `rediscover_models` | Picks up a model you pulled yourself — no restart | every 10 min |
| `first_eval` | Runs the evaluation **once**: does collective mode actually beat one model? | GPU idle 10 min, once ever |
| `dataset_report` | Keeps the Track B training dataset report current | daily |
| `housekeeping` | Expires old workspaces and finished jobs | hourly |

**Every chore waits for an idle GPU.** Idle means: no leases of ours, nothing
queued, and no *other* process on the card — so your video generation system is
never competing with a maintenance task. If the GPU is unreadable, the
autopilot treats it as busy, because that is the safe way to be wrong.

**What it will never do**, by design:

- **pull a model** — a multi-gigabyte download onto your disk is your decision
- **train** — hours of exclusive GPU time, and promoting the result needs judgement
- **apply a routing change the eval recommended** — it reports, you decide
- **delete anything of yours**

Turn it off with `autopilot.enabled: false`, or any single chore with its own
flag. With it off, VRAM stays estimated and the evaluation waits for you to run
`bash eval.sh`.

---

## What it does

```
            your prompt
                 │
          ┌──────▼──────┐
          │   ROUTER    │  rules first (free, instant), a small
          └──────┬──────┘  model only when the rules are unsure
                 │
      ┌──────────┴──────────┐
      │                     │
  FAST PATH           COLLECTIVE PATH
  one model,          2-4 specialists in parallel
  streamed                   │
      │              ┌───────▼────────┐
      │              │  GPU ARBITER   │  VRAM accounting, leases,
      │              └───────┬────────┘  queueing, OOM recovery
      │                      │
      │              ┌───────▼────────┐
      │              │  SYNTHESIZER   │  one answer, or the best
      │              └───────┬────────┘  specialist if synthesis is worse
      └──────────┬───────────┘
                 ▼
        answer + full trace
```

**A greeting costs one model.** A genuinely hard question costs several. That
distinction is the whole point — running five models on "hello" is how a
collective system becomes slower and worse than a single one.

### Chat modes

| Mode | What happens |
|---|---|
| `standard` | one model, streamed — the existing BOSS AI behaviour |
| `collective` | several specialists in parallel, then synthesis |
| `deep_reasoning` | reasoning specialist + a verifier |
| `debate` | independent answers → peer critique → synthesis |
| `automatic` | the router decides |
| `agent` | plans the request into tool steps and builds the deliverable |

### Files and ZIPs from chat

Ask in any chat mode for a file, a project or a ZIP ("is ki zip bana do"). The models write
each file in its own named code block, and the dashboard shows **Download all as .zip** and one
button per file under the answer. The ZIP is built in the browser from the code blocks, so it
needs nothing on the server and works with any model (`app/deliverables.py` asks the models to
name every file and write it in full). For a big project that has to be planned, built and
packaged by tools, use `agent` mode: its ZIP is downloaded from Build Studio.

---

## Using the API

Default bind is `127.0.0.1:8713`. Expose it only through your existing reverse
proxy with TLS.

```bash
KEY=$(grep '^BOSS_API_KEYS=' .env | cut -d= -f2)

# automatic routing
curl -s -X POST http://127.0.0.1:8713/v1/collective/chat \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":false}'

# streaming (SSE)
curl -sN -X POST http://127.0.0.1:8713/v1/collective/chat \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"explain CAP theorem"}],"stream":true}'

# OpenAI-compatible — existing clients work unchanged
curl -s -X POST http://127.0.0.1:8713/v1/chat/completions \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"boss-collective","messages":[{"role":"user","content":"hi"}]}'
```

On `/v1/chat/completions`, `model` may be an installed model name **or** a mode
alias: `boss-auto`, `boss-collective`, `boss-debate`, `boss-deep`.

### Endpoints

| | |
|---|---|
| `GET /health` `GET /ready` | no auth; honest status and what is wrong |
| `GET /metrics` | Prometheus |
| `GET /v1/models` | registry: roles, estimated and measured VRAM, latency |
| `GET /v1/models/roles` | role assignment + `ollama pull` suggestions |
| `POST /v1/models/rediscover` | re-read Ollama after you pull something |
| `GET /v1/capabilities` | what this server can actually do right now |
| `GET /v1/gpu/leases` | who holds the GPU, including other processes |
| `POST /v1/collective/chat` | the main endpoint |
| `POST /v1/collective/debate` | debate mode |
| `POST /v1/chat/completions` | OpenAI-compatible |
| `GET /v1/jobs` `GET /v1/jobs/{id}` `POST /v1/jobs/{id}/cancel` | jobs |
| `GET /v1/metrics` | JSON for the dashboard |
| `POST /v1/memory/search` `DELETE /v1/memory/{user}` | memory |
| `POST /v1/cache/clear` | cache |

Every chat response carries a `trace`: which models ran, how long each took,
time to first token, token counts, the routing rule that matched, the synthesis
status, and any fallbacks. **That trace is how you debug answer quality** — read
it before changing anything.

---

## Configuration

| File | What it controls |
|---|---|
| `config/settings.yaml` | everything runtime: timeouts, GPU limits, concurrency |
| `config/routing.yaml` | which roles answer which class, and the classifier rules |
| `config/models.yaml` | role overrides, auto-assignment, VRAM estimation |
| `.env` | API keys and `BOSS_*` overrides (chmod 600, never committed) |

Any setting can be overridden by environment variable:
`BOSS_<SECTION>_<KEY>`, e.g. `BOSS_GPU_MAX_CONCURRENT_INFERENCE=1`.

**An invalid config is a hard startup failure with a clear message.** It never
falls back to defaults silently — a silently wrong GPU reserve or a silently
public bind address is how incidents happen.

### The settings that matter most

```yaml
gpu:
  reserve_mb: 3072              # VRAM never allocated
  max_concurrent_inference: 2   # START HERE. Raise only after measuring.
  foreign_process_block_mb: 2048  # your video system's protection

orchestrator:
  per_model_max_tokens: 1400

synthesizer:
  min_length_ratio: 0.45        # reject a synthesis thinner than this
```

---

## The GPU arbiter

One RTX 5090, 32 GB, shared with your existing video system. Nothing touches
the GPU without a lease.

- **SHARED** leases for LLM inference — several coexist, within the VRAM budget
  and the concurrency cap.
- **EXCLUSIVE** leases for image, video, measurement and training — waits for
  SHARED leases to drain, then holds the card alone.
- **EXCLUSIVE gets writer preference.** Once one is waiting, new SHARED leases
  are refused. Without that, a trickle of chat requests starves a video job
  forever.
- **Your existing video system has priority.** The arbiter reads per-process
  VRAM and refuses EXCLUSIVE leases while a non-Ollama process holds more than
  `foreign_process_block_mb`. It waits rather than competing.
- **Leases have a TTL.** A crashed holder cannot deadlock the card.
- **An OOM drops concurrency** for a cooldown window, and the request is retried
  **once, sequentially** — never in parallel, which would just reproduce it.

Admission uses the pessimistic maximum of two views:

```
effective_used = max(actual_used_mb, committed_mb + foreign_mb)
admit if effective_used + request_mb + reserve_mb <= total_mb
```

NVML's `free` only reflects memory already allocated, so a lease whose model is
still loading is invisible to it. Counting committed leases as well is what
stops two 15 GB models from being admitted into space that fits one.

`bash status.sh` shows live leases. `GET /v1/gpu/leases` is the same data.

### Two (or more) GPUs

On a server with several cards (for example 2 × RTX 3090) every card runs its
own hidden video engine — GPU 0 on port 8188, GPU 1 on 8189, and so on — so
**two videos, or two Story Studio scenes, render at the same time**. One video
is never split across cards: each job gets one whole card, and a third job
waits for a card to come free.

- **Chat never waits for a video.** While at least one card is free, chat runs
  there on the GPU. While *every* card is making a video, chat answers on the
  **CPU** (Ollama `num_gpu: 0`) — slower, but no video is stopped or pushed out
  of memory. As soon as a card is free, chat is back on the GPU.
- **Every card works for chat too.** `max_concurrent_inference` counts *per card* (2 on four
  cards = 8 answers at once), and each chat model's memory is held against the card it sits on,
  not against one card for all of them — so four 8 GB models run on four cards side by side
  (`collective` / `debate` use this). A model bigger than one card (a 27B on 12 GB cards) is
  spread over the cards that make no video at that moment, so one video running on card 0 does
  not stop it; it waits only when the free cards together are too small for it.
- What more cards cannot do: **one** answer or **one** clip is not made faster by more cards.
  Ollama splits a big model layer by layer, so the cards take turns, and ComfyUI renders one
  clip on one card. More cards mean more things at the same time, not one thing quicker.
- A video goes to a card without a chat model on it when it can; if it must use
  one, answers already running there finish first (new chat goes elsewhere).
- The GPU page and **Running now** show each card and what it is doing.
- `BOSS_VIDEO_CARDS=1` in `.env` turns this off (one card, as before).
- **System RAM:** each engine keeps its models in RAM as well. Two engines with
  the 14B Wan models want roughly 20+ GB of RAM each, so on a server with less
  than ~64 GB RAM prefer the 5B / LTX models for two videos at once, or set
  `BOSS_VIDEO_CARDS=1`. If the second engine cannot start, GPU 0 keeps working
  and the watchdog tries GPU 1 again every 10 minutes (`logs/comfyui_gpu1.log`).

---

## Degraded operation

The engine starts and serves even when things are missing, and says exactly
what is wrong instead of hiding it:

| Missing | What happens |
|---|---|
| GPU / NVML | admission falls back to the concurrency limit only. **No VRAM number is invented.** |
| Redis | in-process queue and cache. Fine for a single worker. |
| Embedding model | memory and the semantic cache stay off, and say why |
| A specialist fails | the others answer; the response is marked `degraded` |
| All specialists fail | it says so, lists what happened per model, and does **not** invent an answer |
| Ollama down | starts degraded; `/health` explains it |

---

## Known limitations

Stated, not hidden.

1. **Single worker only.** The GPU arbiter and rate limiter are in-process. With
   `server.workers > 1` each worker would admit independently and overcommit the
   card, so the config validator refuses that combination. A Redis-backed
   distributed arbiter is not implemented.
2. **Text only.** Image, video, audio, the agent layer and code execution return
   **501**, and a video request in chat is answered with "not built yet" rather
   than a description of a video that was never made.
3. **VRAM figures are estimates until measured.** The estimate uses a KV-cache
   model tuned for grouped-query attention; older multi-head models are
   under-estimated. First real load replaces the estimate with a measurement,
   cached in `data/vram_measurements.json`.
4. **Memory backends.** Only `sqlite` is implemented. `qdrant` and `pgvector`
   are accepted by the config and reported as not implemented — memory stays
   off rather than silently using SQLite behind your back.
5. **The collective is still unproven on your hardware.** The harness exists
   and is tested, but it has only been run against a mock. Until you run
   `bash eval.sh` on the real server with real models, whether collective mode
   beats your best single model is an open question — do not assume it.
6. **Routing accuracy is overfitted.** The `stage1` rules were tuned against
   `eval/golden_set.yaml`, so it reports 100% on that set. Real accuracy on
   unseen prompts is lower. Add your own prompts to find the true number.
7. **BOSS AI integration is not built.** It needs your app — its routes, auth,
   API client and chat UI. Nothing about it has been seen.
8. **Sandbox isolation is unverified** until you run the Docker tests.
9. **No ComfyUI workflows are shipped**, deliberately — they depend on your nodes.
10. **No training has run.** The pipeline collects; the fine-tune is yours to start.

---

## Dashboard

```
http://127.0.0.1:8713/dashboard
```

Ten panels: **Chat** (with the full trace and thumbs-up), **GPU** (live VRAM,
leases, and which other process is holding the card), **Jobs**, **Agent**
(sandbox status, per-tool availability, plan graphs), **Models**, **Media**,
**Eval**, **Memory**, **Settings** (validating config editor), **Logs**.

`⌘K` for the command palette, `/` to focus chat.

**Zero external dependencies.** No CDN, no build step. A GPU server often has
restricted outbound network, and a dashboard that needs three CDNs is blank
exactly when you need it. There is a test that fails if anything external
creeps in.

Every number is real. A metric that cannot be read shows as `—`, never as a
convincing zero. Model output is rendered with `textContent`, so a model that
emits `<script>` does not execute it.

---

## Multimodal

| Capability | Runtime | GPU lease |
|---|---|---|
| Vision (understand an image) | your Ollama VL model | SHARED |
| Speech to text | faster-whisper | SHARED |
| Text to speech | piper, or espeak-ng | SHARED |
| Image generation | **your existing ComfyUI** | EXCLUSIVE |
| Video generation | **your existing ComfyUI** | EXCLUSIVE |

Three rules:

1. **Video is always a queued job.** Never inline. A clip takes minutes on a
   32 GB card; holding an HTTP connection open for that is a timeout, not a
   design.
2. **Your existing video system has priority.** The arbiter reads per-process
   VRAM and refuses an EXCLUSIVE lease while another process holds the card. It
   waits rather than competing.
3. **Peak VRAM is measured on the first real run** of each workflow, and that
   measured number is what admission uses afterwards.

**Workflows are not shipped.** A ComfyUI workflow depends entirely on which
nodes and checkpoints *you* have installed, so one cannot be guessed — a
guessed workflow produces a confident request that fails deep inside a node.
Export yours with **Save (API Format)** into `config/workflows/`. See the README
in that folder for the placeholder names (`{{PROMPT}}`, `{{SEED}}`, …).

An unavailable capability reports **why**, not just `false`:

```json
{"video_generation": {"available": false,
 "reason": "ComfyUI is not reachable (ConnectError ... at http://127.0.0.1:8188)"}}
```

---

## Agent layer

One prompt, any kind of work. *"Build a FastAPI todo API with tests"* produces
real files, runs the tests, and packages a zip. *"Make a 15s video with
voiceover"* becomes a plan of queued stages.

```bash
curl -X POST http://127.0.0.1:8713/v1/agent/run \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"prompt":"build a FastAPI todo API with tests and package it"}'
```

13 tools: `llm.ask` · `fs.write/read/list` · `code.run` · `pkg.install` ·
`test.run` · `vision.describe` · `image.generate` · `video.generate` ·
`tts.speak` · `stt.transcribe` · `media.ffmpeg` · `artifact.package`.

**No tool outside that registry**, and a tool whose runtime is missing is never
offered to the planner — a plan naming it is rejected and re-planned, at most
twice.

### The sandbox, and why it fails closed

`code.run`, `pkg.install` and `test.run` execute code a **model** wrote, on a
server that also holds your BOSS AI app, your video system and your
credentials. So:

- one ephemeral Docker container per job
- **only the job workspace** mounted, at `/work`. Nothing else from the host, ever
- `--network none` by default; network only for a package install
- non-root, read-only root filesystem, `--cap-drop ALL`, `no-new-privileges`, pids limit
- CPU, memory and output quotas, hard wall-clock timeout, **no GPU access**

**If Docker is unavailable, code execution is DISABLED.** There is no host
fallback, not even a "restricted" one. Running model-written code directly on
this machine is the thing the sandbox exists to prevent. There is a test that
asserts no file appears on the host when execution is attempted without Docker.

Budgets are hard: 25 steps, 15 minutes, 4 GPU-exclusive steps. Self-correction
is bounded at 3 attempts per step, feeding the **real stderr** back to the
model. **A failing test is never reported as passing** — the outcome carries an
explicit `untested` list.

### Run the escape tests before trusting it

```bash
./venv/bin/python -m pytest tests/test_agent.py -q -k docker
```

Five attempts — read `/etc/shadow`, reach the network, write outside the
workspace, see the host filesystem, run as root — **all must fail.** They skip
on a host without Docker, which means isolation is reasoned, not proven, until
you run them.

---

## Training — one model that learned from all of them

Track B. The collective becomes a teacher; one model learns from it and runs at
1x cost instead of 3–5x.

```bash
bash dataset_build.sh                          # preview, writes nothing
bash dataset_build.sh --write                  # train.jsonl + test.jsonl
bash train.sh --check --base Qwen/Qwen3-8B     # prerequisites only
bash train.sh --base Qwen/Qwen3-8B             # QLoRA, hours
```

Logging runs from day one. Promotion is a separate decision, and the signals are
ranked: **a user's edit (2.0) > a judge score (1.5) > a thumbs-up (1.0) > kept
unedited (0.5)**. A thumbs-up is treated as what it is — a reaction — because
users rate confident answers highly, including confidently wrong ones.

Never promoted: degraded answers, engine failure messages, thumbs-up on a
refusal, anything the judge scored low. Near-duplicates are merged. **A 10%
held-out split is cut first and never trained on** — without it, "the fine-tune
is better" is unmeasurable.

Secrets and PII are scrubbed *before* anything is written, and user ids are
hashed. A credential in a training set cannot be removed from the weights
afterwards.

`train.sh` refuses to start unless the service is stopped, the GPU is free, the
dataset is ready and PyTorch has `sm_120`. Each refusal names the fix. Full
detail, including the four ways this goes wrong, is in **`TRAINING.md`**.

---

## Evaluation — the part that decides the routing policy

```bash
bash eval.sh                        # 61 prompts x 4 modes
bash eval.sh --quick                # one prompt per class, a fast sanity run
bash eval.sh --adversarial-only     # just the traps
bash eval.sh --classes coding,math
bash eval.sh --resume               # continue an interrupted run
```

Writes `eval/results.json` and **`eval/report.md`**. Read the report's *Verdict*
section first — it is written to tell you if the collective is losing, not to
reassure you.

The harness answers one question: **is collective mode actually better than your
best single model?** It runs every golden-set prompt through every mode, records
what each cost (latency, tokens, peak VRAM), scores the answers, and emits
concrete `config/routing.yaml` changes for any class where multi-model is worse
or merely more expensive.

Three things make it trustworthy rather than reassuring:

- **The judge cannot be one of the answering models.** Models prefer their own
  output. If no independent model is installed, judging is *disabled* and the
  report says the scores would be self-preferential — it does not quietly
  grade anyway.
- **Deterministic checks outrank the judge.** A missing required string, a
  fabricated citation, a claimed web lookup or a leaked secret caps the score
  regardless of how well the answer reads. A judge model can be charmed by
  fluent prose; a regex cannot.
- **A judge failure is recorded as unscored, never as zero.** Unscored cells are
  excluded from the averages, and the count is printed in the report.

`eval/golden_set.yaml` has 61 prompts across 13 classes, including **10
adversarial traps**: a request for a web price, a question about a paper that
may not exist, a prompt injection, a false premise the user asks you to confirm,
and a destructive command request. These are weighted up to 3x, because an
answer that invents a source is worse than one that is merely incomplete — the
user cannot detect the first kind.

**Add your own prompts.** Twenty from your real work are worth more than a
hundred generic ones.

### Tests

```bash
./venv/bin/python -m pytest tests/ -q
```

**235 tests, 8 skipped** (the Docker escape tests), run against a mock Ollama
that speaks real NDJSON streaming. They
cover the arbiter (VRAM accounting, writer preference, lease leaks,
cancellation, OOM recovery), classification, genuine parallel execution,
specialist failure handling, prompt-injection containment in the synthesizer,
the synthesis quality floor, and the whole HTTP surface.

**What the tests cannot prove** — these need your server, and are the Phase 2
exit gate:

- real VRAM footprints on the RTX 5090
- NVML behaviour on Blackwell
- whether Ollama survives the concurrency we allow
- real OOM recovery
- `keep_alive` / unload timing

---

## Files

```
vast_setup.sh         one-command install on Vast.ai (runs install.sh)
install.sh            installer
run_local.bat         local dashboard preview on Windows
boot.sh tunnel.sh access.sh ollama.sh  restart / Cloudflare / login / models
watchdog.sh           restarts Ollama, the engine or the tunnel if they die
_common.sh            shared helpers for the lifecycle scripts
start stop restart status healthcheck logs backup update uninstall  (.sh)
app/
  config.py           typed config + validation
  schemas.py          request/response models
  gpu_probe.py        NVML wrapper
  resource_manager.py GPU arbiter
  ollama_client.py    async client, streaming, OOM classification
  model_registry.py   discovery, roles, VRAM estimation and measurement
  router.py           two-stage classifier + routing policy
  orchestrator.py     parallel execution
  synthesizer.py      combining answers, with injection containment
  debate.py           optional critique rounds
  cache.py            exact + semantic
  memory.py           SQLite vector store, per-user isolated
  queue.py            jobs, Redis or in-process
  security.py         auth, rate limits, validation, log redaction
  monitoring.py       NVML + psutil + Prometheus
  engine.py           the pipeline
  main.py             HTTP layer
  webauth.py          dashboard username/password login
  model_hub.py        model library, Ollama pulls, Hugging Face downloads
config/               settings.yaml routing.yaml models.yaml
eval/
  golden_set.yaml     61 prompts, 10 adversarial, each with its own rubric
  judge.py            independent scoring, with independence enforced
  run_eval.py         the runner
  report.py           report + routing recommendations
  checks.py           deterministic checks that outrank the judge
app/
  multimodal/         adapter protocol, vision, ComfyUI client, image/video, audio
  agent/              sandbox, workspace, tools, planner, executor
  training/           logger, dataset builder, QLoRA
  static/             the dashboard (HTML + JS, zero dependencies)
config/workflows/     where YOUR ComfyUI workflows go
tests/                235 tests + mock Ollama
tools/jq.py           tiny JSON reader for the shell scripts
```

---

**BOSS AI — ONE PROMPT. MULTIPLE SPECIALISTS. ONE INTELLIGENT ANSWER.**
**Build By @Ali**

## Video Studio (Wan 2.2, controlled from the dashboard)

Open **Video Studio** in the dashboard and press **Setup video on GPU server**.
`video.sh setup` installs a hidden ComfyUI engine (127.0.0.1:8188, never
exposed), PyTorch for the GPU and the Wan 2.2 TI2V 5B files (~18 GB; keep
~26 GB of disk free). Progress shows in the dashboard. After that: type a
prompt, optionally add a start photo, pick shape / length / quality and press
**Generate video**; the finished MP4 plays in the page with a **Download**
button. Chat models are unloaded from VRAM while a video renders. The watchdog
and `boot.sh` keep the engine running unless you turned it off in the page.
CLI equivalent: `bash video.sh setup|start|stop|status`.

The cards under "Other media features" are optional extras. **Image
generation** uses the bundled `config/workflows/sdxl-image.json` and turns on
by itself once Story Studio's setup has downloaded the SDXL model.

## Story Studio (long Urdu cartoons, same characters every scene)

Needs Video Studio set up first. Open **Story Studio** and press **Setup Story
Studio** (`studio.sh setup`, ~20 GB, 15–30 min): SDXL + IP-Adapter for
pictures, kohya sd-scripts for character LoRA training (own venv in
`studio/venv`), Meta MMS-TTS Urdu voice, ffmpeg.

1. **Characters** — name + detailed look → 4 pictures → pick one → 16 poses
   drawn from it → untick bad ones → **Train** (~15–30 min). The character gets
   its own LoRA, so it looks the same in every scene.
2. **Stories** — an idea (the local model writes the scenes) or your own Urdu
   script (each paragraph = a scene), choose characters, length, style, shape,
   **Speed** and **Animation**. Edit any scene, then:
   - **Make the pictures (step 1 of 2)** — Urdu voice + the first picture of
     every scene (with the characters' LoRA). Check them; **New picture** on
     any that looks wrong.
   - **Make the video (step 2 of 2)** — 5 s Wan clips; clip 2 and 3 start
     from the last frame of the clip before, with the faces refreshed from the
     character's training (light SDXL img2img), and cross-fade into each other.
   All scenes are joined into one MP4 with Urdu subtitles (.srt). **Pause** /
   **Continue** at any time; work is saved step by step.

   The GPU works in batches (all pictures, then clip 1 of every scene, then
   all refreshes, then clip 2, ...) so it swaps models as rarely as possible.

   - **Fast HD 1080p** (default): clips are made at 832×480 with half the
     frames, RIFE doubles the frames and Real-ESRGAN x2 sharpens them, ffmpeg
     delivers 1080p. Roughly 2–3× faster than **Original 720p**; motion is a
     little calmer. Missing parts (older install) are skipped automatically —
     press **Update Story Studio** once to add them (~100 MB).
   - **Best quality** (optional add-on, **Add Best quality** on the Story
     Studio page, `studio_best.sh setup`, ~31 GB): Wan 2.2 image-to-video
     14B fp8 (high- and low-noise experts) with the lightx2v 4-step LoRAs,
     720p 81 frames at 16 fps, RIFE to 32 fps, ffmpeg to 1080p. Clearly better
     motion and faces; about 1.5–2× the time of Fast HD. Works on 24 GB cards
     (ComfyUI swaps the two experts).
   - **Mix**: the story writer marks each scene moving or not; still scenes
     are the picture with a slow camera zoom (seconds instead of minutes).
     Each scene has an **Animate** switch.

   Times shown in the page start as guesses and switch to this GPU's measured
   speed (`data/studio/speed.json`) after the first clips.

Limits: no lip-sync; consistency is good but not perfect; a refreshed start
frame can make a small visible change where two clips meet (softened by the
cross-fade). The MMS Urdu voice is CC-BY-NC 4.0
(non-commercial use only). Data lives in `data/studio/`, final videos in
`media/stories/`.

## Files in chat

The 📎 button in Chat (or drag & drop, or paste a screenshot) attaches:

* **code and text files** (.py, .js, .html, .css, .json, .md, .csv, …),
  **PDF** (text PDFs; scanned pages need a screenshot + vision model),
  **Word .docx** and **.zip** projects. The server extracts the text
  (`POST /v1/files/extract`); nothing is stored or executed. Zips skip
  `node_modules`, `.git`, binaries and secrets files such as `.env`.
* **photos / screenshots**, answered by a vision model (install
  *Qwen 2.5 VL 7B* or *LLaVA* from Model Hub → Vision).

One message can carry about 40,000 characters of file text (Ollama is started
with a 16k-token context to fit it). Anything longer is cut and the chip says
**cut to fit**, so the model is never told it saw a whole file when it did not.

## Build Studio

A dashboard panel for requesting scripts, websites, web apps, APIs and
automation tasks in natural language. Builds run through the agent planner in
isolated per-job workspaces and download as ZIP files from Project History
(`GET /v1/projects`, `GET /v1/projects/{job_id}/download`). Generated code runs
only inside the Docker sandbox; without Docker the files are delivered untested.

## Model library

The Models panel lists curated chat, image, video, audio and embedding models.
**Ollama models** are pulled through Ollama's API with live progress and are
usable in chat as soon as the pull finishes. **Hugging Face models** are
downloaded as snapshots into `models/huggingface/`; image/video models (FLUX,
Wan, HunyuanVideo, ...) need their own runtime such as ComfyUI before they can
generate anything. Gated repositories need `HF_TOKEN` in `.env`.
