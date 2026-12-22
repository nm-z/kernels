# mux protocol

mux is the one process on a host that serves AI. Clients talk to it over HTTP. Everything AI on the
host — a model engine, a shim over another provider, an embedding server, a training or embedding job —
is a **service**: one process mux starts and stops itself, talking to mux over a Unix socket.

```
client (Codex, TUI, curl) ──HTTP──▶ mux ──unix socket──▶ service process (one per service)
                                      │
                                      ├── starts / stops every service (compose-style, mux.yaml)
                                      └── records every event (events.db)
```

**Shims.** "ai-mux" (the nm-z/ai-mux repo) is the name of the shims: the provider adapters (chatgpt, gemini, grok, …). A shim is a
`kind: shim` service that registers with mux over the Unix socket and speaks the shim side of this protocol (below), so it has no
HTTP server of its own; mux serves the clients. Everything else here, mux included, is "mux".

## Invariants

1. **A service is up exactly when its process is up and registered.** mux starts the process; the
   service becomes `up` when that process registers. If the process exits, the service is down. If a
   service is set down, its process and everything it started is killed: a model's weights are evicted,
   a shim's browser sessions (kwin-mcp and the rest) end with it.
2. **mux down means every service down.** Service processes run in systemd scopes bound to
   `mux.service`; when mux stops or dies, systemd stops them. Nothing serves AI outside mux.
3. **Only mux's own processes register.** A registration whose peer process is not in the scope mux
   started for that service is refused.
4. **The server sets the context window, sampling and budgets.** A client chooses only the model and the
   reasoning effort. Requests that set anything else that steers generation are refused (400; the one exception,
   `max_tokens` on the llama.cpp face, is below). The
   context window is broadcast (`/v1/models`, every stats event); filling it is handled by compaction.
5. **A service streams or it is dropped.** What each kind must stream is below. A service that ends a
   run or job without it is disconnected and marked `failed`.

## Services and the compose file

Each service is a folder `codex/services/NAME/` with its code and `service.yaml`; one process per service.

```yaml
# codex/services/qwen3.8-27b/service.yaml
kind: engine                       # engine | shim | embed | job
display: Qwen3.8-27B               # optional: the name web chat shows (see the llama.cpp face)
gguf: /data/models/qwen3.8-27b-q5/Qwen3.8-27B.Q5_K_M.gguf   # engine: tokenizer + chat template
ctx: 262144                        # engine, shim: context window broadcast to clients
efforts: [none, low, medium, high, xhigh]   # engine default; a shim takes every effort a client sends
vision: false
device: 4x Radeon Pro V340 (gfx900)   # the cards it needs, as lspci names them; without them it does not start
needs: {gpu: {kind: gfx900, dies: 4, memory_mib: 7699, alone: true}}   # what it takes while it runs (below)
command: [/usr/bin/julia, -t, "24", qwen3.8-27b.jl, --model, /data/models/qwen3.8-27b-q5/Qwen3.8-27B.Q5_K_M.gguf]
cwd: /data/models/q27
env: {JULIA_DEPOT_PATH: /data/julia-depot}
post_stop: [sh, -c, "for f in /sys/class/drm/card*/device/power_dpm_force_performance_level; do echo auto > $f; done"]
restart: on-failure                # or: no (jobs: no)
```

```yaml
# ~/.config/mux/mux.yaml — one per host
listen: 0.0.0.0:18100
socket: /run/user/1000/mux.sock
services_dir: /data/mux/services          # a checkout of codex/services
compat_listen: 0.0.0.0:18101                 # optional: the llama.cpp face (below) on its own address
compat_service: qwen3.8-27b                  # the service that face fronts
services:
  qwen3.8-27b: {up: true}                    # desired state; `mux up|down NAME` rewrites it
  bge-small:   {up: true}
```

The process gets `MUX_SOCK` and `MUX_SERVICE=<name>`. States: `down` · `starting` (running, not
registered yet) · `up` · `busy` · `failed` (exited or broke rule 5; `restart: on-failure` retries after
10 s, 20 s, 40 s … 5 min) · `done` (a job that finished).

### Where a service starts

mux ranks no machines. The dsh daemon of each machine knows what is free there and what is promised to whom
(nm-z/dsh, docs/placement.md), and mux asks the one of its own machine, over `$XDG_RUNTIME_DIR/nates-dsh.sock`.
`needs` in `service.yaml` is what it asks with, in dsh's words:

| field | meaning | when it is left out |
|---|---|---|
| `memory_mib` | main memory of its own, without files in the cache | dsh takes 1024 |
| `cores` | processors it keeps busy | dsh takes 1 |
| `gpu.kind` | the kind of card as dsh names it, `gfx900` for example | any |
| `gpu.dies` | how many dies; a card with two counts twice | 1 |
| `gpu.memory_mib` | graphics memory on **each** die | 0 |
| `gpu.alone` | nobody else may use these dies | false |
| `files`, `programs` | what must be there. mux adds `gguf`, `cwd` and the program of `command`, when they are full paths outside the service's folder | none |

A need counts until it is used, so write what was measured. A word that is not in this table is refused.

- **`up`** asks for a lease on any machine whose mux has the service. `?on=MACHINE` (`mux up NAME -on MACHINE`) names one.
  dsh picks, mux starts the service there and rewrites `up:` there. A service that only another machine's mux has can be
  started from here as well.
- **A service that is `up: true`** and starts by itself, after a crash or with mux, asks for a lease on its own machine.
  Without room it is `failed` and tries again like after any failure.
- **The lease ends with the process**, however that ends: mux binds it to the pid (`bind`).
- **Without room nothing starts.** `up` answers 409 with the reason and its numbers, and leaves `up:` as it is. `reason` in
  `/v1/services` keeps it.
- **When dsh does not answer** within 10 seconds, or is too old to give places, the service starts on its own machine and
  `no_lease` says why it has none. Before that mux looks for itself whether the cards of `device`, the files and the memory
  are there, and how much graphics memory is free where the driver tells the kernel (AMD). What others were promised it
  cannot know.
- **A service without `needs`** asks for no lease and starts on the machine it is asked on, when the cards of `device` are there.
- The process gets the dies of its lease as `DSH_GPUS`, their addresses on the bus with commas between them.
  `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` hide the others from it. `env` in `service.yaml` has the last word.

Between two muxes: each offers its services that have `needs` to dsh as `mux/NAME`, on its service socket, for the machines
of `fleet`. dsh leads a mux there with `connect` and says first who comes, `{"from":"MACHINE"}`. Then comes one line,
`{"op":"needs","service":NAME}` or `{"op":"up","service":NAME,"lease":ID,"gpus":[…]}`, and one answer with `ok` and `needs` or
`info`, or with `text`. An `up` without a lease is refused: leases come from the daemon of the machine itself, so only that
machine decides what starts on it.

## Service ↔ mux (Unix socket, one JSON object per line)

Every service first sends `register` with `service`, `kind` and the kind's fields; mux answers
`registered` (with `ctx` for engines and shims) or `error` and closes. `cancel {id}` from mux means stop
that run as soon as possible and then end it normally.

### engine: token ids in, token ids out

mux renders the chat template, tokenizes, detokenizes, splits reasoning from the answer and parses tool
calls; the engine only turns token ids into token ids.

| engine → mux | fields | when |
|---|---|---|
| `register` | `positions` (most it holds), `max_new` (most tokens a run makes), `slots`, `vision` | first |
| `prefill` | `id`, `done`, `total` | at least every 500 ms during the prompt, and at `done == total` |
| `tokens` | `id`, `ids` | as they are made |
| `stats` | `id`, `prefill_tps`, `decode_tps`, `idle_pct` (live) | at least every 500 ms while running |
| `done` | `id`, `prompt`, `generated`, `prefill_tps`, `decode_tps`, `idle_pct`, `stopped` | last |
| `error` | `id`, `message` | a run failed |
| `image` | `img`, `tokens` | reply to `image` |

| mux → engine | fields |
|---|---|
| `run` | `id`, `ids`, `max_new` (`min(ctx - prompt, engine max_new)`), `stop`, `images` (`[{img, at}]`) |
| `image` | `img` (hash), `bytes` (base64): encode and keep it for the next run that uses it |

Refused: unknown service, wrong peer, `positions < ctx`.

### shim: a provider over the network (another API, a web page driven through kwin-mcp)

| shim → mux | fields | when |
|---|---|---|
| `register` | `slots`, `vision`, `auto` (true for a route that picks among providers), optional provider `remaining`, `reset_time`, `tokens_served_today` | first |
| `route` | `id`, `trying` (the route(s) being attempted now, e.g. `["vertex/gemini-3-pro"]`), `failed` (ones given up on), optional `why` (one short reason a failed route, in order), optional `of` (the most attempts the shim makes for one request) | an auto shim: every time its choice changes |
| `model` | `id`, `model` (the model answering this run as its provider names it; an auto shim sends `ROUTE/MODEL`), optional `options` (what that model answers with: its reasoning level, its mode) | when the shim knows it, and again if it changes |
| `ttft` | `id`, `ms` | when the first token of output arrives |
| `delta` | `id`, `channel` (`reasoning` or `content`), `text` | as it streams |
| `tool_call` | `id`, `call_id`, `name`, `arguments` (JSON text) | each call |
| `capacity` | `remaining`, `reset_time`, `tokens_served_today` (provider-reported; each unavailable value is an empty string) | after registration and whenever provider facts change |
| `models` | `models` (every model the provider offers this account, as the provider names each; read from the provider, never written by hand), optional `model_info` (below) | after registration and whenever the list read changes |
| `desktops` | `open` (the browser desktops the shim has open now) | a shim that drives web pages: whenever the number changes |
| `health` | `broken` (what is broken at the provider in one line, or `null`) | a shim whose request met a changed page; `null` after an answer has passed |
| `done` | `id`, `input_tokens`, `output_tokens`, `total_tokens` (integer counts when reported by the provider) | last |
| `error` | `id`, `message` | |

Each `capacity` message replaces the shim's complete snapshot; include all three fields and use an
empty string when a provider does not expose one. Mux preserves these values without estimating or
aggregating them. It clears a shim's cached capacity when that shim disconnects or stops. A shim
sends no periodic keep-alive for capacity.

`model_info` holds what a client should know before it picks one of the models:
`{"MODEL":{"description":"text for a person","trains_on_prompts":true}}`, with an entry only for a model
that has something to say. `trains_on_prompts` says whether the model's maker trains on the prompts; leave
it out when that is not known. A route that picks among providers can read it. Each `models` message
replaces the names and `model_info` together.

A shim can withdraw its offer with `{"op":"models","models":[]}`. Its service
stays available for inspection in `/v1/services` with `withdrawn: true`, and
`/v1/models` omits it until the next nonempty list. A shim that has never
reported a list remains discoverable. Missing or null lists do not change
the last offer.

mux → shim: `run` with `id`, `messages` (chat form, system first), `tools`, `effort`, `images`, `model`
(the one of the shim's `models` a request for `SERVICE/MODEL` named; null when the request named
the service alone), `metadata` (the string entries of the request's `client_metadata`, `{}` when it
has none; Codex's `/reroute` sends the request again with `mux_reroute`, the `PROVIDER/MODEL` route
the user moved it off, which an auto shim reports to its router as a failed attempt).

The optional `session_id` on a shim run identifies a client conversation.
For Chat Completions and Responses, mux uses the first nonblank value from
`X-LLM-Mux-Provider-Session`, `client_metadata.thread_id` and
`client_metadata.session_id`. It also accepts the router's session headers
as fallbacks in this order, `X-Session-Id`, `Session_ID`, `Session-Id`,
`X-LLM-Mux-Session-Id`, `X-LLM-Mux-Conversation-Id`. Without one it omits
the field. A shim can
scope saved conversation state by provider and session. The client supplies
this key, so it carries no authorization. Use the distinct run `id` for
streaming and cancellation, including for simultaneous runs in one session.

### embed: an embedding server

| embed → mux | fields |
|---|---|
| `register` | `dims`, `max_batch`, `device`, `slots` (runs at once, default 1: a service that orders its own work, such as single texts ahead of batches, takes several) |
| `vectors` | `id`, `vectors` (one per input, in order) |
| `error` | `id`, `message` |

mux → embed: `run` with `id`, `texts`. Runs past the first may arrive before it ends (up to `slots`); answer each by its `id`.

### job: finite work (training, embedding a large set, a backfill)

| job → mux | fields | when |
|---|---|---|
| `register` | `title` | first |
| `progress` | `pct` (0–100), `detail` (what it is on) | at least every 10 s and on every change of `pct` |
| `finished` | `ok`, `message` | last; the process then exits (the service becomes `done`) |

### Weights that outlive the engine

Loading a model takes minutes; the process that did it may crash or be replaced any time. An engine can lay its weights
in **segments**, pieces of memory behind a descriptor (a dma-buf of a card's memory, or a memfd), and give mux a
descriptor of each. The kernel frees such memory when its last descriptor and its last mapping are gone, so it stays
when the engine ends, and the next engine maps it instead of reading the file.

mux keeps a service's segments while the service crashes, fails or is restarted (`mux restart NAME`). It drops them
when the service is set down, when mux ends, and when the service's next process does not name their keys.

The process connects to `MUX_SOCK` a second time, before it registers. It sends one JSON line at a time and waits for
the answer. A descriptor travels beside its line (`SCM_RIGHTS`). Any kind of service may do this, but only from the
process mux started.

| service → mux | fields | mux answers |
|---|---|---|
| `weights` | `service` | `weights` with `segments`: `key`, `on`, `bytes`, `sum` of each one it keeps |
| `keep` | `keys` (every segment this process will use) | `weights`, as above, once every other segment is dropped |
| `segment` | `key` | `segment` with `key`, and a descriptor |
| `put` | `key`, `on` (which card, in the engine's words), `sum` (its checksum of the contents), and a descriptor of the filled segment | `kept` with `key` |

After `error` (`message`) mux closes the connection. An older mux answers `weights` with `error`: load without it then.

What an engine has to do:

- Name in the key everything the contents depend on: the file (not only its path), the tensors and ranges, their
  places in the segment, the byte layout, the card. mux compares keys and understands nothing in them.
- `keep` before allocating: memory mux holds is taken memory, for this engine and for every other program.
- `put` a segment only when it is completely filled. A process that dies halfway leaves whole segments only.
- Check `sum` after mapping. A card's reset leaves the memory allocated and its contents lost.

`qwen3.8-27b.jl` does this (`load_engine`, with the client in `julia/Mux.jl`), one segment a layer and die.
`GET /v1/services` shows `weights` (`segments`, `bytes`) of each service mux keeps some for.

**Its place after a crash.** Kept weights are graphics memory in use, and the lease of a service ends with its process.
For a service whose weights it keeps, mux therefore asks dsh for the memory that is missing besides them, and with
`free_share` 0, since a die with weights on it is not nine tenths free. When dsh gives other dies, or refuses the
service twice in a row, mux drops the weights and asks for the whole need. So the weights can delay a start and never
prevent it.

HIP's own IPC handles (`hipIpcGetMemHandle`) are the same dma-bufs behind a socket of the exporting process. They are
not used here: with ROCm 7.2.4 the exporter keeps a libdrm reference to the buffer that `hipFree` does not drop, so
the memory of a dropped segment would not come back before the holder ends.

### any service: events

| service → mux | fields | when |
|---|---|---|
| `event` | `event` (its name), `data` (any JSON) | a change observers should see (a die paused for heat, clocks raised) |

mux records it and streams it as `service.event` (`service`, `event`, `data`) on `GET /v1/events` and `mux events`:
something waiting on a service subscribes to these (and to `service.state`, which says when it is up) instead of
reading its log.

### Request power measurements

An instrumented engine emits `dpm` with the mux run ID in `data.run` and
one entry a card, in an order that stays the same for a run, in
`dies` (PCI addresses), `force` (read back from
`power_dpm_force_performance_level`), `sclk` (the graphics clock's active
state in `pp_dpm_sclk`) and `top` (its highest state). State 0 is the lowest,
and a clock in deep sleep, which the driver lists as `S:`, counts as 0. A
failed reading goes in `data.error`. The phases in `data.phase` are

- `before` before the clocks are forced high
- `launch` immediately before the first kernel submission
- `running` after submission, first once every card has reached its highest
  state or 5 s have passed, then every 200 ms until synchronization
- `after` once every card is back at auto in state 0 or 5 s have passed

The clock follows the level with a delay: a Radeon RX 550 took 0.3 s from
state 0 to state 7 and 1.2 s back.

`Mux.powered` in `codex/julia/Mux.jl` does all of it for a Julia engine on amdgpu
cards: it forces the clocks high, sets them back however the run ends, and sends the
readings when the engine's environment has `KERNEL_DPM_TRACE=1`.

### The check that every engine passes

`cmd/dpm` has Codex ask the engine twice, the second time to cancel, and checks

1. before each request every die is at auto and in its lowest state,
2. the dies are forced high before the kernel is launched, and are in their
   highest state in every reading while it runs,
3. after the finished and after the cancelled request every die is at auto and in its lowest state,
4. a picture of Codex taken during each run shows the prefill or decode
   progress that the run's own stream had, read by OCR,
5. all of it ends within 230 seconds.

An engine without the readings fails it. Set `KERNEL_DPM_TRACE=1` in the engine's `env`.
In `codex`, on a machine with a Codex CLI that shows mux's progress,
Konsole, kwin-mcp, Tesseract, bubblewrap and a Codex model catalog, run

```sh
go run ./cmd/dpm -model qwen3.8-27b -dies 4 -out "$HOME/Scratchpad/dpm"
```

Each push to GitHub builds it too, for machines where nothing may be built:
`gh run download -R nm-z/kernels -n programs-tests` brings it as `dpm`.

Use a fresh directory for each run. It gets three pictures, the OCR text and the
readings of each request. The default mux origin is `http://127.0.0.1:18100`; `-mux`
selects another local mux and `-codex` another Codex. Codex runs in a private KWin
session with an empty project and few tools: the request takes under 3,000 positions, so that
it fits an engine that holds 4,096. Codex shows the progress until the answer's first letters arrive. An engine
that prefills faster than about 1,000 tok/s is seen in the decode, while it reasons: name an effort that
reasons with `-effort`. The default is the engine's lowest.

The private desktop is drawn on a graphics card too, and that wakes it: on a Radeon RX 550 it took 3% of the
card's time and kept the clock at auto off state 0. Where the desktop would be drawn on one of the
engine's cards, run the check on another machine and name the engine's mux with `-mux`. The same goes for any
other desktop on those cards during the check.

`codex/julia/test/card.jl` is an engine with no model that takes a real amdgpu card
through the same states, to try the check itself where no engine's cards are.

## Clients ↔ mux (HTTP)

| request | answer |
|---|---|
| `POST /v1/responses` | the OpenAI Responses API, streamed (SSE); engine and shim services |
| `POST /v1/chat/completions`, `GET /props` | the llama.cpp-compatible face for web chat, below |
| `POST /v1/embeddings` | the OpenAI embeddings API; embed services |
| `GET /health?model=NAME` | 200 when NAME accepts requests, 503 when disconnected or stopping, 404 for unknown models. Without a model, all enabled embedding services must be ready. A server with no embedding services reports liveness. |
| `GET /v1/models` | `{"data":[{"id","kind","ctx","efforts","models","model_info","vision","state"}]}`; `model_info` only where a shim reported it |
| `GET /v1/services` | every service: `name, kind, state, device, pid, ctx, slots, since, last, progress, log, reason, lease, no_lease, models, model_info`, `desktops` for a shim that has opened a browser desktop, and `broken` while a shim's provider does not work |
| `GET /v1/capacity` | each shim's `source, state, remaining, reset_time, tokens_served_today`; absent provider facts are empty strings |
| `POST /v1/services/NAME/up[?on=MACHINE]` | start it where there is room and rewrite mux.yaml there; the answer is the service, with `host` when it is on another machine; 409 with the reason when it is not started |
| `POST /v1/services/NAME/down` | stop it here (rewrites mux.yaml); its weights go with it |
| `POST /v1/services/NAME/restart` | end its process here and start a new one; its weights stay. 409 when it is down |
| `GET /v1/events?since=TS` | SSE: the recorded events since `TS`, then live ones (state changes, runs, stats, routes, job progress) |

Every event is also appended to `~/.local/state/mux/events.db` (SQLite: `events(ts, service, run, type,
json)`), the one place to look back at what ran.

`POST /v1/responses` accepts `model`, `input`, `instructions`, `tools`, `reasoning.effort`, `stream` and the
transport fields Codex sends (`tool_choice`, `parallel_tool_calls`, `store`, `include`, `prompt_cache_key`,
`text`, `client_metadata`, `service_tier`, `stream_options`). `temperature`, `top_p`, `top_k`, `seed`,
`max_output_tokens`, `presence_penalty`, `frequency_penalty`, `stop` and an effort not in the service's
`efforts` are refused with 400. Images are `input_image` parts with `data:` URLs. Function and custom
(freeform) tools both work. The stream is the Responses API's, with reasoning streamed as
`response.reasoning_text.delta` as it is generated, plus:

```
event: response.ai_mux.stats
data: {"type":"response.ai_mux.stats","phase":"prefill"|"decode","prefill":{"done":N,"total":N,"tps":X},"decode":{"tokens":N,"tps":X},"idle_pct":X,"ctx":N}
```

for engines, at least every 500 ms while running (live values, idle % of the run so far) and once with the final measured values; for
shims, `{"type":"response.ai_mux.stats","phase":"route"|"output","route":{"trying":[…],"failed":[…],"of":N},"ttft_ms":N,"ctx":N}`
on every route change and once at the first token.

`response.ai_mux.stats` is the one wire name that keeps its old spelling (`ai_mux`), for client compatibility (Codex reads it); mux's
other names, paths and variables are all `mux`.

## Compaction

The client keeps the conversation; the server owns the window. When a request's prompt would not fit in
`ctx`, mux answers 400 with `"code": "context_length_exceeded"`; a client compacts before that, from
the `ctx` it is given and the `usage` of each response.

To compact, the client sends a normal `POST /v1/responses` whose `input` is the conversation followed by
one `{"type":"compaction_trigger"}` item (Codex's remote compaction). mux has the model summarize the
conversation (dropping the oldest turns first if even that prompt does not fit) and answers with one
`compaction` item, `{"type":"compaction","encrypted_content": TEXT}`, where TEXT is opaque to the client
(mux's own encoding of the summary). The client replaces the compacted history with that item, keeping
whatever it retains after it (Codex keeps its recent user messages). In later requests mux expands a
`compaction` item into the summary at its place in the conversation.

## llama.cpp-compatible face for web chat

A web chat gateway (nm-z.com/chat's) polls each backend as it would a llama.cpp server and chats with it. mux
answers in that shape, from the same services, the same prompts and the same rules; nothing here changes
what `/v1/responses` does.

| request | answer |
|---|---|
| `GET /props` | `{"default_generation_settings":{"n_ctx":CTX},"modalities":{"vision":BOOL},"chat_template":"","model_path":GGUF}` for the compat service if it is up, else for the first engine that is up (the service name if it has no gguf); 404 if none |
| `GET /v1/models` | only on the compat listener: `{"object":"list","data":[{"id":"<display>.gguf","object":"model"}]}`, the one model named as llama-server names its GGUF (`display` of service.yaml, else the service name); listed whether or not it is up, which `/props` says |
| `POST /v1/chat/completions` | OpenAI Chat Completions, streamed or not, on an engine or shim; `model` is a service name or its display name (with or without `.gguf`), and without one the compat service |

`/props` and chat completions are on the main address too. `GET /v1/models` there stays mux's own (service names are the
ids clients send), so a client that can only be given host:port, as the gateway can, is given `compat_listen`, a second
address that serves only these three paths, in front of `compat_service`.

Chat completions follow rule 4 like `/v1/responses`: `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`,
`frequency_penalty`, `stop`, `n`, `logit_bias`, `response_format` and an effort not in the service's `efforts` are refused with 400.
**The exception:** `max_tokens` and `max_completion_tokens` are ignored, not refused, because the gateway hard-codes `max_tokens`
and the server owns the output budget (a run ends at `min(ctx - prompt, the engine's max_new)` with `finish_reason: "length"`); the llama.cpp
transport fields `cache_prompt` and `stream_options` (usage is always sent) are ignored too. The effort is `reasoning_effort` or
`effort`, by default the middle of the service's `efforts`. Messages (system, developer, user, assistant, tool; content a string or
parts, images as `image_url` `data:` URLs) and tools go in the OpenAI chat shape and are folded into the same chat template as
`/v1/responses` input; an assistant message's `reasoning_content` is kept. A prompt that does not fit is a 400
`context_length_exceeded`.

The stream is plain chat completions, `data: {…}` lines and `data: [DONE]`, with no event names: a first chunk with
the role, `delta.reasoning_content`, `delta.content` and `delta.tool_calls` (each call whole, with its `index`) as they are made, then one
chunk with an empty delta, `finish_reason` (`stop`, `tool_calls`, `length`), `usage` and the final `timings`. A run that fails after the
stream began ends with `data: {"error":{…}}` and `[DONE]`.

`timings` is llama.cpp's object, which web chat reads for its speeds. For an engine, every `response.ai_mux.stats` update (so at most every
250 ms and at least every 500 ms) is also a chunk with an empty delta, `finish_reason: null` and
`"timings":{"prompt_n","prompt_per_second","predicted_n","predicted_per_second","cache_n":0}` (plus `idle_pct` when the engine has one), from the
same numbers: while the prompt runs `prompt_n` is the positions done so far, `prompt_per_second` the live prefill tok/s and the `predicted_*`
are 0; during generation `prompt_n` is the prompt, `prompt_per_second` the prefill tok/s, `predicted_n` the tokens made so far and
`predicted_per_second` the live decode tok/s. The last chunk carries the engine's final measured values in `timings` (`prompt_n` the prompt
tokens, `cache_n` those the engine already had, `predicted_n` the tokens made, both speeds, `idle_pct`) with `prompt_ms` and `predicted_ms`
derived from them, next to `usage`; a `stream:false` answer has the same `timings` next to `usage`. A shim has no such numbers, so its
stream has no `timings`; after 10 s without a chunk it gets an empty-delta chunk instead of an SSE comment.

On an engine chat stream, `"return_progress":true` also requests chunks
with `"choices":[]` and a `prompt_progress` object. `total` counts the full
prompt, `cache` the reused prefix, `processed` the prefix plus positions run,
and `time_ms` the elapsed milliseconds since dispatch. These updates come
from engine prefill reports at least 500 ms apart. A short prompt may have
just one update. Final usage contains the completed counts.

Engine Responses usage reports the mux-measured input and generated counts, their sum as `total_tokens`, prefix reuse as
`input_tokens_details.cached_tokens` (`prompt_tokens - prefill.total`), and the mux-measured reasoning count. Shim usage includes only
the integer counts its `done` message reports; absent counts and token-detail objects are omitted rather than sent as empty strings.
