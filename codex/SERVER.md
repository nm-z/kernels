# Running mux

mux (PROTOCOL.md) is the one process on a host that serves AI. Everything AI here is a **service**: a
process mux starts and stops itself (an engine, a shim, an embed server, a job) that registers over a
Unix socket. Clients use HTTP.

    cd codex && go build -o bin/mux ./cmd/mux && go test ./...

## Services and the host file

`services/NAME/service.yaml` (+ the service's code): `kind` (`engine|shim|embed|job`), `display` (the name web chat shows), `gguf` (engines:
tokenizer + chat template), `ctx`, `efforts`, `vision`, `device`, `command`, `cwd` (default: the folder),
`env`, `post_stop`, `restart` (`on-failure`: 10 s, 20 s … 5 min; jobs default to `no`).
`device` names the graphics cards the service needs, with their number (`4x Radeon Pro V340`). A registered service
that reports its device is listed with that. For any other, mux looks for the cards on the PCI bus under the names of
`pci.ids`, and lists `missing: …; here: …` when they are not all there. A text that names no card is shown as it is.
`needs` says what the service takes while it runs (PROTOCOL.md, "Where a service starts").
`~/.config/mux/mux.yaml` (example: hosts/sentry.yaml): `listen`, `socket`, `services_dir`,
`services: {NAME: {up: bool}}`, and for web chat `compat_listen` + `compat_service` (a second address that serves only
the llama.cpp face of one service: `/v1/models`, `/props`, `/v1/chat/completions`). The process gets `MUX_SOCK`, `MUX_SERVICE`, `MUX_SERVICE_DIR`.
A service that breaks rule 5 is killed and `failed`: an engine run without prefill lines, stats lines or its
measured `done`; a shim delta before `ttft` (or an auto shim without `route`); wrong embed vectors; a job with
no `progress` for 12.5 s or a `pct` outside 0-100. A shim's `run` has `messages` (chat form; images are
`{"type":"image","img":HASH}` parts), `tools`, `effort`, `images` (`[{img, mime, bytes(base64)}]`).

## Service unit

For the ChatGPT web shim, [hosts/engi.yaml](hosts/engi.yaml) shows a
single-service host. It reads the
[maintained service definition](https://github.com/nm-z/ai-mux/blob/main/config/mux/services/chatgpt/service.yaml)
from the ai-mux checkout. That checkout supplies `llm-mux-chatgpt` and
the shim uses kwin-mcp for the isolated browser. When the host already
uses that services directory, keep its existing entries and enable
`chatgpt` in the same `services` map.

    install -m755 bin/mux ~/.local/bin/mux
    install -Dm644 mux.service ~/.config/systemd/user/mux.service
    systemctl --user daemon-reload && systemctl --user enable --now mux && loginctl enable-linger $USER

Each service runs in `mux-<name>.scope` (`systemd-run --user --scope`, `BindsTo=mux.service`): stopping
mux stops every service, `down` stops the scope and runs `post_stop`, only a process in the scope may
register. A dev run outside systemd uses process groups (`MUX_SUPERVISOR=systemd|plain`, `MUX_UNIT`).

## CLI (finds the daemon through `-f FILE`'s `listen`, default the file above, or `MUX_URL`)

    mux serve [-f FILE]         the daemon
    mux ps                      every service: kind, state, pid, last run or job progress
    mux up NAME [-on MACHINE]   start it where there is room, or on MACHINE; rewrites `up:` there (re-runs a done job)
    mux down NAME               stop it on this machine; rewrites `up:`
    mux restart NAME            a new process of a service that is up here; the weights mux keeps for it stay
    mux events [-since TS]      recorded events since TS (RFC 3339 or Unix seconds), then live

When `up` starts nothing it ends with 1 and says why with the numbers, and `mux ps` shows the same under its table. A
service that runs without a lease has a line there too: `sentry/qwen3.8-27b: no lease, dsh: there is no op place`.

## Logs and events

`~/.local/state/mux/<name>.log`: the service's stdout and stderr plus mux lines for each start, stop and
exit code (`log` in `GET /v1/services`). `~/.local/state/mux/events.db`: SQLite `events(ts, service, run,
type, json)`, every event. One mux writes to it, and holds `events.db.lock` meanwhile: a second one on the same
file ends at its start and names the file. Give a test instance a state folder of its own with `XDG_STATE_HOME`.
When events do not get into the file, mux's log says how many since its start: at once, then at
most once a minute, and at its end.
mux's own log: `journalctl --user -u mux`.
