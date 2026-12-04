# loom-router

`loom-router` fronts several `loom-serve` processes with one HTTP address.
It forwards each request to one instance and relays the response, streaming
server-sent events as they arrive. Placement keeps a conversation on the
instance that already holds its prefix, keeps sessions and checkpoints on the
instance that holds them, and sends a request only to instances that serve its
model. The router reuses the `loom-serve` HTTP transport, listener and signal
handling; it loads no models and opens no devices.

## Start the router

```sh
iree-bazel-run //loom/src/loom/tools/loom-router -- --config=router.json
```

The installed command is `loom-router --config=router.json`. The
configuration file is the only input; `--flagfile=path` and `--help` behave as
in `loom-serve`. Readiness is a JSON record on stderr, as `loom-serve` writes
one: `{"event":"ready","address":"127.0.0.1:8000","instances":2}`.
Interrupt and termination signals stop admission and cancel in-flight relays.

## Configure instances

This document routes between two tensor-parallel deployments on one host.
Instance `a` serves model `tp0`; instance `b` declares no models, so the router
learns them from its status reports:

```json
{
  "listen": "127.0.0.1:8000",
  "instances": [
    {"name": "a", "address": "127.0.0.1:8001", "models": ["tp0"]},
    {"name": "b", "address": "127.0.0.1:8002"}
  ]
}
```

`listen` uses the `loom-serve --listen` syntax: numeric `host:port`,
`[IPv6]:port` or `unix:path`. Each instance requires a unique `name` and an
`address` in the same syntax. Optional instance fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `models` | learned | Model IDs this instance serves. Omit to use the IDs its `/v1/status` reports. |
| `weight` | 1 | Relative capacity. Load and skew are divided by it. |

Optional top-level fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `max_skew` | 2 | Weighted pending-request excess of a conversation's home over the lightest other instance beyond which a small conversation moves. |
| `reprefill_tokens` | 4096 | Estimated conversation tokens below which moving is accepted. Tokens are characters divided by four. |
| `token_scale` | 8192 | Estimated in-flight prompt tokens weighing as much as one pending request. |
| `affinity_capacity` | 10000 | Conversations, sessions and checkpoints remembered; the oldest is evicted. |
| `timeout_ms` | 600000 | Inactivity limit on each instance socket operation and on a stalled client. |
| `cooloff_ms` | 10000 | Time a failed instance is skipped. |
| `probe_interval_ms` | 1000 | Interval between status probes; also bounds each probe. |
| `connections` | 64 | Simultaneous client connections, each with one forwarding worker. |

Unknown, duplicate, wrongly typed and out-of-range fields are rejected with the
field's name and, for instances, its index.

## Placement

Every probe interval the router reads `GET /v1/status` from each instance. An
instance that cannot be reached, or answers with anything but a status
document, is unhealthy until a later probe succeeds. A model is ready on an
instance when its registration is `ready` and its admission is `open`. An
instance's pending figure is the sum of its reported queued, active and held
requests plus the requests the router has sent it since that report began.
Without a report the router uses its own in-flight count.

A request names its model in the JSON body `model` field or the `X-Loom-Model`
header. Only instances serving that model are candidates; when none does, the
router answers 404 `model_not_found`. Among candidates, healthy instances
ready for the model are preferred. Requests without a model may go to any
instance.

`POST /v1/chat/completions` is keyed by its `X-Session-Id` header, or else by
the SHA-256 of its first system and first user message. A new key goes to the
instance with the lowest `(pending + tokens / token_scale) / weight`, ties to
the earlier instance. A returning key stays on its instance unless that
instance is unhealthy, or its weighted pending excess over the lightest other
candidate exceeds `max_skew` and the conversation is estimated below
`reprefill_tokens`.

Named state stays with the instance that created it. A request with
`X-Loom-Session` returns to the instance that last served that session and
does not move for load. `POST /v1/checkpoints/NAME` goes to the instance holding
its `X-Loom-Session`; on success the checkpoint is recorded there. Requests
carrying `X-Loom-Checkpoint`, `POST /v1/checkpoints/NAME/suspend` and
`DELETE /v1/checkpoints/NAME` go only to that instance; a successful delete
forgets it.

## Failures

The router tries the chosen instance, then the remaining candidates: healthy
first, then by load. A 429 or 503 is a refusal: the next instance is tried, and
if every instance refuses the last refusal is returned unchanged. Any other 5xx
or connection failure skips the instance for `cooloff_ms` and tries the next.
When nothing serves the request the router answers 502 naming each instance
and its failure. Hop-by-hop headers are not forwarded in either direction.
Responses are close-delimited, as `loom-serve` sends them; chunked instance
bodies are decoded before relay. WebSocket upgrades are not relayed.

`GET /router/status` reports each instance's health, in-flight requests,
pending figure, request, error and refusal counts, latest probe and models,
and the affinity size and capacity.

## Running as a service

[examples](examples) runs each `loom-serve` replica and the router as systemd
user units: the template [loom-serve@.service](examples/loom-serve@.service)
has one instance per replica, [loom-router.service](examples/loom-router.service)
fronts them, and [loom-service.sh](examples/loom-service.sh) starts, stops and
inspects them in order. The layout below has two replicas, `a` and `b`, served
by the router configured in [router.json](examples/router.json):

```text
~/.local/bin/loom-serve
~/.local/bin/loom-router
~/.config/systemd/user/loom-serve@.service
~/.config/systemd/user/loom-router.service
~/loom/router.json
~/loom/router.log
~/loom/a/env
~/loom/a/devices.json
~/loom/a/deploy-0.json
~/loom/a/loom-serve.log
~/loom/b/...
```

A replica is a directory under `~/loom` holding an `env` file. The unit runs
`loom-serve` in that directory, so relative paths resolve there. The file sets
the listen address and the remaining arguments; the address must match the
replica's `address` in `router.json`, and its `devices.json` names devices no
other replica uses:

```sh
LOOM_SERVE_LISTEN=127.0.0.1:8001
LOOM_SERVE_ARGS=--devices=devices.json --model=deploy-0.json --connections=256 --held_requests=128
```

The units run the binaries from `~/.local/bin`; systemd does not expand a
variable in the program path, so edit `ExecStart` to use another location.
Install and enable the units, and let them run without a login session:

```sh
mkdir -p ~/.config/systemd/user
cp loom-serve@.service loom-router.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable loom-serve@a loom-serve@b loom-router
loginctl enable-linger "$USER"
```

`systemctl --user disable loom-serve@a loom-serve@b loom-router` undoes the
enable. Run `daemon-reload` again after editing a unit.

```sh
loom-service.sh start
loom-service.sh status
loom-service.sh logs b
loom-service.sh restart
loom-service.sh stop
```

Without replica names the script acts on every directory with an `env` file;
with names it acts on those replicas only and leaves a running router up.
`start` first clears each unit's failed state and start-limit count, so a unit
that exhausted its restarts can be started again. `status` prints each unit's
`systemctl --user is-active` state, each replica's address and the model IDs its
`/v1/models` lists, then the router's `/router/status`; it uses `curl`, or
`wget` when `curl` is absent. `logs` prints the end of each log file.

The router is last up and first down. Started after the replicas, its first
probes find them; stopped before them, it sends nothing to a replica that is
shutting down. Each replica unit orders itself before the router, so systemd
keeps the same order when it starts or stops them together, and the script
starts and stops them in that order explicitly. The router keeps conversation
placement in memory, so restarting it places returning conversations anew.

A replica's stop timeout is ten minutes. SIGTERM stops admission and lets
accepted requests finish before `loom-serve` exits, which can take minutes with
long requests. A deployment with a `spill_directory` also writes its parked
conversations to disk at that point; a stop cut short by SIGKILL loses what is
not yet written.

To drain one replica, stop it alone:

```sh
loom-service.sh stop b
```

From SIGTERM on, `b` admits no new connection, so the router skips it for
`cooloff_ms` and sends the request to `a`; once its probes fail the router sets
`b` aside until a probe succeeds. New conversations go to `a`, and a
conversation that returns while `b` is down is prefilled again on
`a` and stays there. The other conversations of `b` keep their placement;
`loom-service.sh start b` brings `b` back, and with a `spill_directory` they
resume from the K/V it wrote to disk. Requests naming a checkpoint held by `b`
fail with 502 until it returns.

## Implementation and tests

[Configuration](configuration.h) decodes the document. [Policy](policy.h)
holds placement, conversation keys and status-report decoding;
[affinity](affinity.h) is the bounded key map. [Client](client.h) is a blocking
HTTP/1.1 exchange with one instance. [Router](router.h) owns the workers, the
prober and the relay. [Main](main.c) owns process startup and teardown.

```sh
iree-bazel-test //loom/src/loom/tools/loom-router/...
```

The router test runs the router in-process against stand-in instances on
ephemeral ports. It covers placement from reported load and weight, affinity
and skew, model routing, session and checkpoint holders, refusal and failure
fallback, cooloff, streamed relay and status.
