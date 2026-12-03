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
