# Serving HTTP profiles

All TCP and Unix listeners expose the same catalog and HTTP endpoints.
Inference requests select a registered deployment through the `model` field
in JSON or multipart form data. An omitted field returns 400. An unregistered
name returns 404. Deployment names come from [model documents](model-documents.md).

The text, image, embedding, speech and transcription profiles use familiar
OpenAI response shapes, but are not the entire OpenAI API. Each profile describes
the fields it consumes and the options delegated to the model. Chat requests
accept additional fields so clients can send metadata and model-specific
extensions. Acceptance alone does not establish that an option affects
generation. The server has no built-in authentication or TLS termination.

## Request framing

Request bodies accept either `Content-Length` or HTTP/1.1
`Transfer-Encoding: chunked`. Supplying both rejects. Chunked transfer is decoded
incrementally into the same bounded request body; the complete request is
validated before routing. `--request_body_bytes` bounds decoded body bytes,
independently of bounded HTTP/chunk framing and multipart metadata. This permits
upload clients that do not know the body length in advance; it does not turn an
inference endpoint into a continuing microphone-input session.

Multipart fields retain their names, ordering and binary contents through
request ownership. Consumers use those parsed fields without interpreting MIME
boundaries again. Part order does not control routing. Unsupported transfer
encodings, ambiguous framing and malformed/truncated multipart bodies reject.

Model registration, variant staging, voice upload, and transcription accept
`multipart/form-data`. JSON-only endpoints return HTTP 415 for a well-formed
multipart body before selecting a model or waiting for admission.

A client can send `Expect: 100-continue` and wait before uploading a body.
The server replies `100 Continue` when it accepts the headers and is waiting for
the first body bytes. It routes the request after the complete body arrives.

## Discovery and administration

| Method and path | Input or result |
| --- | --- |
| `GET /healthz`, `GET /readyz` | The server is accepting management requests, including on an empty catalog. Returns `{"status":"ready"}`. |
| `GET /health`, `GET /v1/health` | Returns `{"status":"ok"}` when a prepared deployment accepts HTTP inference, or HTTP 503 while none do. |
| `GET /ready`, `GET /v1/ready` | The same inference readiness check. Returns `{"status":"ready","model":"name"}` for a single eligible deployment and `{"status":"ready"}` for several. |
| `GET /v1/models`, `GET /models` | Lists prepared deployments with their input/output modalities and a `loom` capability object. |
| `GET /v1/models/{id}`, `GET /models/{id}` | Returns one deployment's catalog entry. Encode the model ID as a URL path segment, for example `team%2Fscout` for `team/scout`. |
| `GET /v1/status` | Every registration, progress, errors, admission, scheduler state, work counters, and shared server resources. Source diagnostics require `manage`. |
| `POST /v1/models/register` | Complete model document, optionally with uploaded source files; HTTP 202 accepts registration intent. |
| `POST /v1/models/drain`, `POST /v1/models/undrain` | `{"model":"name"}`; HTTP 200 acknowledges the gate change. |
| `POST /v1/models/trim` | `{"model":"name"}` releases eligible idle weights while preserving admission and sessions. HTTP 202 begins release, 200 means already cold, and 409 describes a conflict. |
| `POST /v1/models/unregister` | `{"model":"name","mode":"drain"}`; mode may instead be `"abort"`; HTTP 202 accepts removal. |
| `POST /v1/models/activate`, `POST /v1/models/deactivate` | `{"model":"name","component":"primary"}`; HTTP 202 accepts a residency operation on a healthy drained registration. |
| `POST /v1/models/pin`, `POST /v1/models/unpin` | Same component selector; HTTP 200 changes parameter eviction policy. |
| `GET /v1/models/variants` | Native executable inventory or one candidate's retained compilation diagnostics. |
| `POST /v1/models/variants` | Stage native providers against a ready base without selecting them. |
| `POST /v1/models/variants/select` | Select a ready candidate with expected-current protection. |
| `POST /v1/models/variants/remove` | Remove an unused terminal candidate. |
| `POST /v1/pools/trim` | `{"pool":"interactive","target_bytes":0}` selects an explicit pool; HTTP 200 schedules eligible reclamation and returns that pool's current resource accounting. |
| `POST /v1/devices/trim` | `{"device":"gpu"}` prunes unused compiled generations on that device without trimming any pool. Live model catalogs retain their compiled products. |
| `GET /metrics` | Prometheus text counters and ownership gauges. |
| `GET /logz`, `GET /logz/stream` | Bounded JSONL polling or SSE with independent cursors. |
| `GET /v1/requests`, `GET /v1/sessions` | Bounded live owner inspection; sessions require a retained-text service. |

If a pool or device trim succeeds but the server cannot format its accounting,
the HTTP 500 error says the trim was accepted. `GET /v1/status` returns current
resource accounting.

When a request selects a model by ID and the registry has no match, the server
returns HTTP 404 with `error.code` set to `model_not_found`. A client can
refresh `GET /v1/models` to choose an available deployment.

Prepared but drained or weight-evicted models remain discoverable.
Clients can select a deployment through `architecture.input_modalities` and
`architecture.output_modalities`. These report the same capabilities as the
top-level modality arrays. Decision models advertise `"decisions"` in the
architecture object and `"decision"` in the top-level array.
`created` is the registration timestamp; `owned_by` is `"local"`.
`loom.kind`, optional `loom.endpoint`, and `loom.tokenize` describe the deployment
role, HTTP inference route, and loaded tokenizer. Native-only activity models
omit `loom.endpoint`; HTTP inference requests to them return 404. Management and
tokenizer utilities remain available according to their normal capabilities.
Text also reports the deployed `context_length`, the largest selectable output
budget in `limits.max_output_tokens`, and the preset in
`limits.default_output_tokens`. The input and the generated reply share the
context window.
`loom.input_tokens:true` advertises exact prepared-chat input counting.
Speech models can advertise [ordered speaker selection](#speech-synthesis)
and a `context_length` in model positions.
Capabilities do not establish learned quality or support for every optional field.

In `/v1/status`, each model's `loom.counters` contains cumulative request
outcomes, input and output tokens, and completed batches. Values are decimal
strings. A model without counters reports JSON null. Use differences between
snapshots of the same `server.identity` and model incarnation to compute rates.
`server.time_ns` is the decimal-string timestamp of the snapshot in nanoseconds,
and `server.identity` matches the observation stream's server ID.

On an `observe` listener, model and component errors identify the failed
operation and its numeric code. Compilation reports include work and severity
totals and count all diagnostics as omitted. A `manage` grant also exposes
available configuration and management errors and retained compiler diagnostics
in status and control responses.

Inference replies can explain a rejected input or an error translating that
request's generated text. When the cause belongs to the host or a batch,
the reply gives the operation or status code. For example, a batch can fail
model specialization even when each input is valid. The same policy applies
when the inference listener also grants management access.

Prepared text models declare `reasoning` explicitly. Models with an effort
selector also publish `supported_reasoning_levels` and
`default_reasoning_level`, the policy used when a request omits reasoning
controls. For example, a Qwen policy can advertise:

```json
{
  "reasoning": true,
  "supported_reasoning_levels": ["none", "low", "medium", "xhigh"],
  "default_reasoning_level": "none"
}
```

These are fields of each `/v1/models` row, not server-wide settings. An absent
declaration means unknown; `reasoning:false` means the model does not support
reasoning. Accepted aliases need not appear as distinct levels. Discovery
reflects source policy without inferring capabilities from the model name.

Residency controls default to `component:"primary"`. A text deployment with an
image-input component also accepts `component:"image"`; an image-generation
deployment's normal computation is still `primary`. An undeclared component
returns 404; an invalid selector returns 400. Drain and unregister apply to the
whole registration and do not accept a component selector.

[Operation](workflows/operate-model-server.md) specifies asynchronous control
completion, conflict and overload behavior. [Observation](workflows/observe-model-server.md)
specifies model selection, cursors, SSE resume and inspection pagination.

### Native executable variants

A prepared service supporting native updates reports
`loom.variants:{"selected":12,"count":2}` in model discovery and status.
Text, sequence, image, embedding and decision services enable this capability through
nonzero `variant_capacity`. Disabled or custom services without the capability
return 501. A registration must have a healthy prepared service; drained
admission is permitted, removal is not.

`GET /v1/models/variants` with `X-Loom-Model: scout` and an empty body
selects the variant inventory for `scout`. Without the header, the same URL
looks up a deployment named `variants` in the model catalog.
The inventory response contains `object:"list"`, `model`, `selected`, `count`, `offset`, `data` and
`next_offset`. Optional `X-Loom-Offset` selects a zero-based index; each page
contains at most 64 entries in creation order. This is live inventory, not a
stable snapshot across concurrent removals. Instead, `X-Loom-Variant: 13`
selects one full record, including compilation diagnostics. The variant and
offset headers are mutually exclusive.

Staging accepts:

```json
{"model":"scout","base":12,"base_directory":"/srv/models/scout/candidate","sources":["config.loom","advance.loombc"],"wait":true}
```

`base` identifies a ready choice in this registration. It asserts that the
new providers preserve its resource contract; it does not merge in the base's
providers. `sources` supplies the complete native provider set. With a JSON
request, relative paths require an absolute `base_directory`; otherwise paths
must be absolute. Files are read by server-side compilation workers. A multipart
request instead supplies an immutable source package, described below.
`prepare`, `control` and other model fields reject.

Omitted or true `wait` completes the HTTP request after JIT with 200 for ready
or 422 for failed compilation. False returns 202 after accepting construction.
Both responses contain `selected` and `variant`. A variant record contains
`object:"variant"`, `id`, `base`, `phase` (`compiling`, `ready` or `failed`) and
`users` (explicit consumer references). Terminal failures retain an `error`
with code/message. Detailed records also include available `compilation`
evidence. Its `stage_duration_sum_ns` sums overlapping stage intervals, as
defined in [preparation timing](workflows/observe-model-server.md#read-preparation-timing).
Staging never changes the preferred choice, including when JIT fails.

Selection accepts `{"model":"scout","variant":13,"expected":12}`. The request
completes at the service's safe execution boundary and returns
`{"selected":13}`. A stale expected ID, pending selection, compiling/failed
candidate or candidate from another registration rejects without switching.
Selection failure leaves the previous preference intact. Query inventory after
an error or interrupted connection to inspect the actual preference.

Execution replacement preserves preparation/control VM programs, stage
declarations and specialization values, parameter placement, and retained state.
It can replace command programs and their reachable kernels, or direct-dispatch
implementations including resident pipelines. It does not rerun weight
preparation. Text selects between retired epochs; embedding and decision
services select outside their active cohort; image services finish the whole
image and CPU encoder before selection. Prepared but unsubmitted work may use
the new execution because its request/result layout is unchanged. Image command
part counts and transient requirements may change without relinking the control
VM. Changing preserved model contracts requires a new registration.

Removal accepts `{"model":"scout","variant":12}` and returns `{"removed":12}`.
Compiling or consumer-retained entries cannot be removed. Missing entries return
404; conflicts return 409; exhausted pool or management-observation credit
returns 429. Unknown, duplicate or wrongly typed fields return 400.

IDs never recycle within the server process, including after unregister/register.
They are not persistent identifiers across restarts. Compilation results remain
until explicit removal or model retirement. Disconnect withdraws the reader,
not accepted compilation or selection. Unregister withdraws waiting compilation
readers with 410 while still joining the compiler's actual model ownership.

### Uploaded source packages

Registration and native staging also accept `multipart/form-data`: exactly one
`request` part contains the same JSON as the corresponding endpoint, and repeated
`file` parts carry programs and metadata. Each file's `filename` is a
case-sensitive UTF-8 path inside the package, not a server filesystem
destination. The request filename defaults to
`request.json`; its directory is the base for relative source references.

For a local `candidate.json` containing
`{"model":"scout","base":12,"sources":["config.loom","advance.loombc"]}`:

```bash
curl --fail-with-body \
  http://127.0.0.1:8080/v1/models/variants \
  -F 'request=@candidate.json;type=application/json;filename=model/candidate.json' \
  -F 'file=@config.loom;filename=model/config.loom' \
  -F 'file=@advance.loombc;filename=model/advance.loombc'
```

Package filenames use `/` separators and contain no empty, `.` or `..`
components, absolute paths, backslashes, drive prefixes or control characters.
Authored relative references may use `..` to reach a shared provider inside the
package, but cannot escape its root. Missing members fail without falling back
to server-local files. Explicit absolute source paths still name server-local
providers, so an upload may combine changed files with existing local inputs.
Filenames are literal UTF-8, not URL-decoded.

Parts may arrive in any order; duplicates and malformed/truncated bodies reject
before registration or staging. File bytes are retained in memory independently
of the request connection, including binary `.loombc`. Native staging releases
its source ownership after constructing independent executables and copied
diagnostics. Registration retains the package until the model retires, including
when `admission:"drained"` defers preparation. These are code packages, not
checkpoint transfers or a persistent package catalog.

For `POST /v1/models/register`, the `request` part is the complete
[model document](model-documents.md). Relative `prepare`, `control`, native
providers, tokenizer metadata and source-declared weight-preparation policies
resolve inside the package. An image or finite model's relative asset directory
also applies within that namespace when loading metadata. Absolute locators
still explicitly select server-local files.

Parameter checkpoint bytes always use the server filesystem, independently of
the package namespace. An absolute `base_directory` in the model document binds
relative checkpoint paths there; it does not redirect relative code or metadata
away from the package. For example, `checkpoint:"."` or `assets:"."` can let a
model read uploaded tokenizer metadata while its source-declared weight files
resolve under `base_directory:"/srv/checkpoints/model"`.

The complete multipart body must fit `--request_body_bytes` with either
content-length or chunked framing. This endpoint loads executable code and has
the same trusted-network boundary as model registration.

## Text generation

### Chat completions

`POST /v1/chat/completions` requires a registered text model ID and at least one
message. `GET /v1/models` lists the deployment IDs accepted by the server.

```json
{
  "model": "scout",
  "messages": [{"role":"user","content":"What is 2+2?"}],
  "stream": true,
  "stream_options": {"include_usage": true},
  "max_tokens": 16,
  "temperature": 0
}
```

Omitted, false or null `stream` selects one `chat.completion` JSON response with
the complete assistant message, finish reason and usage. `stream:true` selects
incremental `chat.completion.chunk` SSE events. `stream_options.include_usage`
adds a final usage-only chunk when streaming; null or omission leaves it off.
`stream_options` has no effect on a nonstreaming response, and additional members
such as `include_obfuscation` are ignored. Both modes use the same generation
and retained-session path.

After sending a complete request, a client can shut down its write direction
(`SHUT_WR`) and keep reading the response. During a quiet interval the server
may send the HTTP version and its following space before deciding the status
code, or a comment between events on an open SSE stream. These bytes do not
count as model output. A listener with only one send slot reserves it for the
response and skips the early write.

These bytes can elicit a TCP reset if the client closed its socket entirely.
After input EOF the server listens for native indications that it can no
longer send. A transport failure removes queued work and releases an active
row once its outstanding model work retires.

FIN alone cannot establish that the reader has gone away. Windows may
report a reset after FIN only on the next write. If the reader leaves after
the early prefix, a non-streaming request can finish generating before the
server learns of the loss. On any platform, a peer or proxy that keeps
acknowledging data can hide the loss of its reader. Input EOF sets no
deadline on the reply.

`max_completion_tokens` sets the output limit. If it is absent or null,
`max_tokens` applies. If both are absent or null, the server uses the smaller of
the deployment default and the output that fits after the complete input,
including retained history.
When both have values, `max_completion_tokens` takes precedence. The selected
limit must be an integer from 1 through 2147483647 and fit the deployment's
context and output allowance.
The limit counts selected tokens, including terminal EOS when generated, so
completion-token usage can exceed the number of visibly decoded tokens.
An oversized prompt or an explicit output limit that exceeds the remaining
context returns HTTP 400. The combined-budget diagnostic reports input tokens,
`max_tokens`, required stored tokens, and capacity. The last selected output
token does not need another stored position. A source input check may reject
earlier, before the full input count is available.

Chat and raw completions return HTTP 400 if the model prepares zero input
tokens. Empty chat content can still be valid when the model's template
supplies a token.

### Raw text completions

Every generative text deployment also accepts `POST /v1/completions`. The route
selects the request and response protocol for that request; it does not change a
server-wide mode, the deployment's primary chat endpoint, or concurrent chat
and multimodal requests. A raw request requires the same deployment `model` and
a string `prompt`:

```sh
curl -N http://localhost:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "scout",
    "prompt": "Complete this exact prefix: ",
    "stream": true,
    "stream_options": {"include_usage": true},
    "max_tokens": 16,
    "temperature": 0
  }'
```

The prompt is tokenized exactly as supplied. Loom does not add roles, a chat
template, tool declarations, media, or generation framing. Prompt arrays and
token-ID arrays reject; `/v1/sequences` is the separate known-token protocol.
Raw completions are stateless and reject `X-Loom-Session` and
`X-Loom-Checkpoint`. Exact prompt prefixes can still use the deployment's
prefix cache, and `usage.prompt_tokens_details.cached_tokens` reports only the
prefix actually reused.

Omitted or false `stream` returns one `text_completion` JSON object containing
the decoded `choices[0].text`, finish reason, usage, and timings. With
`stream:true`, Loom emits incremental `text_completion` SSE choices as decoded
text becomes available, followed by a terminal choice and `[DONE]`. One choice
may contain text from several selected tokens, and a token producing no decoded
bytes produces no content choice. `stream_options.include_usage:true` adds the
same final usage and timing fields as chat streaming in a raw-completion event.
Chunk count and decoded text length are not token counts.

Raw decoding preserves model-emitted special or channel-marker spellings. The
terminal EOS token is the exception: it counts toward completion usage, but its
tokenizer spelling is not returned as content. Normally the terminal choice
ends the request with `finish_reason:"stop"`.
`ignore_eos:true` instead consumes EOS and continues the same request until its
output limit. It requires an explicit positive `max_tokens`; completion then
ends with `finish_reason:"length"`. This control is request-local and cannot
change another user's completion or chat behavior.

If `max_tokens` is omitted, the deployment default and remaining context select
the output limit as for chat. Sampling, `stop`, and other source-owned fields
remain in the complete request body. The model package defines which ones it
consumes. Native acceptance does not add host-side stop-string matching or
claim an effect for an ignored field.

### Usage and request timings

Every successful nonstreaming chat or raw completion includes `usage` and
`timings`.
Streaming reports them together on the final usage-only chunk when
`stream_options.include_usage:true`; intermediate chunks contain no timings.
SSE events, data fields, writes, and decoded text fragments are transport
boundaries, not token boundaries. Use the final token counts and request
timings for measurement rather than inferring work from transport chunks.

The compatibility timing fields are host-observed model-service intervals in
milliseconds. They are not device kernel durations. They include batching and
scheduling gaps while the request owns service capacity, but exclude final
response encoding and transport publication. Queueing before admission is
reported separately.

| Field | Meaning |
| --- | --- |
| `queue_ms` | Time from model-protocol receipt until service admission. |
| `cache_n` | Prompt tokens reused from retained device state. |
| `prompt_n` | Uncached prompt tokens consumed by completed prefill work. `prompt_n + cache_n` equals `usage.prompt_tokens`. |
| `prompt_ms` | Service admission through the first host-observed completion group containing selected output. |
| `prompt_per_second` | `1000 * prompt_n / prompt_ms`, or zero when the interval or token count is zero. |
| `predicted_n` | All selected output tokens, using the same EOS-inclusive count as `usage.completion_tokens`. |
| `predicted_ms` | First through last distinct host-observed selected-output group. |
| `predicted_per_second` | `1000` times the selected outputs after the initial observed group divided by `predicted_ms`, or zero when no measured decode interval exists. |
| `draft_n` | Source-reported speculative candidates, present with `draft_n_accepted` only when nonzero and known for the whole request. |
| `draft_n_accepted` | Candidate inputs accepted by target verification. |

The initial completion group can contain several selected tokens when the model
pre-issues continued work before host observation. All of those tokens share
the prompt boundary and are excluded from the decode-rate numerator. Therefore
`predicted_per_second` is deliberately not `predicted_n / predicted_ms`. A
request completing in one group reports zero `predicted_ms` and zero decode
rate. Unknown speculative proposal counts omit both draft fields instead of
reporting zero.

Future device-side observability uses additional fields with explicit device
semantics. It does not redefine these request-observed compatibility values.

`temperature`, `top_p`, `top_k` and `seed` are numeric request fields interpreted
by the model's source policy. Omission uses source-defined deployment defaults;
unsupported values reject before admission. The server carries the validated
policy to the model program without reading logits back to the host. Supported
sampling algorithms and value ranges belong to the model package.

Sampling is separate from thinking: the boolean `enable_thinking`, string
`reasoning_effort`, and `model_options` object are passed to source chat policy,
which validates their meaning and renders the model's framing. Supported effort
levels, aliases, and omitted-control defaults belong to the model package;
unsupported or contradictory controls reject before admission. Reasoning-aware
models return `reasoning_content` separately from answer `content`, in both SSE
deltas and complete messages.

`preserve_thinking` and `chat_template_kwargs` also pass to source policy. The
model package defines which controls it consumes, their types, and how top-level
and nested spellings combine. Native admission interprets only transport and
resource controls; other request fields remain intact for the model program.

### Request compatibility

Additional members in request, message, supported content-part, image/video
descriptor, and tool-call history objects do not cause rejection. The complete
original request remains available to the model program. Required values,
supported content types, and the types and bounds of consumed fields are still
checked: an unknown content type is an error rather than a silently omitted
part of the prompt. Spell native field names literally. A JSON escape in a
native key, or a duplicate native key even when the first value is null,
causes a request error. These rules leave model-specific extensions and the
contents of function arguments to the model program.

Optional native controls accept null as omission. This includes `tools`, output
limits, `stream_options`, `media_io_kwargs`, image `detail`, and optional message
fields such as `reasoning_content` and `tool_calls`. Source-owned sampling and
template options use the model package's defaults and validation rules.

| Request fields | Behavior |
| --- | --- |
| `model`, `messages`, `stream`, output limits, `stream_options.include_usage` | Native routing, input preparation, response framing, and resource limits. |
| `tools`, `tool_choice`, `parallel_tool_calls`, template and sampling options | Passed to the model program; supported behavior belongs to its package. |
| `stop`, `presence_penalty`, `frequency_penalty`, `response_format` | Passed to the model program. Native acceptance does not promise stop-string matching, penalties, or constrained output. A policy that does not consume them ignores them. |
| `n`, `logprobs`, `top_logprobs` | Accepted and passed through. The native chat response currently contains one choice and `logprobs:null`. |
| `user`, `metadata`, `store`, and other unconsumed extensions | Accepted without a native effect; available to model policy. `store` does not create a retrievable completion archive or control session/prefix caching. |

Clients can send familiar defaults such as `n:1`, `stop:null`, `logprobs:false`,
zero penalties, and `response_format:{"type":"text"}` without a native
unsupported-field error. Model documentation specifies which non-default
options affect generation. Model configuration and administration endpoints
retain their own documented schemas.

### Tools and output

`tools` accepts up to 4096 entries. The catalog, `tool_choice` (including
`"required"` and named-function objects), parameter schemas, and metadata such
as `strict` pass through to the model program. They are not a native execution
allowlist or a promise of constrained generation. Model-specific prompting and
sampling determine how choices affect generation. The server returns generated
calls without checking their names against the catalog or rejecting them based
on `tool_choice`. Null or omitted `tools` supplies an empty catalog.
The source policy owns tool grammar, safe output boundaries and canonical
history. Generated calls become structured `tool_calls`; the server never runs
the tools. Argument strings are opaque at the HTTP boundary: unknown functions,
missing or extra arguments, duplicate members, and even invalid argument JSON
can reach the client. The harness validates arguments and permissions before
execution, then returns either a result or a validation error as a `role:"tool"`
message in the next full conversation history. A bad `read({"q":"file"})` call
can therefore receive a missing-`path` error and be corrected by the model
without retrying an earlier successful image-generation call.

In assistant history, `function.arguments` can be a string or a JSON object.
When a call has a `function` object, an omitted or null `type` means
`"function"`. For example, a client that already decoded the arguments can
send the following `messages` array.

```json
[
  {"role": "user", "content": "Read the title."},
  {"role": "assistant", "tool_calls": [
    {"id": "c1", "function": {"name": "read", "arguments": {"path": "title.txt"}}}
  ]},
  {"role": "tool", "tool_call_id": "c1", "content": "The Odyssey"}
]
```

An empty or unsupported `type`, a competing `custom` payload, or arguments
of another JSON type cause a request error. The tool reply can identify its
call by ID alone. The model program can use the
[chat request context](model-programs.md#chat-request-context) to format the
reply with the name of the function.
Generated calls always carry `"type":"function"` and string arguments.

For model programs selecting the optional XML codec, schema type hints recover
JSON values from untyped parameter text. Unknown parameters remain literal
strings; duplicate parameters remain duplicate JSON members in their original
order. No required-field, range, enum, or permission checks run in that codec.
The [model-authoring contract](model-programs.md#tool-call-translation)
describes its representation rules.

Generation stopped by `max_tokens` returns `finish_reason:"length"`, including
when complete tool calls precede the limit. An unfinished final XML call is
omitted rather than repaired or presented as executable. Completed calls,
visible text, reasoning, and token usage remain available; the client decides
how to continue. EOS returns `tool_calls` when calls were generated, or `stop`
otherwise. History with an omitted suffix cannot reuse different retained
device state.

Chat generation and [input counting](#count-a-chat-before-generating) validate
the supplied history before streaming begins. A rejected entry returns a JSON
`loom_request_error` even with `stream:true`. The message identifies the
zero-based position in the submitted arrays. For example,
`messages[4].tool_calls[1]: tool function name must be 1 to 128 bytes` points
to the second call in the fifth message. The name rule in this example belongs
to the selected model. A content part can likewise be identified by
`messages[4].content[1]`. A rejection of the message as a whole names just
`messages[4]`.

Correct the indicated entry before resubmitting the history. Dropping a call
can strand a later tool reply that refers to its ID.

An output translation failure returns an error object with
`"type":"loom_output_error"`. Until Loom commits the final response headers,
the client receives HTTP 500 and a JSON error body, even with `stream:true`.
An interim `100 Continue` leaves the final status open.

Once Loom starts a `200 text/event-stream` response, it sends the error as an
SSE event followed by `[DONE]`. In chat, the initial assistant role starts the
stream before generation. In a raw completion, the first choice starts the
stream. A token that produces no decoded text can leave the status open.

`loom_request_error` describes a rejected request. Both error types carry a
human-readable `message` and a `code` naming the native failure, such as
`INVALID_ARGUMENT`, `OUT_OF_RANGE`, or `UNAVAILABLE`. Admission and checkpoint
failures distinguish temporary unavailability (503) from internal failure (500).

Broken model framing, including an unterminated XML parameter at EOS, is a
translation error. The generic host identifies the source root and the absolute
start of the response suffix passed to `parse_tools`; that suffix start is not
the offending byte. Once `parse_tools` has returned records, host validation and
`render_tool` failures identify the zero-based call ordinal. A source parser
such as the optional native XML codec can provide an exact call ordinal and
inner byte offset because it owns the grammar cursor. Other source programs
must provide their own exact parser coordinates rather than relying on the host
to reconstruct them. A failed tool-call list publishes no partial structured
calls.
Earlier successful tool results remain the client's conversation history;
resuming an unfinished turn preserves those results and any created artifacts
rather than repeating their side effects. The server does not automatically
retry generation or execute a repaired call.

If the deployment fails while a text request is pending, the server returns
HTTP 503 with `"type":"loom_model_error"` and the native failure `code`.
For example, a failed weight read during cold activation can affect every
request waiting for the model. The shared error omits request-specific
details. Operators can inspect the failed operation in `GET /v1/status`.

Once streaming has begun, the server sends the error as a final SSE event
if the connection can accept it. The stream ends without `[DONE]`. Treat
such output as incomplete, even if the stream closes before an error arrives.

### Image input

An image-capable text deployment reports both `text` and `image` input
modalities. Message `content` may be an ordered array of `text` and `image_url`
parts. A text part contains `type:"text"` and `text`. An image part contains
`type:"image_url"` and an `image_url` field holding either a data URL string
or an object with `url` and optional `detail`. The string form uses the same
`auto` detail as an object with no `detail`. The model's source policy
interprets `auto`, `low`, and `high`.

Image URLs must be base64 data URLs. The server does not fetch network URLs or
read image paths from the request. Image-enabled builds always accept static
PAM (`image/x-portable-arbitrarymap`) without third-party codecs. PNG, JPEG,
GIF, and WebP are enabled by default and can be omitted individually without
removing image input or other serving modalities. PAM supports standard
black-and-white, grayscale, and RGB tuples, with optional straight alpha and
sample maxima up to 65535, normalized to RGB8 or RGBA8. Animated or multi-image
inputs, MIME/signature mismatches, and images exceeding source-declared byte,
dimension, or pixel limits reject.
The normal HTTP request-body limit still applies.

Multiple images and concurrent requests can share projection cohorts. Features
remain device-resident through language input; a disconnected peer does not
change the surviving images' association. Full conversation history remains
required for retained reuse. Image identity includes the compressed bytes,
ordered placement, detail and resolved source metadata, so reuse cannot cross
a change in those semantics. A complete retained media prefix skips pixel
decoding and projection; it does not require a separate image-feature cache.

Models with temporal source policy accept the [vLLM pre-extracted JPEG
sequence convention](https://docs.vllm.ai/en/latest/features/multimodal_inputs/#video-inputs)
through `video_url`. The field accepts a data URL string or an object with
that string in `url`. Both forms use the same request-wide timing options.
The following request interleaves a two-frame clip with text.

```json
{
  "model": "your-vision-model",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "video_url", "video_url": {
        "url": "data:video/jpeg;base64,<first-JPEG-base64>,<second-JPEG-base64>"
      }},
      {"type": "text", "text": "Describe how the scene changes."}
    ]
  }],
  "media_io_kwargs": {"video": {
    "fps": 100,
    "frames_indices": [0, 75],
    "num_frames": -1,
    "do_sample_frames": false
  }}
}
```

Each comma-separated payload is a complete JPEG image. Frame timestamps are
`frames_indices[i] / fps`, giving 0 and 0.75 seconds in this example. `fps`
defaults to 1 and must be positive and finite; omitted indices default to
consecutive integers starting at zero. Explicit indices are nonnegative,
nondecreasing integers with exactly one entry per supplied frame. Repeated
indices are valid. Timing metadata applies to every video in the request.

This subset consumes client-selected frames. Set `num_frames: -1` to consume
all supplied frames; with the field omitted, clips are limited to 32 frames,
matching vLLM's default without silently discarding additional frames. Positive
`num_frames` and `do_sample_frames: true` are unsupported. Optional
`total_num_frames` must be positive and at least the supplied frame count;
`duration` must be finite, nonnegative seconds. These describe the original
clip and do not resample the selected sequence.

Each frame counts toward the source-declared image input limit and uses the
existing compressed-byte and geometry bounds. The model policy owns temporal
grouping, spatial resizing, timestamp tokens, and positional encoding. Remote
URLs, MP4/WebM containers, and other media-I/O options are rejected. Frame input
uses the JPEG codec and requires no video-container decoder.

### Retained conversations

Send the full conversation with each chat request. The model prepares the
incoming token IDs and media placements. A completed row can supply state
when the IDs it consumed match the beginning of this input, with the same
media at the same positions. At least one incoming token must remain to
select a new response under the current request's sampling options.

Untagged requests use the longest eligible prefix among idle, untagged rows.
This works without extra cache or checkpoint capacity.
`X-Loom-Session: SESSION` applies the same test to that session's live or
cached state. A miss processes the supplied history normally. Streaming and
JSON turns can alternate.

Two sequences of IDs can decode to the same text. For example, a model can
generate separate tokens for `a` and `b` where the incoming prompt encodes
`ab` as one token. Even with a session name, the incoming IDs determine
what the model consumes. [Pin a checkpoint](#named-checkpoints) to preserve
the original generated IDs or return to an earlier branch point.

Usage reports reused tokens in `prompt_tokens_details.cached_tokens`.
`session_cache_capacity` retains additional named histories beyond execution
rows. `prefix_cache_capacity` separately limits shared intermediate input
prefixes.

Prefix caching retains exact state at natural prefill boundaries after a
request advances one configured prefill window beyond its restored origin. A
smaller physical scheduling cut does not create an earlier cache boundary. A
later boundary near the prompt's end reduces replay when a client drops
generated reasoning or changes a later message. In a full table, a request can
advance its own unchanged frontier; a restored descendant can advance while an
earlier checkpoint on that branch remains. Frontiers borrowed by another
request remain shared instead. This keeps useful restart points for shorter
requests and sibling branches without pinning cache entries for active-request
lifetimes. New branches and memory pressure can still reclaim entries. Reuse
depends on exact token and media identity. Message labels do not select an
entry. `cached_tokens` reports the prefix actually used.

Fresh prefill and requests that restore a shared checkpoint can publish new
entries. Requests that resume a completed row, detached session, or explicit
pin skip shared checkpoint capture.

Concurrent requests can share a prefix even on a cold cache. A request
that matches an older active prefill for at least one prefill window and
one KV page can stay queued until a useful checkpoint is ready. Each
request still processes its own remaining input and selects its own output.
For example, with `prefill_capacity` set to 4,096 and `continuation_epochs`
set to 1, four 11,805-token prompts sharing the first 11,785 tokens can
reuse a checkpoint at 8,192. The first request processes all 11,805 tokens.
Each of the other three processes 3,613.

This reuse is opportunistic. Other active rows can shift the checkpoint,
and a prompt that fits in one window has no intermediate checkpoint. If
the producer stalls or disconnects, the queued request can use an existing
checkpoint or replay its input. Later admissions obey `admission_overtakes`.
Time spent queued is included in `timings.queue_ms`. Setting
`prefix_cache_capacity` to zero disables both automatic prefix capture
and queuing for a matching prefill. As with a warm cache hit, a change
in batch shape can affect token selection even with greedy decoding.

`X-Loom-Checkpoint: NAME` requests an explicit immutable endpoint for the
destination session. It is not best effort: an unknown name returns 404 and a
history mismatch returns 400 before replacing the destination continuation.
Session and checkpoint names are scoped to the selected deployment, so equal
names on two models do not share state.

### Named checkpoints

The deployment needs nonzero `checkpoint_capacity`. Control requests carry
`X-Loom-Model: scout`; this selector may be omitted only when exactly one
deployment is registered. Names contain 1–64 ASCII letters, digits, underscores,
dots or hyphens. They are identifiers, not authentication tokens.

| Request with empty body | Effect |
| --- | --- |
| `POST /v1/checkpoints/NAME` with `X-Loom-Session: SESSION` | Pin an idle completed session; HTTP 201 reports its consumed token position. |
| `POST /v1/checkpoints/NAME/suspend` | With elastic backing, park the endpoint in host memory; HTTP 200 reports `host_snapshot_bytes`. |
| `DELETE /v1/checkpoints/NAME` | Release the explicit pin; HTTP 200 after accepted release. |

Absent sessions or checkpoint names return 404; busy sessions, duplicate names
or queued borrowers preventing deletion return 409. Exhausted pin capacity
returns 503. Fixed backing rejects suspension with 400.

Deletion remains available while inference admission is drained, including
when inference requests are waiting. It uses the normal bounded checkpoint
control slot. An unprepared registration returns 404 without preparing the
model. Pinning and suspension wait for inference admission to reopen.

A pin preserves the consumed IDs and the last sampled token, which the model
has yet to consume. Send the full history extending the pin's canonical
transcript, with every media marker in that transcript unchanged. The server
prepares only the new suffix and feeds the pending token exactly once before
it. Another destination session forks the pin. The same destination rewinds
to it. This supports keeping a tool-output summary while discarding the
verbose tool text from subsequent context.

Suspension moves the endpoint's placement without resetting live branches.
Its host image is process-local, not a file or durable disk cache. Resuming
warms it into new pool IDs. On unified-memory hardware, host storage does not
create additional physical RAM. Explicit pins stay protected until released;
automatic idle caches may yield under pressure.

Accepted pin/suspend work survives client disconnect through actual readiness.
Deleting a pin does not invalidate active branches that already own independent
references. An impossible reservation or refused restore returns overload
without silently replacing the destination's continuation.

## Known-token sequences

`POST /v1/sequences` accepts a deployment with `kind:"sequence"`. The caller
supplies exact known IDs; the server does not tokenize text, select an extra
token, or advance beyond those IDs. Each successful request streams SSE.

```bash
curl -N http://localhost:8080/v1/sequences \
  -H 'Content-Type: application/json' \
  -d '{"model":"encoder","position":0,"token_ids":[11,27,42],"options":{}}'
```

An initial request omits `session` and has `position:0`. The `attached` event
returns a server-issued handle. Each `chunk` contains that handle, its consumed
`position` and `next_position`, exact `token_ids`, and opaque source bytes in
`data` with `encoding:"base64"`. Chunk boundaries follow actual execution
cohorts, not the HTTP request's token count. A final `done` event publishes the
completed position. For example:

```text
event: attached
data: {"session":"0123456789abcdef0123456789abcdef","position":0}

event: chunk
data: {"session":"0123456789abcdef0123456789abcdef","position":0,"next_position":3,"token_ids":[11,27,42],"encoding":"base64","data":"AQIDBA=="}

event: done
data: {"session":"0123456789abcdef0123456789abcdef","position":3}
```

The bytes above are illustrative; their shape, dtype, and interpretation belong
to the model package. Append with the returned `session`, the exact completed
`position`, and only the new `token_ids`. `options` is an optional source-defined
object. Unknown, duplicate, or wrongly typed fields reject; IDs are nonnegative
int32 values and the array must be nonempty. Context and shared pool limits
apply before admission. `X-Loom-Session` is not accepted on this endpoint:
identity is the `session` body field.

A stale position or concurrent use of the same handle returns 409. A handle
that has been evicted, unregistered, or invalidated returns 404. Handles survive
execution-row reuse while retained in the model's session cache; they are not
durable across registration replacement or server restart.

The existing [checkpoint controls](#named-checkpoints) can pin a completed
sequence, using its handle as `X-Loom-Session`. To fork, send
`X-Loom-Checkpoint: NAME`, omit `session`, and supply the checkpoint's consumed
position with the new IDs. The response receives a new handle. Sequence
checkpoints have no implicit pending prediction.

Completion means local device retirement and output acceptance, not peer
acknowledgement. A disconnected in-flight append invalidates its handle after
accepted work retires; an independent pinned checkpoint remains usable. A
transport failure after the final response was accepted can be ambiguous to the
caller. The endpoint is not an exactly-once retry protocol: recover from a
known checkpoint or replay the full known history under a new handle.

Output credit is bounded per active row. A slow reader removes only its row
from new cohorts; other credited sequences can continue. Bytes are captured
before reusable model scratch is overwritten and downloaded asynchronously for
HTTP encoding.

## Speech synthesis

`POST /v1/audio/speech` streams audio for one utterance.

```json
{"model":"speaker","input":"Good day.","voice":"alba","response_format":"pcm"}
```

Provide `model`, nonempty UTF-8 `input`, `response_format`, and at least one
voice or reference. A ready model in `GET /v1/models` can advertise
`loom.voice_selection: "ordered"`. When the field is absent, select a
single speaker. The package determines how
to use the selected speakers and which controls it accepts. Models with
voice uploads resolve names in their registry. Other models interpret names
in their own programs.

| Field | Meaning |
| --- | --- |
| `voice` | A name, an object such as `{"id":"alba"}`, or a nonempty array of these selectors. Only `ordered` accepts more than one. Order and repeated names are preserved. |
| `response_format` | `pcm` requires a 24 kHz mono model. `pcm_native` uses the model's rate and channel count. Both return signed, interleaved PCM16 little-endian. |
| `stream_format` | `audio` (default) streams raw samples. `sse` delivers audio and completion events. |
| `references` | Array of base64-encoded takes for voice conditioning. A nonempty array can replace `voice`. |
| `history` | Array of base64-encoded prior performances, in the order chosen by the client. |
| `return_take` | JSON boolean, default `false`. Capture requires `sse` and a model that supports portable takes. |
| `instructions`, `speed`, `seed` | Optional UTF-8 directions, speed from 0.25 to 4 (default 1), and an unsigned 64-bit integer or decimal string (default 0). |

A **take** contains model-defined data for reusing a recording or completed
performance. Keep the original base64 string and use it with the same model.
The client supplies the history on each request. A model without take support
rejects capture and nonempty take arrays. Choose `pcm_native` for a model
whose geometry differs from 24 kHz mono. There is no output resampling or
encoded-file response.

### Raw audio

The example returns `Content-Type: audio/pcm;rate=24000;channels=1`. With
`pcm_native` the header gives the actual rate and channel count. Retain any
partial frame between reads. HTTP chunks need not coincide with model blocks.
A slow reader pauses its own request while compatible peers can continue.

The initial response declares `Trailer: Loom-Request-Metrics`. After the final
PCM chunk, its value is one compact JSON object:

```http
Loom-Request-Metrics: {"sample_rate":24000,"channels":1,"batch_n":7,"batch_size_sum":9,"batch_size_min":1,"batch_size_max":2,"output_block_n":5,"output_frames":24000,"output_audio_ms":1000,"queue_ms":0.12,"prepare_ms":0.31,"admission_ms":0.02,"batch_queue_ms":1.4,"batch_prepare_ms":0.18,"submission_ms":0.09,"completion_wait_ms":18.7,"collection_ms":0.11,"output_prepare_ms":0.08,"output_pressure_ms":2.3,"release_ms":0.04,"first_audio_ms":21.2,"audio_complete_ms":95.6,"service_ms":96.1}
```

The numbers illustrate the schema, not performance expectations. Normal HTTP
clients decode transfer framing before exposing the PCM body; clients that need
the metrics read the declared trailer after body completion. A response that
fails after audio begins terminates without the zero chunk or metrics trailer,
so truncated media cannot masquerade as a completed request.

| Field | Meaning |
| --- | --- |
| `sample_rate` / `channels` | Immutable output waveform geometry. |
| `batch_n` | Completed numerical cohorts containing this request, including source steps that emit no waveform. |
| `batch_size_sum` | Sum of request-member counts across completed cohorts. Dividing by `batch_n` gives their exact mean. |
| `batch_size_min` / `batch_size_max` | Smallest and largest completed cohorts containing this request. |
| `output_block_n` | Nonempty source waveform blocks accepted by the consumer, independent of HTTP chunking. |
| `output_frames` / `output_audio_ms` | Accepted waveform frames and their exact media duration at `sample_rate`. |
| `queue_ms` | Receipt through scheduling of source request preparation. |
| `prepare_ms` | CPU request and voice preparation before residency admission. |
| `admission_ms` | Preparation retirement through parameter and request-state admission. |
| `batch_queue_ms` | Ready and consumer-writable time awaiting selection into compatible numerical cohorts. |
| `batch_prepare_ms` | Shared source-work and cohort preparation attributed in full to this request. |
| `submission_ms` | Host time spent submitting completed numerical cohorts. |
| `completion_wait_ms` | Submission return through host readiness notification. It includes host scheduling gaps and is not device execution time. |
| `collection_ms` | Source collection CPU work attributed to this request. |
| `output_prepare_ms` | Waveform validation and PCM16 encoding before publication. |
| `output_pressure_ms` | Ready time excluded from new cohorts because this request had no consumer send credit. |
| `release_ms` | Final source and model-state release, including asynchronous readiness waits. |
| `first_audio_ms` | Direct receipt through the first accepted nonempty waveform block. Omitted when the completed request produced no audio. |
| `audio_complete_ms` | Direct receipt through acceptance of the source-complete block, including an empty terminal block. |
| `service_ms` | Direct receipt through completed source release, before trailer formatting, terminal send, or peer receipt. |

All durations are host-observed milliseconds. Detailed phases are not summed to
reconstruct either direct milestone: their difference preserves scheduler and
owner-handoff gaps. Native speech streams retain the same completed record as
soon as service ownership ends, even while the caller still holds the final
audio block. Future device-side measurements use additive fields with explicit
`device_*` names and do not change these host semantics.

### Speech events

With `stream_format: "sse"`, the response is `text/event-stream`. Each named
event has a JSON `data` field.

| Event | Data |
| --- | --- |
| `speech.audio.delta` | `position` is the zero-based starting frame. `frames`, `sample_rate`, and `channels` describe the block. Base64-decoding `audio` yields exactly `2 * frames * channels` bytes. |
| `speech.audio.done` | `frames` is the total delivered frame count. A completed performance includes `take` when requested. |

Models that report positions also include `finish_reason` and `usage` in the final event.
`usage.prompt_positions` and `usage.generated_positions` count model sequence
positions against `usage.context_capacity`. These units are independent of
playback speed. `stop` means the model finished. `length` means the context
window filled. In that case, the client receives the available audio and no
take. Use SSE when the distinction matters. The raw audio trailer reports
work and host timings only.

An input error before streaming returns a JSON error. If execution fails after
streaming begins, the response ends without a terminal event or trailer.
Require `speech.audio.done` before accepting a take. See the
[client example](workflows/stream-speech.md#save-a-voice-and-continue-a-performance)
and [model contract](model-programs.md#stream-speech-with-independent-requests).

## Voice registration

`POST /v1/audio/voices` registers a reference recording with a model that
supports uploads. The required multipart fields are `model`, a nonempty
UTF-8 `id`, and `file`. With speech ABI 3, `transcript` supplies the
words spoken in the recording. Some packages require it. Set the form field
`return_take` to `true` to request a portable reference, or omit it.
Registration and removal require the
[`manage` listener grant](workflows/operate-model-server.md#publish-dashboard-pages-and-api-access).
Synthesis with a saved reference needs only `infer`.

The file accepts the same WAV, MP3, FLAC, and raw PCM inputs as
[audio transcription](#audio-transcription), through the same native parser and
decoder. The model determines which recording lengths and geometry it can use.

```sh
curl --fail-with-body \
  http://127.0.0.1:8080/v1/audio/voices \
  -F model=speaker -F id=narrator \
  -F 'file=@reference.wav;type=audio/wav'
```

Success returns `{"id":"narrator"}` after preparation and learned conditioning
finish. With `return_take=true` the JSON object also contains a base64 `take`.
Later requests can use `"voice":"narrator"` on this server or supply the take
in `references` on a fresh instance of the same model. Only packages with
take support can return one.

The server's `--request_body_bytes` limit covers the entire request, including
multipart framing or base64 input. ABI 2 limits decoded F32 bytes across
all original channels. ABI 3 can set this byte limit, a maximum duration
in frames at the model's rate, or both. For a duration-only model, a
container's decoded storage allowance covers the larger of the native
data rate and 48 kHz stereo, and at least twice the wire byte count.
Raw PCM has a known decoded size from the uploaded bytes. The program
receives the original geometry and owns mixing, resampling, and trimming.

IDs are local to the loaded model. A duplicate ID returns 409, exhausted voice
or admission capacity returns 503, and an unavailable ID returns 404. A service
without the upload ABI returns 501. Disconnecting an unfinished upload cancels
publication, while accepted CPU and device work finish retiring safely.

Remove a voice with:

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/voices/remove \
  -H 'Content-Type: application/json' \
  -d '{"model":"speaker","id":"narrator"}'
```

Removal hides the ID immediately. Already accepted requests keep their
original voice even if the name is registered again. ABI 2 models can reuse a
conditioning slot once its last reader retires. Uploaded names live until
removal or model unloading. A [model card](model-documents.md) can declare
recordings to register on every load.

## Audio transcription

`POST /v1/audio/transcriptions` accepts a recognition deployment and a completed
recording as `multipart/form-data`. Builds with audio codecs accept WAV, MP3,
and FLAC, converting their sample rate and channel layout to the model's input
geometry:

```sh
curl --fail-with-body \
  http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=recognizer \
  -F 'file=@recording.wav;type=audio/wav'
```

The default JSON response contains the transcript in `text` and request metrics
in `timings`. Add `-F response_format=text` to the request above for just the
UTF-8 transcript in the response body. Both formats include the metrics in the
`Loom-Request-Metrics` response header.

Finalized segments appear in input-time order, separated by newlines. Segment
identities break equal-time ties.

| Field | Contract |
| --- | --- |
| `model` | Required registered recognition deployment. |
| `file` | Required nonempty recording in an enabled format, or raw PCM with explicit geometry; the filename never names a server path. |
| `language` | Optional UTF-8 language hint interpreted by the package. |
| `prompt` | Optional UTF-8 context interpreted by the package. |
| `temperature` | Finite number from 0 through 1, default 0; source policy may restrict it. |
| `response_format` | `json` by default, or `text`. |
| `stream` | Omitted or `false` for this finite-upload profile. |

Container bytes select the decoder, independently of the filename or MIME
label. `audio/wav`, `audio/mpeg`, and `audio/flac` are conventional labels;
`application/octet-stream` also works for a supported container. A disabled
codec or unsupported container returns an error. Direct WebM/Opus and MP4/AAC
uploads are not accepted; clients must convert them to an enabled format.

Raw PCM16LE and F32LE work in every build. The file part declares `audio/pcm`
with a positive sample rate and the interleaved channel count required by the
selected model. The server converts the declared rate to the model's rate.
For a 24 kHz mono recording sent to a 16 kHz mono recognizer:

```sh
curl --fail-with-body \
  http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=recognizer \
  -F 'file=@recording.pcm;headers="Content-Type: audio/pcm;rate=24000;channels=1"'
```

These bytes contain whole PCM16 frames without a WAV header. Add `format=f32le`
to the media type for interleaved little-endian F32 samples; every sample must
be finite and between -1 and 1. `format=s16le` is the default. Missing or duplicate
geometry, nonpositive rates, mismatched channel counts, and partial frames reject.
Raw PCM uses bandlimited rate conversion with continuous filter history across
worker chunks; it does not mix channels. Equal rates preserve each sample.
PCM input, its rate conversion, and PCM speech output require no audio codec
dependency.

The request-body byte limit and source-defined input-frame limit apply
independently. The converted raw PCM frame count is checked before model
admission; encoded recordings are checked as decoded frames reach recognition. An
overlong recording rejects without truncation or a partial success response.
Decoding and conversion stage a bounded number of frames on the shared CPU
executor, retaining each recording's codec and resampling history across blocks.
Raw conversion preserves the input duration: `N` frames produce
`ceil(N * model_rate / input_rate)` frames, with filter lookahead flushed only
at the recording's end. Conversion storage is bounded per request; a rate ratio
that exceeds that budget rejects without reducing filter quality.

Uploads may share numerical batches while retaining independent sample clocks,
model histories, and transcript state. A disconnect cancels that request;
upload bytes, decoder state, and model storage remain owned until accepted
work retires.
Concurrent requests continue through their own input and output credit.

Unknown or duplicate fields, unsupported response formats and `stream=true`
reject. The finite profile does not emit provisional hypotheses, word timing or
speaker labels. The [recognition source contract](model-programs.md#recognize-continuing-audio)
preserves revisions and optional alignment/diarization evidence for typed
consumers. A chunked HTTP upload still completes before recognition begins;
it is not an appendable microphone session.

In a successful JSON response, the `timings` object matches the compact JSON
object in the `Loom-Request-Metrics` header.

```json
{
  "text": "Recognized speech.",
  "timings": {
    "sample_rate": 16000,
    "channels": 1,
    "uploaded_bytes": 320044,
    "input_frames": 160000,
    "input_audio_ms": 10000,
    "event_n": 14,
    "transcript_event_n": 14,
    "transcript_segment_n": 1,
    "transcript_bytes": 18,
    "batch_n": 12,
    "batch_size_sum": 18,
    "batch_size_min": 1,
    "batch_size_max": 2,
    "request_queue_ms": 0.18,
    "decode_ms": 3.2,
    "input_backpressure_ms": 0.7,
    "queue_ms": 0.04,
    "prepare_ms": 0.31,
    "admission_ms": 0.02,
    "input_wait_ms": 1.1,
    "batch_prepare_ms": 0.26,
    "submission_ms": 0.15,
    "completion_wait_ms": 72.4,
    "collection_ms": 0.21,
    "output_wait_ms": 0.08,
    "release_ms": 0.04,
    "first_transcript_ms": 18.6,
    "recognition_complete_ms": 84.1,
    "stream_service_ms": 84.3,
    "response_encode_ms": 0.03,
    "service_ms": 84.5,
    "service_realtime_factor": 0.00845
  }
}
```

The numbers above illustrate the schema, not performance expectations.
Durations are host-observed milliseconds. Input and output waits include caller
or finite-adapter pressure, and completion wait includes host scheduling gaps;
none is a device or kernel execution measurement.

| Field | Meaning |
| --- | --- |
| `sample_rate` / `channels` | Normalized F32 stream geometry accepted by the recognition model. |
| `uploaded_bytes` | Multipart file payload bytes before container decode or PCM conversion. |
| `input_frames` | Whole normalized frames accepted by the recognition stream. |
| `input_audio_ms` | Accepted normalized frames divided by sample rate; this is media duration, not compute time. |
| `event_n` | Typed source events published by successful collection. |
| `transcript_event_n` | Transcript events, including revisions of an existing segment. |
| `transcript_segment_n` | Distinct finalized segments in the completed document. |
| `transcript_bytes` | UTF-8 bytes in the final text, including inserted inter-segment newlines. |
| `batch_n` | Completed numerical cohorts containing this request. |
| `batch_size_sum` | Sum of request-member counts across those cohorts. |
| `batch_size_min` / `batch_size_max` | Smallest and largest completed cohort containing this request. |
| `request_queue_ms` | HTTP receipt through acceptance of the bounded native stream, including parsing and admission queue residence. |
| `decode_ms` | CPU container decode, PCM conversion, resampling, and F32LE normalization. |
| `input_backpressure_ms` | Time decoded staging remains nonempty because the stream has no input credit. |
| `queue_ms` | Native stream acceptance through scheduling of source preparation. |
| `prepare_ms` | CPU source-request preparation before residency admission. |
| `admission_ms` | Preparation retirement through parameter and state admission. |
| `input_wait_ms` | Time the source awaits a changed input snapshot or explicit end-of-input. |
| `batch_prepare_ms` | Shared source-work and batch preparation attributed to this request. |
| `submission_ms` | Host time spent submitting completed numerical cohorts. |
| `completion_wait_ms` | Submission return through host readiness notification, summed across cohorts. |
| `collection_ms` | Source collection and typed document application CPU work. |
| `output_wait_ms` | Time unread typed events exclude this stream from further model work. |
| `release_ms` | Final source and model-state release, including readiness waits. |
| `first_transcript_ms` | HTTP receipt through publication of the first transcript event; omitted when no transcript event is produced. |
| `recognition_complete_ms` | HTTP receipt through source completion and final document publication. |
| `stream_service_ms` | Native stream acceptance through source/model ownership release. |
| `response_encode_ms` | Final transcript text or semantic JSON encoding, excluding the timing object and HTTP framing. |
| `service_ms` | HTTP receipt through the completed semantic response body, before timing metadata and transport send. |
| `service_realtime_factor` | `service_ms / input_audio_ms`; omitted when the accepted input duration is zero. |

The phase values retain shared cohort work as request latency, while direct
milestones are measured independently and expose scheduler or handoff gaps.
Future device-side measurements use additional fields with explicit
`device_*` names instead of changing these host meanings.

## Embeddings

`POST /v1/embeddings` accepts:

```json
{"model":"vectors","input":["a","bbb"],"dimensions":2,"encoding_format":"float"}
```

`input` may be one string, an ordered string batch, a token-ID sequence or a batch
of token-ID sequences. `encoding_format` is `"float"` by default or `"base64"`;
base64 encodes little-endian IEEE754 F32 values. `dimensions` requests a
source-supported width, not arbitrary host truncation. Optional `user` is a
string accepted as client metadata. Unknown fields reject.

The response is an `object:"list"` with ordered embedding objects, original
per-request indices and token usage. Several requests can share one dispatch
cohort without sharing response identities. Source programs own tokenization,
pooling, projection, normalization and capacity. Cancellation suppresses that
client's response without invalidating peers in the cohort.

## Image generation

`POST /v1/images/generations` generates one image at the requested size:

```json
{"model":"illustrator","prompt":"a red fox in the snow","size":"1536x1024","seed":"0","response_format":"b64_json"}
```

The response has one `data[0].b64_json` PNG. Only `n:1` and
`response_format:"b64_json"` are supported. Optional `size` is `WIDTHxHEIGHT`;
omitting it uses the deployment's configured width and height. The model's
source validates supported geometry. Sizes are exact, never silently rounded.
A new shape can compile asynchronously on demand while sharing resident weights;
later requests reuse its code within the deployment's specialization-cache
limits. Larger images require more work and memory, and a first request can
include compilation time. Request sizes do not change the deployment default.
`seed` defaults to zero and accepts an unsigned integer or decimal string.

Every successful response also has a top-level `timings` object:

```json
{
  "created": 1796855400,
  "data": [{"b64_json": "iVBORw0KGgo..."}],
  "timings": {
    "batch_size": 1,
    "submission_n": 4,
    "pixels": 1572864,
    "png_bytes": 6293028,
    "base64_bytes": 8390704,
    "queue_ms": 0.18,
    "prepare_ms": 1.4,
    "specialization_ms": 42.7,
    "admission_ms": 0.03,
    "submission_ms": 0.21,
    "completion_wait_ms": 118.6,
    "png_encode_ms": 16.2,
    "base64_encode_ms": 8.7,
    "image_ready_ms": 179.9,
    "service_ms": 188.7
  }
}
```

The numbers above illustrate the schema, not performance expectations. All
durations are host-observed milliseconds. They describe the request's service
lifecycle and are not device or kernel timings.

| Field | Meaning |
| --- | --- |
| `batch_size` | Compatible requests generated in the same cohort. |
| `submission_n` | Source-controlled model command parts completed for this request. |
| `pixels` | Completed output width times height. |
| `png_bytes` | Encoded PNG bytes before base64 and HTTP framing. |
| `base64_bytes` | Bytes in the base64 payload in `data[0].b64_json`. |
| `queue_ms` | Receipt through cohort selection, excluding this request's CPU preparation. |
| `prepare_ms` | Request preparation plus shared cohort capture. |
| `specialization_ms` | Source specialization and executable resolution before parameter admission. A first shape can compile here. |
| `admission_ms` | Wait for parameter admission after specialization. |
| `submission_ms` | Host time spent submitting all model command parts. |
| `completion_wait_ms` | Submission return through host readiness collection, summed over command parts. This includes host scheduling gaps and is not device execution time. |
| `png_encode_ms` | CPU RGBA8-to-PNG encoding. |
| `base64_encode_ms` | Response-buffer growth and PNG-to-base64 conversion. |
| `image_ready_ms` | Direct receipt-to-PNG-ready wall time, including scheduler and handoff gaps. |
| `service_ms` | Direct receipt-to-base64-payload-ready wall time. It excludes terminal timing-object formatting, transport send, and peer receipt. |

The phase fields retain shared cohort work as latency for every participating
request. The two direct wall clocks are measured independently instead of
being reconstructed from the phase sum, so scheduling and handoff gaps remain
visible. Full JSON serialization completes after its own timing object is
written and is therefore available only through service telemetry, not inside
the response it would claim to measure. Future device-side measurements use
additional fields with explicit `device_*` names and do not change these host
semantics.

Optional `loras` selects adapters registered with the deployment, with an
independent strength for each:

```json
{"model":"illustrator","prompt":"a red fox in the snow","loras":[{"id":"watercolor","scale":0.3},{"id":"ink","scale":0.7}]}
```

This example requires registered `watercolor` and `ink` adapters. Each `id` is
a nonempty string, not a path or URL to load. `scale` is a finite F32 number,
defaults to one, and may be negative or zero. Omitting `loras`, or supplying an
empty list, selects the base model. The list preserves order and repeated IDs,
including a separate strength for each occurrence. Model request preparation
resolves those names against the deployment's registrations. Selections affect
only that request, including when it shares a batch with other requests.

The [Krea 2 Turbo model guide](https://github.com/ROCm/hrx-loom-library/blob/main/model/krea/Krea-2-Turbo/OVERVIEW.md#select-an-adapter-per-request)
shows a complete deployment using original adapter checkpoints. Krea rejects
unregistered names even at zero strength, shares prepared factors across
requests, and removes registered zero-strength occurrences before capture.
Floating-point accumulation follows selection order, so deterministic replay
uses the same ordered list.

This endpoint is text-to-image; it does not accept reference-image uploads or
imply image-editing support. Unknown fields reject.

## Finite decisions

`POST /v1/systemone` accepts a decision deployment, string/object/array `state`,
and a nonempty map of typed questions:

```json
{
  "model": "judge",
  "state": "The customer cannot log in.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Choose a team.",
      "criteria": {"support":"Account access","billing":"Payments"}
    },
    "urgency": {"type":"score","instructions":"Rate urgency.","criteria":["Low","Medium","High"]},
    "needs_reply": {"type":"noul","instructions":"Is a reply needed?"}
  }
}
```

Each question requires a type and instructions. Instructions accept a string,
object or array. Choice has 1–255 named options and returns the winning ID plus all probabilities.
Score has 2–10 ordered levels and returns an expected zero-based score,
probabilities and a legend retaining typed criteria. Noul returns the probability
of true. Question and option identities are preserved. The native bound is
1024 questions; source capacity can be smaller.

The source produces normalized F32 vectors. The host validates and encodes them;
it does not silently normalize or truncate malformed outputs. Usage reports
source input tokens and zero output tokens: this is finite evaluation, not
autoregressive generation. Schema/source-input failures return 422. Strict JSON
is required; comments, trailing commas, malformed Unicode, duplicate decoded
IDs, unknown fields and image-input extensions reject.

Every successful embedding and finite-decision response also has a top-level
`timings` object:

```json
{
  "timings": {
    "batch_n": 3,
    "batch_size_sum": 7,
    "batch_size_min": 2,
    "batch_size_max": 3,
    "input_tokens": 18,
    "output_rows": 3,
    "output_bytes": 3072,
    "queue_ms": 0.12,
    "prepare_ms": 0.31,
    "specialization_ms": 4.7,
    "admission_ms": 0.02,
    "submission_ms": 0.19,
    "completion_wait_ms": 2.8,
    "collection_ms": 0.08,
    "response_encode_ms": 0.04,
    "service_ms": 8.6
  }
}
```

The numbers above illustrate the schema, not performance expectations. A
logical request can require several numerical cohorts and can share each one
with different peers. The response preserves that shape instead of reporting a
misleading single batch size:

| Field | Meaning |
| --- | --- |
| `batch_n` | Completed numerical cohorts containing this request. |
| `batch_size_sum` | Sum of request-member counts across those cohorts. Dividing by `batch_n` gives their exact mean. |
| `batch_size_min` | Smallest completed cohort containing this request. |
| `batch_size_max` | Largest completed cohort containing this request. |
| `input_tokens` | Source-reported input tokens summed across completed cohorts. |
| `output_rows` | Logical F32 result rows published for the request. |
| `output_bytes` | Live F32 row bytes before JSON/base64 and HTTP framing. |
| `queue_ms` | Time physically pending before CPU preparation snapshots, summed across initial admission and continuation requeues. |
| `prepare_ms` | Request parsing/source preparation plus capacity probes and shared cohort capture. |
| `specialization_ms` | Source specialization and executable resolution, including first-use compilation when required. |
| `admission_ms` | Parameter-residency admission wait after specialization. |
| `submission_ms` | Host result planning, submission, download planning, and readiness registration. |
| `completion_wait_ms` | Submission return through host readiness collection, including requested host materialization. This is not device execution time. |
| `collection_ms` | Shared source result collection attributed in full to this request. |
| `response_encode_ms` | Modality semantic JSON encoding, excluding this timing object and HTTP framing. |
| `service_ms` | Direct receipt-to-completed-source-collection wall time, excluding timing-object formatting, transport send, and peer receipt. |

All durations are host-observed milliseconds. Successful responses contain
every field, including measured zero. The detailed phases are not used to
reconstruct `service_ms`; their difference leaves CPU scheduling and owner
handoff gaps visible. Native finite calls retain the same completed record
after call completion even when they request device rows and no JSON. Future
device-side measurements use additive fields with explicit `device_*` names.

## Count a chat before generating

`POST /v1/chat/completions/input_tokens` accepts the same JSON body as chat
completions and returns `{"object":"response.input_tokens","input_tokens":N}`.
It applies the deployment's source-defined chat template, tool catalog, thinking options,
generation framing, and image-position accounting. It counts the complete
fresh input, including positions that a later generation might reuse from cache.

With a Chat Completions body saved as `request.json`, use the same bytes for
counting and generation:

```sh
curl http://localhost:8080/v1/chat/completions/input_tokens \
  -H 'Content-Type: application/json' --data-binary @request.json
```

The count runs on shared CPU workers without loading weights, reserving an
execution row or KV capacity, projecting images, or changing retained history.
It can progress while every generation row is occupied. It shares the model's
source-policy invocation, so it waits for an existing CPU borrower to retire;
it does not create another VM or block a worker waiting for model capacity.
The normal model routing and drain policy still applies.

Clients can use the full count to compact history. For example, if a model
reports 12,400 input tokens for an 8,192-position window, a client targeting
7,680 input positions must trim at least 4,720 positions. Recount the
edited messages, then send the generation request. Generation enforces its
usual context and resource limits. Older model programs that enforce their
window during counting return HTTP 400 for oversized prompts.

The service validates the request's generation fields. A request with
`stream:true` still receives one JSON count and reserves no output budget.
Omit `X-Loom-Session` and `X-Loom-Checkpoint`: this stateless endpoint rejects
them rather than selecting cached history. The count queue uses
`pending_capacity`; a full queue returns 503. Utility requests appear in request
inspection and outcome counters, but never increment inference-token counters.

## Raw tokenization

With one registered model, send text directly to `POST /tokenize`.

```json
{"content":"Hello!","add_special":false,"parse_special":true}
```

It returns `{"tokens":[...]}`. The shown special-token options are defaults.
`POST /detokenize` accepts `{"tokens":[...]}` and returns
`{"content":"..."}`, preserving special tokens. Neither operation applies
chat templates or model-specific prompt framing. Empty text and arrays are valid.

On a shared server, include `"model":"scout"` in both requests to select the
vocabulary. With multiple registrations, omitting `model` returns 400 even if
only one model is ready. `GET /v1/models` lists prepared model IDs. An empty
server returns 404 for either utility.

These CPU utilities do not activate weights, occupy execution rows or wait for
an inference epoch. They still obey model admission and retain their tokenizer
borrow through actual task completion. An unknown model or absent tokenizer
returns 404. Unknown, duplicate, wrongly typed or invalid-token fields return 400.
A tokenizer execution failure returns 500 for that request.

Both utilities accept complete long-context inputs without a separate token or
decoded-text quota. The server's configurable `--request_body_bytes` transport
limit applies to their JSON requests; exceeding it returns 413. Allocation or
tokenizer failures never return a truncated success. `with_pieces:false` is
accepted; true rejects because this decoder contract does not expose raw token
bytes. `prompt`,
`add_special_tokens` and chat-tokenization fields are not aliases for this profile.
