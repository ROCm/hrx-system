# Stream speech to independent clients

`loom-serve` delivers audio while a source-defined speech model is generating
it. Several clients can share the same prepared model and numerical batches
while keeping different voices, text lengths, playback positions and completion
times. Each connection receives its own continuous PCM stream.

This workflow first exercises the complete path with a small deterministic
package, then shows how to consume a learned model's audio. It requires an
installed `loom-serve` with the CPU target and task HAL enabled, plus `curl`.
The example package produces checkable samples without weights; it is useful
for client integration and model authoring, and does not produce spoken words.

## Start a speech deployment

Download the maintained [speech example](https://github.com/ROCm/hrx-system/tree/main/loom/src/loom/serve/fixture/speech)
into a new directory on the server machine:

```sh
mkdir speech
source_url=https://raw.githubusercontent.com/ROCm/hrx-system/main/loom/src/loom/serve/fixture/speech
for name in model.json prepare.loom control.loom generate.loom; do
  curl --fail --silent --show-error --location "$source_url/$name" --output "speech/$name"
done

loom-serve --device=task --pool_backing=fixed \
  --model=speech/model.json --listen=127.0.0.1:8080
```

Leave the server running and use another terminal for requests. Its `ready`
record reports the bound address. The deployment is named `speech`; its two
voices, `positive` and `negative`, select opposite waveform gains. The package
declares four resident request slots and numerical batches of up to four
compatible requests. These capacities belong to source preparation.

The same [model document](../model-documents.md#speech-definitions) can be
registered on an already running server. A package may target CPU, AMDGPU,
Vulkan or another supported execution path; its numerical programs must support
the selected device. Changing the HTTP client does not port a model's kernels.

## Receive incremental audio

```sh
curl --fail --silent --show-error --no-buffer \
  http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"speech","input":"hi","voice":"positive","seed":3,"response_format":"pcm"}' \
  --output positive.pcm
```

The response contains 17 signed little-endian PCM16 samples: 34 bytes at 24 kHz,
mono. Sample `i` is `((i + 3) % 8) * 4096`. Python's standard library can check
the complete result independently:

```sh
python3 - <<'PY'
from pathlib import Path
import struct

data = Path("positive.pcm").read_bytes()
assert len(data) == 34
samples = struct.unpack("<17h", data)
assert samples == tuple(((i + 3) % 8) * 4096 for i in range(17))
print("17 exact PCM16 samples")
PY
```

Audio starts when the model first publishes samples, without waiting for its
final block. Some numerical steps may produce no samples; an empty intermediate
block is not completion. The chunked response ends with the declared
`Loom-Request-Metrics` trailer when the request finishes; `curl --output` writes
only the decoded PCM body.

HTTP reads may split a sample or combine several model blocks. An audio client
retains an incomplete two-byte sample across reads and feeds complete samples
to its playback queue. It does not use network packet boundaries as playback
timestamps. The [HTTP profile](../http-profiles.md#speech-synthesis) specifies
the exact fields, format and error behavior.

## Let requests advance independently

Two clients can request different voices and different amounts of output:

```sh
curl --fail --silent --show-error --no-buffer \
  http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"speech","input":"hi","voice":"positive","seed":3,"response_format":"pcm"}' \
  --output positive.pcm &
positive_request=$!

curl --fail --silent --show-error --no-buffer \
  http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"speech","input":"a","voice":"negative","seed":3,"response_format":"pcm"}' \
  --output negative.pcm &
negative_request=$!

wait "$positive_request" && wait "$negative_request"
wc -c positive.pcm negative.pcm
```

The files contain 34 and 18 bytes respectively. The scheduler can combine
compatible ready work; it starts available work without waiting for a batch to
fill, so concurrent submission does not guarantee that these short requests
share a particular batch.

For longer conversations, membership can change at every retired numerical
boundary. This is an illustrative sequence; conditioning steps are omitted:

| Selected batch | What changed |
| --- | --- |
| A | The first ready request starts without waiting for peers. |
| A, B | A later arrival joins compatible work. |
| A, B, C, D | Four voices share execution despite different request progress. |
| A, C | B has no output credit; D has cancelled and its accepted work has retired. |
| C | A has finished; C continues. |
| B, C | B's reader resumes, making B eligible again with its retained state. |

The service batches **compatible next work**. A package supplies compatibility
tags and additive work costs; it can pack different cache positions or prefix
lengths when its kernels support them. Different numerical phases or incompatible
shapes can require separate batches. A request keeps its state when its batch
neighbors change, without copying its complete history into a new cohort.

Each request has one bounded encoded block outside the transport's copied sends.
A stopped reader makes only that request ineligible for further generation.
Disconnecting a client cancels its future work; an already accepted batch keeps
its original members and storage until execution and output borrowers retire.
The freed request slot can then serve another client safely.

## Play a learned model's output

For a registered learned package named `speaker` that supports voice `alba` and
24 kHz mono output, the client protocol is the same. With FFmpeg's `ffplay`
installed, audio can flow directly into a player:

```sh
curl --fail --silent --show-error --no-buffer \
  http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"speaker","input":"Good day. Each voice has its own stream.","voice":"alba","response_format":"pcm"}' |
  ffplay -nodisp -autoexit -f s16le -sample_rate 24000 -ch_layout mono -i pipe:0
```

The package determines available voices, voice conditioning, text preparation,
sampling and EOS. A voice selector may also be an object such as `{"id":"alba"}`.
For another sample rate or channel count, request `pcm_native` and configure
the player to match the response header. The
[client guide](connect-model-clients.md#speech-clients) covers applications
that buffer an entire performance before playback.

## Save a voice and continue a performance

This example needs a deployment named `speaker` that supports portable
takes, a listener with `manage` and `infer` grants, and a recording you
have permission to use. Set `transcript` to
the words spoken in that recording. Voice uploads alone do not imply take
support. Some models can reuse a name only while it remains registered.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/voices \
  -F model=speaker -F id=narrator -F 'file=@reference.wav;type=audio/wav' \
  --form-string 'transcript=Welcome home.' -F return_take=true \
  --output narrator.json
```

The receipt contains a base64 `take`. A **reference** conditions the voice.
**History** conditions a continuation on selected prior performances. Keep
the reference and each completed line on the client. Both can contain
recording or transcript data.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

reference = json.loads(Path("narrator.json").read_bytes())["take"]


def speak(text, history, filename):
    body = {
        "model": "speaker", "input": text, "references": [reference],
        "history": history, "response_format": "pcm_native",
        "stream_format": "sse", "return_take": True,
    }
    request = Request("http://127.0.0.1:8080/v1/audio/speech",
                      json.dumps(body).encode(), {"Content-Type": "application/json"})
    event = done = None
    frames = 0
    with urlopen(request) as stream, open(filename, "wb") as pcm:
        for line in stream:
            if line.startswith(b"event: "):
                event = line[7:].strip()
            elif line.startswith(b"data: "):
                data = json.loads(line[6:])
                if event == b"speech.audio.delta":
                    samples = base64.b64decode(data["audio"], validate=True)
                    expected = 2 * data["frames"] * data["channels"]
                    if data["position"] != frames or len(samples) != expected:
                        raise RuntimeError("Incomplete PCM block")
                    if frames == 0:
                        print(filename, data["sample_rate"], "Hz,", data["channels"], "channels")
                    pcm.write(samples)
                    frames += data["frames"]
                elif event == b"speech.audio.done":
                    done = data
    if done is None or done["frames"] != frames:
        raise RuntimeError("Incomplete performance")
    if done.get("finish_reason") == "length" or "take" not in done:
        raise RuntimeError("The performance ended without a reusable take")
    return done["take"]


first = speak("I thought you were still outside.", [], "first.pcm")
Path("first.take").write_text(first)
speak("Come in and warm up.", [first], "next.pcm")
```

After a restart, the same model can use the saved reference and
`Path("first.take").read_text()` for the next line. Multiple clients can
choose different continuations. A ready model reporting
`loom.voice_selection: "ordered"` also accepts a list such as
`"voice": ["narrator", "guest"]` for registered speakers. Speaker
directions in the text depend on the package.

For a context-aware model, shorten the history or increase the deployment's
[`context_capacity`](../model-documents.md#speech-definitions) if the window
fills. The final event reports `finish_reason: "length"` with the partial audio's
frame count. The example preserves that audio and refuses to use it as
history. The [HTTP reference](../http-profiles.md#speech-events) specifies the
sample positions, counts, and completion fields.

## Keep voice weights available

Speech deployments use the same residency controls as other models:

```sh
curl --fail --silent --show-error http://127.0.0.1:8080/v1/models/pin \
  -H 'Content-Type: application/json' -d '{"model":"speaker"}'
```

Pinning retains activated weights against idle eviction. Working-state admission,
compute scheduling and client playback remain separate concerns; a parameter pin
does not reserve execution time or promise an audio-delivery deadline.
[Model operation](operate-model-server.md) covers activation, pressure and drain,
and [observation](observe-model-server.md) covers request progress and counters.

To author a learned package, start from the example's working execution and
lifetime contract, then replace its arithmetic with independently checked
numerical stages. The [speech authoring flow](../model-programs.md#stream-speech-with-independent-requests)
explains retained rows, compatible work, conditioning publication and retirement.
