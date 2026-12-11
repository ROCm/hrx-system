# Use Conversation

Start `loom-serve` with your chat deployment. This example serves a
CPU-capable deployment from `models/chat/model.json` on the local machine.

```sh
loom-serve --device=task --pool_backing=fixed \
  --listen=127.0.0.1:8080 --model=models/chat/model.json
```

Open `http://127.0.0.1:8080/dashboard/conversation`, or choose **Conversation**
from **Telemetry** on the same server. Select a **Model**, enter a message,
and press **Send** or **Ctrl+Enter** (**⌘+Enter** on macOS). **Esc** stops
the current response. The browser loads the workspace from the executable.
Behind a relay, open the same path under the relay's mount prefix.
[Serving and relay setup](observe-model-server.md#watch-the-live-dashboard)

## Models, prompts, and tools

Each option shows the deployment name followed by **Chat**, **Image**, or
**Speech**. Choose **Chat** for conversation, **Image** to generate a picture,
or **Speech** to speak the input. **Refresh** picks up newly prepared
deployments. Attach or drop UTF-8 text files into chat. A chat model
advertising image input also accepts PNG, JPEG, WebP, and GIF attachments.
Paste an image into the message box to attach it and insert a reference
such as `[Image 1]` at the cursor. The model receives each reference beside
its image. Removing its attachment also removes the reference from the draft.

Click an attached or generated image to see its native size. Click it
again to fit it back into the conversation. **Download image** saves the
original file, including animation. **Copy image** puts a still PNG on
the clipboard.

Select an image model in the composer or under **Tools → Image generation**
to reveal its image settings. Enter a registered adapter ID under **Image LoRA**
and set **LoRA strength**. A blank ID uses the base model. Image tool calls use
the settings captured when the chat model requested the image.

Open **Inspector** on a narrow screen. **Prompts** holds system instructions
and a user template with one `{{input}}` placeholder. **Context** shows tokens
used, the model's context window, and the percentage used. While you type,
the count covers the next request with history, attachments, and offered
tools. During a response it includes output generated so far. An empty
composer shows the last turn's reported usage when available. The two prompt
fields show their individual text counts. An ellipsis marks a pending count.
Leaving **Output limit** blank uses the deployment default and the
remaining context. Use **Sampling** for decoding controls, **Presets** for
named configurations, and **Set project defaults** for new chats.

Changes to the available tools take effect on the next input. Once the model
calls a tool, its arguments and results appear in the transcript. **Auto-run tools**
starts enabled sibling calls together after the model
finishes its tool-call reply. Each result appears as it arrives. Conversation
continues once every call has a result. For example, ask for two different
images in one reply to submit both prompts to the image model together.
Use successive turns when one operation depends on another. Switch auto-run off
to inspect arguments, run a call, and choose when to continue. An executing
call shows **Running** and the elapsed time beside its name, including while
the image model renders.

| Tool | What happens when it runs |
| --- | --- |
| HTML preview | Displays a self-contained interactive document in a sandboxed frame. Inline styles, scripts, and event handlers work there. Drag the resize handle to adjust the frame. Use the image URI returned by **Generate image** as an image source, such as `<img src="loom:image/4">`. **Download HTML** saves the document with its referenced images embedded. |
| Code mode (JS) | Runs an async function body in a fresh offline worker. The return value or console output goes back to the model. **Stop** terminates the run. |
| Image generation | Sends the model's image prompt to the selected image deployment and displays the returned image. This option appears when an image deployment is available. |
| Function schemas | Offers the supplied function definitions to the model. Enter the results for those calls in the transcript. |

Under **Tools → MCP servers…**, enter a Streamable HTTP server URL and choose
**Discover**. Inspect the returned descriptions and input schemas, enable the
tools you want, and choose **Apply to chat**. Automatic execution requires an
explicit grant for each remote tool as well as the chat's auto-run setting.
Calls to the same endpoint share its connection and can return in any order.
Large tool results fold in the transcript and expand on demand.

MCP requests go directly from the browser to the chosen server. A
cross-origin endpoint must permit the workspace's origin and request headers
through CORS. For a stateful endpoint it must also expose `Mcp-Session-Id`
so the browser can continue the session. Enter bearer tokens or API keys
in **Credential · this tab**. Credentials live in tab memory. The saved
catalog contains server addresses and tool schemas, so use the credential
field for secrets.

## Work with agent sessions

Enable **Tools → Agent sessions** in a chat with a tool-capable model. A
parent can name peers and give them each other's addresses in one reply.
For example, it can issue these two `spawn_agent` calls together.

```json
[
  {"id": "scout", "task": "Find the relevant files and send their paths to loom:chat/reviewer."},
  {"id": "reviewer", "task": "Call wait_for_message for the paths from loom:chat/scout, then review them and report your recommendation."}
]
```

The names are case-sensitive and shared by all descendants of this chat.
Use 1–31 ASCII characters, starting with a letter or digit. Later characters
can also be periods, underscores, or hyphens. A second spawn claiming an
occupied name returns an error. Separate chat families can reuse names.
Omit `id` to get an automatically generated address.
The **Subagents** divider marks the end of the messages and shows how many
agents are active. Each row shows its chat name, current
activity, and a short excerpt of its assignment when available. Live replies
share their sparkline and token rate with the row. Parked agents show
**Waiting for mail**. New messages appear above the list. Auto-scroll follows
working and queued agents as they wake. When they park or finish, they move
below the follow position. Scroll down to inspect waiting agents and up to
four recent idle agents. Reading older messages or scrolling inside the list
keeps your place. The list grows to fit active rows up to 35% of the
transcript height. Drag its lower-right corner to set a smaller limit, or focus
the list and use the up and down arrow keys. **Home** resets the height.
The browser remembers your choice for this server. Incognito keeps it in the tab.

Select a row to open its conversation. Watching an agent leaves a parked
parent asleep. During a voice turn,
checkpoint operation, or foreground turn with compaction enabled, the workspace
opens the selected agent when the operation finishes.

Choose **Agents (N)…** in the chat picker to see this chat's agents, including
agents they spawned. Search by name or ID and open a transcript to inspect it,
answer a pending tool call, or stop that agent. Browser **Back** and **Forward**
retrace the chats you visit. The **Agent of** link goes directly to the
family's chat. Pin an agent for direct access from the chat picker.
Agent calls and incoming mail each occupy one expandable line. Delivery and
wait receipts fit on one line. A parked wait shows elapsed time until the next
accepted input, and the completed duration stays in the transcript and export.
Transcript reads with a body expand for inspection and copying. Calls show
the destination and keep the reply's token count, rate, and sparkline visible.
Open a line to read the full message, inspect arguments,
or run a pending tool. Replies that include prose keep their usual layout.
Deliveries identify each sender, including when several peers report in one
turn. Exports keep these labels. The model receives each sender's full
`loom:chat/…` address so it can reply.

| Tool | What the model receives |
| --- | --- |
| `spawn_agent(task, id?, preset?, model?, instructions?, timeout_seconds?)` | The new chat's `loom:chat/…` URI. Work starts independently. The task becomes its first input. By default it uses the caller's model and settings. A project preset can supply instructions, an output limit, and a model. The tool lists available presets and chat models. An explicit model overrides the preset, and instructions append to its system prompt. An optional time limit covers each assignment, including tools and waits. |
| `send_message(session, message)` | A delivery receipt. The addressee starts a turn when idle or reads the message after its current turn. Parents and siblings can exchange the same session IDs within their conversation family. |
| `wait_for_message(timeout_seconds?)` | Parks until any peer sends mail, a human sends input, or the optional timer expires. On expiry, the model receives **Wait timed out** and can decide what to do next. |
| `interrupt_agent(session)` | Ends the current assignment of a direct child. Outstanding tool calls receive an interruption receipt, and the child reports the interruption to its spawner. A later message can give it new work. |
| `read_session(session)` | A bare address opens the latest saved entry. Append `#1` to start at the beginning. Each read returns up to 2,048 UTF-16 code units, and a **Next** URI continues at the next passage or entry. Each report includes an excerpt and a URI pointing directly to its answer. |

When a message, assignment, report, or transcript read mentions an image URI,
the recipient gets a local reference such as `loom:image/24.1`. Use that URI in
an HTML preview or forward it to another peer. The receiving chat retains the
pixels in its history, forks, and JSON exports. Only the URI enters the model's
text context.

The child receives its assignment, both agents' addresses, and a note
that its final answer goes back to its spawner after each assignment.
To hand work to an existing named agent, send to its name or full URI.
The parent can call `wait_for_message` in the same batch as its spawns.
Parked sessions release their inference requests. Choose **Cancel wait** on
the open wait or press **Esc** in its chat to wake the model with
**Interrupted by user**. Its completed tool results stay in order. Both tool
timeouts take whole seconds and default to unlimited. The browser saves the
deadline and checks elapsed time when the conversation family reopens.
**Auto-run tools** and individual MCP grants also apply to
delegated work. The browser tab runs the sessions. When returning after a
reload, open a chat with an interrupted turn or queued mail and choose
**Resume agent**. An outstanding tool call waits for your decision.
Incognito keeps the whole family in the tab. A JSON import or history fork
starts a separate family.

## Keep, branch, or move a chat

**Project** selects a browser-local workspace. Use that picker to create or
delete a project. **Chat** switches conversations and offers **Delete chat…**.
Use **New**, **Import**, **Export**, **Rename**, or **Pin** on the chat toolbar.
**Ctrl+K** (**⌘+K** on macOS) searches chat titles and message text in the
current project. Projects, sessions, attachments, and preview sizes live in
IndexedDB for this browser origin and server mount. Clearing site data
removes them.

Use **Fork here** on an eligible live reply to reserve its retained KV state.
The branch displays the server-confirmed checkpoint position. **Fork from
history** starts at the selected message using the saved transcript. The
first reply in the branch reports how many prompt tokens the server actually
reused, when the model supplies usage. **Edit in fork**, **Retry**, and
**Compare…** preserve the original conversation while you change the input,
model, or sampling settings.

Choose **Undo last turn** beside **Send** to reopen your most recent input
and attachments in a history fork. The parent chat keeps the original
reply and tool results. Edit the draft and send it when you're ready.
The server can reuse the matching prefix on that request.

Open **Compaction** and choose **Compact now**, or send `/compact`, to
continue in a shorter fork. The selected chat model summarizes the completed
conversation. **Keep in summary** can name facts to carry forward, such as
issue IDs or source URLs. The fork and its JSON export retain the full
transcript. Subsequent requests start at the latest summary. The parent link
opens the original chat, and an unsent draft stays available.

**Offer compact tool** offers `compact_chat`. Its argument is the model's
own summary. The usual **Auto-run tools** setting controls
execution. **Auto-compact at context %** starts a summary when the next
prepared request reaches the percentage you enter, including requests that
return tool results. An empty threshold turns this off. Automatic compaction
requires a model that advertises a context window and input-token counting.
Both settings start off. Leave room for the model to read the current
history and write its summary. If a single tool result already exceeds the
context window, choose a model with more context or fork at an earlier
reply. A cancelled or failed summary leaves the original chat available.

**Export** or `/export` downloads a conversation JSON file, including
attachments, tool output, and preview sizes. On another server, choose
**Import**, pick the file, select an available model, and continue.
The import gets a fresh session identity. KV checkpoints belong to the
original server. Remote-tool grants and credentials stay with the browser
that granted them.

New chat replies also retain the generation options and tool schemas sent
for that turn. This includes replies interrupted with **Stop**. A developer
can extract a native chat request from the export and post it to a server to
investigate a response. The saved transcript supplies the previous tool results.

**Incognito** keeps its chats and tool configuration in tab memory.
Reloading or closing the page discards them. Inference still sends the
conversation to the selected deployment, and running a remote tool sends
its arguments to the configured MCP endpoint.

## Speak and inspect a turn

**Dictate** records a message through a prepared recognition model. Choose
**Finish dictation** to insert the transcript at the cursor. **Voice** also
accepts recorded audio files. To hear replies, select a speech model and
enter a voice ID accepted by that deployment.

With chat, recognition, and speech models available, choose **Start voice chat**.
A pause ends your utterance. The workspace
transcribes it, submits the chat turn, plays the reply, then listens again.
Microphone capture requires permission and a secure browser context such as
HTTPS or localhost.

Each streamed reply shows activity, including prefill progress when the
server reports it and tool arguments while they arrive. Select a bar under
**Tokens by turn** to inspect an earlier turn's prompt, cache, output, and
latency figures.
On a completed reply, select its decode rate to open **Turn inspector**. The
server measures queue time, fresh-prompt throughput, and decode throughput.
Decode starts after the first observed output group. A single group has no
decode interval. Speculative runs with reported draft counts show the fraction
accepted. **Browser elapsed** includes transport and streaming. Servers that
omit timing measurements show the end-to-end average on the reply.

Image replies and image tool results link to time-to-image. Dictation and
voice input report the recognition service time and real-time factor (service
time divided by audio duration). **All server measurements** includes native
phase timings and batch counts. Conversation exports retain the measurements
attached to each turn.

Open **Telemetry** in a second tab for server-wide activity. An open
background tab retains up to 512 samples per chart and draws them
when you return. [Read the telemetry graphs](observe-model-server.md#watch-the-live-dashboard)
