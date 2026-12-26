# Recorded stream corpus

Raw LIM browser streams (what a browser tab receives over /ws), replayed by
`run.mjs` through the full viewer for the DOM invariance checks of phases 2-5.

- `*.bin` -- the raw concatenation of the WebSocket text frames of one lim
  session (the raw FIFO bytes: `\x02`..`\x07` segment prefixes + content).
- `*.idx` -- frame lengths in bytes, one per line, in order: the original
  frame boundaries, so the replay feeds frames exactly as the server
  broadcast them.

Recorded with `node tests/viewer/record_ws.mjs <file>` (ws client with the
token from `LIM_CONFIG_DIR/lim.viewer_url`; frame boundaries included). One
session per file; the recorder waits for the server, so start it before
`coder`, and wait for its "recorded N bytes" line before the next session.
If the server has already broadcast a speed frame in a previous session, one
replayed `\x05` speed frame leads the file -- that is what a browser tab
connecting at that moment would see, and it is harmless for replay (speed
segments update the status bar and are filtered out of the segment list).

## Sessions

- `prose-tools.bin` -- prose + tool-call heavy (read_files/search_file/
  edit_file/exec_shell/web_search traffic: `\x03` labels, `\x04` results,
  `\x02` prose, `\x05` speed).  Model: Qwen3.8-27B-Q6_K.
- `think-heavy.bin` -- long thinking turn with fenced code inside the
  thinking block (`\x06` streamed in line/1 KB chunks per phase 1), then a
  short answer.  Model: Qwen3.8-27B-Q6_K.

