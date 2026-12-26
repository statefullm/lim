// Record the LIM browser stream to a corpus file (tests/viewer/corpus).
//
// Connects to the RUNNING limServer's /ws endpoint with the token from
// LIM_CONFIG_DIR/lim.viewer_url (the URL lim prints) and appends every text
// frame it receives -- exactly what a browser tab sees -- to OUT, with the
// frame lengths recorded to OUT.idx so the replay harness can feed frames
// with their original boundaries.
//
// Usage: node tests/viewer/record_ws.mjs OUT [--idle SECS]
//
// One session per file: start the recorder BEFORE `coder` (it waits for the
// server, retrying every 2s), send your prompt, wait for the response,
// /quit, then stop:
//   - Ctrl+C immediately, or
//   - let it exit on its own: no bytes for --idle seconds (default 20)
//     after a turn end (\x07) -> clean exit.
// Wait for the "recorded N bytes" line before starting the next session, or
// the next session's bytes will pollute this file.  Note: if the server has
// already broadcast a speed frame in a previous session, one replayed speed
// frame (a \x05 payload) is recorded before the first session byte -- that
// is what a real browser tab connecting at this moment would see.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { WebSocket } from 'ws';

let out = null;
let idle = 20;
for (let i = 2; i < process.argv.length; i++) {
  if (process.argv[i] === '--idle') idle = parseFloat(process.argv[++i]);
  else if (!out) out = process.argv[i];
}
if (!out) {
  console.error('usage: record_ws.mjs OUT [--idle SECS]');
  process.exit(2);
}

const cfgDir = process.env.LIM_CONFIG_DIR ||
               path.join(os.homedir(), '.config', 'lim');
let line;
try {
  line = fs.readFileSync(path.join(cfgDir, 'lim.viewer_url'), 'utf8').trim();
} catch (e) {
  console.error('cannot read ' + cfgDir + '/lim.viewer_url -- ' +
                'is the browser server running?');
  process.exit(1);
}
const parts = line.split('#token=');
if (parts.length !== 2) {
  console.error('lim.viewer_url has no #token= fragment: ' + line);
  process.exit(1);
}
const wsUrl = parts[0].replace(/^http/, 'ws')
                      .replace(/\/viewer\.html$/, '') +
              '/ws?token=' + encodeURIComponent(parts[1]);

const bytesOut = fs.openSync(out, 'a');
const idxOut = fs.openSync(out + '.idx', 'a');
let n = 0, sawTurnEnd = false, lastByte = 0, open = false, stopped = false;

function stop(reason) {
  if (stopped) return;
  stopped = true;
  fs.closeSync(bytesOut);
  fs.closeSync(idxOut);
  clearInterval(tick);
  console.error((reason ? reason + ': ' : '') + 'recorded ' + n +
                ' bytes -> ' + out);
  process.exit(0);
}
process.on('SIGINT', () => stop('interrupted'));
const tick = setInterval(() => {
  if (open && sawTurnEnd && Date.now() - lastByte > idle * 1000)
    stop('idle after turn end');
}, 500);

function connect() {
  if (stopped) return;
  const ws = new WebSocket(wsUrl);
  ws.on('open', () => {
    open = true;
    console.error('recording ' + out + ' -- send the prompt, /quit, then ' +
                  'Ctrl+C (auto-stop: ' + idle + 's idle after a turn end)');
  });
  ws.on('message', data => {
    const b = Buffer.from(data);
    fs.writeSync(bytesOut, b);
    fs.writeSync(idxOut, String(b.length) + '\n');
    n += b.length;
    lastByte = Date.now();
    if (b.includes(7)) sawTurnEnd = true; // \x07 SEG_TURN_END
  });
  ws.on('error', e => {
    if (open) console.error('ws error: ' + e.message);
    else console.error('connect failed (' + e.message + '); retrying in 2s');
  });
  ws.on('close', () => {
    if (open) stop('connection closed');
    else if (!stopped) setTimeout(connect, 2000);
  });
}
connect();

