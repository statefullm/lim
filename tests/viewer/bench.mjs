// Linearity benchmark (phase 5): synthesize a streaming workload of total
// text size N and measure wall time for the full parse+render replay.
//
// Workload: one SEG_THINK segment (the degenerate case phase 1 targeted:
// think streams are line-sized chunks).  Think-style text: many short lines
// (occasional \n\n paragraph breaks), a long fenced block mid-stream (the
// fence-continuation path), more lines.  Frames are one \x06-prefixed line
// each -- exactly the wire shape of lim's batched think flushes (phase 1:
// flush on newline / 1 KB) -- plus a final \x07 turn end.
//
// Linearity signature: ~2x wall time per doubling of N (within +/-50%).
// ~4x per doubling means a quadratic survived.  Run against the repo's
// viewer.js (after) and ref/viewer.old.js (the pre-phase-2 viewer, byte-
// identical to git 068919729:viewer.js) for the before/after evidence.
//
// Usage: node bench.mjs [viewer.js path] [sizes in KB, comma-separated]
//   default: repo viewer.js; 128,256,512,1024

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadViewer, REPO_ROOT } from './harness.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const viewerJsPath = path.resolve(process.argv[2] ||
                                  path.join(REPO_ROOT, 'viewer.js'));
const kb = process.argv[3]
  ? process.argv[3].split(',').map(Number)
  : [128, 256, 512, 1024];

// Workload of total text size ~N chars as frames (see header).
function genWorkload(N) {
  const T6 = '\x06', T7 = '\x07';
  const lines = [];
  let total = 0, i = 0, sinceBreak = 0;
  const addLine = (s) => { lines.push(s); total += s.length + 1; };
  // Leading think lines; a blank line every 16 so the break-commit path
  // (not only the >2000 force commit) is exercised.
  while (total < Math.floor(N * 0.3)) {
    if (++sinceBreak >= 16) { addLine(''); sinceBreak = 0; continue; }
    addLine('Step ' + (i++) + ': consider the approach and validate the assumptions.');
  }
  // Long fenced block mid-stream: the fence-continuation path (commits
  // append to the stashed <pre><code> while the fence stays open).
  addLine('```python');
  while (total < Math.floor(N * 0.7))
    addLine('result = process(input_' + (i++) + ')   # a longer fence line');
  addLine('```');
  while (total < N) {
    if (++sinceBreak >= 16) { addLine(''); sinceBreak = 0; continue; }
    addLine('Step ' + (i++) + ': conclude the reasoning and move on to the next point.');
  }
  const frames = lines.map((l) => T6 + l + '\n');
  frames.push(T7);
  return frames;
}

const label = path.basename(viewerJsPath);
const results = [];
for (const k of kb) {
  const N = k * 1024;
  const frames = genWorkload(N);
  const v = await loadViewer(viewerJsPath);
  v.open();
  // The final \x07 (turn end) frame is timed separately: before phase 6 it
  // paid O(fence) (the wait's one-shot finish); afterwards O(<2 KB residual
  // + held state).
  const t0 = process.hrtime.bigint();
  for (let i = 0; i + 1 < frames.length; i++) v.feed(frames[i]);
  const t1 = process.hrtime.bigint();
  v.feed(frames[frames.length - 1]);
  const t2 = process.hrtime.bigint();
  const ms = Number(t1 - t0) / 1e6;
  const msFinal = Number(t2 - t1) / 1e6;
  const domKb = v.dom().length / 1024;   // sanity: the render produced output
  v.close();
  results.push({ k, ms });
  console.log(label + ': N=' + String(k).padStart(5) + ' KB  frames=' +
              String(frames.length).padStart(6) + '  ' +
              String(ms.toFixed(0)).padStart(7) + ' ms  (final frame ' +
              msFinal.toFixed(0) + ' ms)  (DOM ' + domKb.toFixed(1) + ' KB)');
}
const ratios = [];
for (let i = 1; i < results.length; i++)
  ratios.push((results[i].ms / results[i - 1].ms).toFixed(2) + 'x');
console.log(label + ' doubling ratios: ' + ratios.join(', '));
