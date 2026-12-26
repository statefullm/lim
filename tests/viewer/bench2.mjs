// Scratch: same think-style workload as bench.mjs, but lines are packed
// into frames of at most `chunk` bytes (one \x06 prefix per line, coarser
// frame cuts).  Isolates per-frame overhead from per-line work.
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadViewer, REPO_ROOT } from './harness.mjs';

const chunk = parseInt(process.argv[2] || '64', 10);
const kbs = (process.argv[3] || '512,1024,2048').split(',').map(Number);
const viewerJsPath = process.argv[4] || path.join(REPO_ROOT, 'viewer.js');

function genWorkload(N) {
  const T6 = '\x06', T7 = '\x07';
  const lines = [];
  let total = 0, i = 0, sinceBreak = 0;
  const addLine = (s) => { lines.push(s); total += s.length + 1; };
  while (total < Math.floor(N * 0.3)) {
    if (++sinceBreak >= 16) { addLine(''); sinceBreak = 0; continue; }
    addLine('Step ' + (i++) + ': consider the approach and validate the assumptions.');
  }
  addLine('```python');
  while (total < Math.floor(N * 0.7))
    addLine('result = process(input_' + (i++) + ')   # a longer fence line');
  addLine('```');
  while (total < N) {
    if (++sinceBreak >= 16) { addLine(''); sinceBreak = 0; continue; }
    addLine('Step ' + (i++) + ': conclude the reasoning and move on to the next point.');
  }
  // Pack lines into frames of <= chunk bytes, each line \x06-prefixed.
  const frames = [];
  let cur = '';
  for (const l of lines) {
    const unit = T6 + l + '\n';
    if (cur.length + unit.length > chunk && cur !== '') { frames.push(cur); cur = ''; }
    cur += unit;
  }
  if (cur !== '') frames.push(cur);
  frames.push(T7);
  return frames;
}

const label = 'chunk=' + chunk + 'B ' + path.basename(viewerJsPath);
for (const k of kbs) {
  const N = k * 1024;
  const frames = genWorkload(N);
  const v = await loadViewer(viewerJsPath);
  v.open();
  const t0 = process.hrtime.bigint();
  for (const f of frames) v.feed(f);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  v.close();
  console.log(label + ': N=' + String(k).padStart(5) + ' KB  frames=' +
              String(frames.length).padStart(6) + '  ' + ms.toFixed(0) + ' ms');
}

