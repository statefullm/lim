
// Scratch: isolate the quadratic.  Workload modes:
//   prose  -- short lines, \n\n every 16 lines (break commits)
//   oneline -- one long paragraph, no breaks (force-commit path only)
//   fence  -- one fence for the whole payload (fence-continuation path)
// One \x06-prefixed line per frame (the degenerate production shape).
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadViewer, REPO_ROOT } from './harness.mjs';

const mode = process.argv[2] || 'prose';
const kbs = (process.argv[3] || '1024,2048').split(',').map(Number);
const viewerJsPath = process.argv[4] || path.join(REPO_ROOT, 'viewer.js');

function genWorkload(N, mode) {
  const T6 = '\x06', T7 = '\x07';
  const lines = [];
  let total = 0, i = 0, sinceBreak = 0;
  const addLine = (s) => { lines.push(s); total += s.length + 1; };
  if (mode === 'fence') {
    addLine('```python');
    while (total < N)
      addLine('result = process(input_' + (i++) + ')   # a longer fence line');
    addLine('```');
  } else if (mode === 'oneline') {
    let para = '';
    while (para.length < N) para += 'word';
    lines.push(para);
  } else {
    while (total < N) {
      if (++sinceBreak >= 16) { addLine(''); sinceBreak = 0; continue; }
      addLine('Step ' + (i++) + ': consider the approach and validate the assumptions.');
    }
  }
  const frames = lines.map((l) => T6 + l + '\n');
  frames.push(T7);
  return frames;
}

const label = mode + ' ' + path.basename(viewerJsPath);
for (const k of kbs) {
  const N = k * 1024;
  const frames = genWorkload(N, mode);
  const v = await loadViewer(viewerJsPath);
  v.open();
  const t0 = process.hrtime.bigint();
  for (const f of frames) v.feed(f);
  const ms = Number(process.hrtime.bigint() - t0) / 1e6;
  v.close();
  console.log(label + ': N=' + String(k).padStart(5) + ' KB  frames=' +
              String(frames.length).padStart(6) + '  ' + ms.toFixed(0) + ' ms');
}

