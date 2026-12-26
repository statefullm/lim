// Phase 6 step 2 probe: on a given viewer, show how the code-element text of
// the SAME fence content differs by render path:
//   A: short think fence            (one-shot mask at turn end)
//   B: long think fence, closed     (phase 5: wait -> one-shot at the close;
//                                    phase 6: stash/continuation)
//   C: long prose fence, closed     (stash/continuation in both)
//   D: long think fence, abandoned  (one-shot finish, parity 1 -> stripped;
//                                    continuation in phase 6, stripped too)
// Prints the tail of each code element's textContent so the trailing-newline
// difference is visible.  Expected on the phase 5 viewer: A/B keep the
// terminator, C/D strip it -- confirming the divergence the branch removal
// relies on.
//
// Usage: node probe6.mjs [viewer.js path]   (default: repo viewer.js)
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadViewer, REPO_ROOT } from './harness.mjs';

const viewerJsPath = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(REPO_ROOT, 'viewer.js');

// The shared fence content (identical for B, C, D).
const BODY = Array.from({ length: 100 }, (_, i) =>
  'line ' + String(i).padStart(3, '0') + ' data padding for the probe\n').join('');
const FENCE_OPEN = '```python\n';
const FENCE_CLOSE = '```\n';

function chunked(s) {
  const out = [];
  for (let i = 0; i < s.length; i += 100) out.push(s.slice(i, i + 100));
  return out;
}

const T2 = '\x02', T6 = '\x06', T7 = '\x07';
const cases = [
  ['A short think fence (one-shot at turn end)',
   [T6 + '```c\nhello world\n```\n', T7], '.think-block'],
  ['B long think fence, closed',
   [T6 + FENCE_OPEN, ...chunked(BODY), FENCE_CLOSE, 'more thinking\n\n', T7],
   '.think-block'],
  ['C long prose fence, closed',
   [T2, FENCE_OPEN, ...chunked(BODY), FENCE_CLOSE, 'more prose\n\n', T7],
   'div:not(.think-block)'],
  ['D long think fence, abandoned (never closed)',
   [T6 + FENCE_OPEN, ...chunked(BODY), T7], '.think-block'],
];

const v = await loadViewer(viewerJsPath);
v.open();
console.log('probe: ' + path.basename(viewerJsPath));
for (const [label, frames, scope] of cases) {
  for (const f of frames) v.feed(f);
  const codes = v.win.document.querySelectorAll(scope + ' pre code');
  let desc = '(no code element found)';
  if (codes.length > 0) {
    const t = codes[codes.length - 1].textContent;
    desc = 'tail ' + JSON.stringify(t.slice(-16)) +
      '  len=' + t.length +
      '  trailing-newline=' + (t.endsWith('\n') ? 'yes' : 'no');
  }
  console.log('  ' + label + ': ' + desc);
  v.reset();
}
v.close();