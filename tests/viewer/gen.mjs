
// Shared generators for the tests/viewer harness: the deterministic RNG,
// the sentinel-heavy TOKENS alphabet (shared by the pure-phase fuzz and the
// fuzz replay), and the random chunked-stream generator for the fuzz replay
// (run.mjs and debug scripts import these so they always agree).

// Deterministic (fixed seed): every run tests the same inputs.
export function makeRng(seed) {
  let s = seed >>> 0;
  return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
}

// The token alphabet targets the builders' and the scanner's special cases:
// sentinel escape tokens (raw / escaped / double-escaped / partial), amp
// entities, mth sentinels, backtick runs and fence openers/closers at
// various indents, $$ runs, and prose with \n\n paragraph breaks.
export const TOKENS = [
  'the quick brown fox 0123456789', 'a b c', 'word ', ' ', '\n', '\n\n',
  'x=1; y=2\n', '- item', '1. item', '2) item', '## header', '#h',
  '%lt%', '%gt%', '%\\lt%', '%\\gt%', '%\\%\\lt%', '%\\%\\gt%',
  '%lt', '%gt', '%l', '%g', '%', '%%', '%lt%%gt%',
  '&', '&amp', '&amp;', '&amp;amp', '&amp;amp;', '&amp;amp;amp;', '&&',
  '%mth_0%', '%mth_1%', '%mth_7%', '%mth_123456%', '%\\mth_9%',
  '%\mth_123%', '%mth_', '%mth', '%mth_3',
  '`', '``', '```', '````', '``````', '```js', '```python\n',
  '`code`', '`x', 'x`', '``a``', '``a`b``', '`a``b`c`',
  '  ```', '   ```', '    ```', '```\n', '```\ncode\n```',
  '```\nline1\nline2\n```', '````\ninner ``` here\n````',
  '```\nx\n  ```\n', '```\nx\n    ```\n', '```\n```\n',
  '```\ncode```', 'text\n```\nmore\n',
  '$', '$$', '$x$', '$HOME', '$PATH', '$HOME $PATH', '$a$ and $b$',
  '$$x^2$$', '$$\nx\n$$', '$$ $$', '$3 and $5',
];

// Hand-picked streams targeting the paths the random fuzz covers only
// sparsely (arrays of frames, exactly as a browser tab feeds them):
// think-in-unclosed-fence wait (chunked), frame splits mid fence-opener
// and mid sentinel token, the eager same-type merge, bare-prefix and
// untagged fallback frames, speed filtering, a one-chunk fence, the
// force-commit trailing-backtick-run hold, and re-append after turn end
// (non-raw re-render).  No RNG: pure literals.
export function targetedStreams() {
  const T2 = '\x02', T3 = '\x03', T5 = '\x05', T6 = '\x06', T7 = '\x07';
  const out = [];
  // 1. think inside an unclosed fence, >2000 chars, in 100-char frames
  //    (the wait path), fence closed and finished around the turn end.
  {
    let body = '';
    while (body.length < 4000) body += '    line ' + body.length + '\n';
    const frames = [T6 + '```py\n'];
    for (let i = 0; i < body.length; i += 100)
      frames.push(body.substring(i, i + 100));
    out.push(frames.concat(['```\n', T7]));
  }
  // 2. fence opener split across frames (2 + 1 backticks).
  out.push([T2 + '``', '``\nhello world\n```\n\ndone\n', T7]);
  // 3. sentinel token split across frames at a forced mid-fence commit
  //    (the escape-token hold-back) and a fence close with a remainder.
  {
    let pre = '';
    while (pre.length < 2200) pre += 'padding line here\n';
    out.push([T2 + '```\n' + pre, 'tail %l', 't% done\n```\n\ntext after\n', T7]);
  }
  // 4. two same-type prefix+payload units in one frame (eager merge).
  out.push([T2 + 'aa' + T2 + 'bb', ' cc\n\nnext paragraph\n', T7]);
  // 5. bare prefix frame (pendingType at frame end), then the payload.
  out.push([T2, 'hello\n\nworld\n', T7]);
  // 6. untagged chunk after a tool-label segment (fallback append).
  out.push([T3 + '<div class="tool-label">exec_shell</div>', 'extra text\n', T7]);
  // 7. speed segment followed by prose (filter before index-dependent logic).
  out.push([T5 + '12.5 t/s 98%', T2 + 'hello\n\nworld\n', T7]);
  // 8. one-chunk fence in a single frame (full pipeline in one delta).
  out.push([T2 + '```\n' + 'x '.repeat(500) + '\ny '.repeat(500) + '```\n', T7]);
  // 9. long single-paragraph prose (>2000, no break): the force commit.
  out.push([T2 + 'word '.repeat(300), 'tail\n\nnext\n', T7]);
  // 10. trailing line-start backtick run of 2 at the force-commit boundary
  //     (the forceCommitEnd hold), completed into a fence by the next frame.
  out.push([T2 + 'b '.repeat(1100) + '\n``', '`x\ninfo\n', T7]);
  // 11. re-append after turn end: the finished segment re-renders non-raw.
  out.push([T2 + 'first para\n\n', T7, 'second para\n', T7]);
  return out;
}

// One random stream as an array of frames: random segment types (prose and
// thinking dominate, as in production), 1 B - 64 KB pieces from the
// sentinel-heavy TOKENS alphabet, occasional untagged continuation chunks
// (the no-prefix fallback path), an optional turn end, and random frame
// cuts -- including bare 1-byte frames, which are bare-prefix frames when
// the cut lands on a prefix (the pendingType-at-frame-end path).  A 64 KB
// per-stream budget keeps 1k streams quick.  Deterministic (fixed seed).
export function genFuzzStream(rnd) {
  const pick = a => a[Math.floor(rnd() * a.length)];
  const types = ['\x02', '\x02', '\x02', '\x06', '\x06', '\x03', '\x04', '\x05'];
  const pieceSize = budget =>
      Math.min(budget, 1 + Math.floor(Math.pow(rnd(), 3) * 65536));
  let budget = 65536;
  let bytes = '';
  const nSeg = 3 + Math.floor(rnd() * 12);
  for (let s = 0; s < nSeg && budget > 64; s++) {
    let payload = '';
    const want = pieceSize(budget);
    while (payload.length < want) payload += pick(TOKENS);
    bytes += pick(types) + payload;
    budget -= payload.length + 1;
    if (rnd() < 0.15 && budget > 64) {
      let un = '';
      const wantU = pieceSize(budget);
      while (un.length < wantU) un += pick(TOKENS);
      bytes += un;
      budget -= un.length;
    }
  }
  if (rnd() < 0.8) bytes += '\x07';   // turn end: the finishAllRawSegments sweep

  const frames = [];
  let off = 0;
  while (off < bytes.length) {
    let len = 1 + Math.floor(Math.pow(rnd(), 2) * 2048);
    if (rnd() < 0.1) len = 1;
    if (off + len > bytes.length) len = bytes.length - off;
    frames.push(bytes.substring(off, off + len));
    off += len;
  }
  return frames;
}

