// Reference (pre-phase-2) implementations of the two pure string
// builders, copied VERBATIM from the pre-phase-2 viewer.js -- the
// spec for the differential tests is the old output. Do not edit.

// Extracted verbatim from viewer.js (pre-phase-2) line ranges:
//   25-27   HTML_SENTINEL_CHAR / HTML_ESCAPE_CHAR
//   117-151 htmlUnescapeSentinels (+ doc comment)
//   302-314 isFenceMarker (+ doc comment), dependency of maskCodeRegions
//   730-948 maskCodeRegions (+ section header and doc comment)

        /* Browser escape contract characters (mirrors tokens.h) */
        const HTML_SENTINEL_CHAR = '%';   // Sentinel char: used in lt, gt, mth_N
        const HTML_ESCAPE_CHAR   = '\\';  // Escape char for HTML sentinels

        // Unescape lt and gt sentinel tokens before DOM insertion.
        // Uses HTML_ESCAPE_CHAR as escape char (same as C++ side, mirrors parsers.cc).
        // Example when HTML_SENTINEL_CHAR='|' and HTML_ESCAPE_CHAR='\'
        // Escaped: |\lt| -> literal text |lt|
        // Raw:     |lt|  -> HTML entity &lt;
        function htmlUnescapeSentinels(str) {
            var result = '';
            var i = 0;
            while (i < str.length) {
                if (str[i] === HTML_SENTINEL_CHAR) {
                    var j = i + 1;
                    var bs = 0;
                    while (j < str.length && str[j] === HTML_ESCAPE_CHAR) { bs++; j++; }
                    if (j + 3 <= str.length) {
                        var s3 = str.substring(j, j + 3);
                        var sentinel_end = HTML_SENTINEL_CHAR;
                        if (s3 === 'lt' + sentinel_end) {
                            if (bs > 0) { result += HTML_SENTINEL_CHAR; for (var b = 0; b < bs - 1; b++) result += HTML_ESCAPE_CHAR; result += 'lt' + sentinel_end; }
                            else { result += '&lt;'; }
                            i = j + 3; continue;
                        }
                        if (s3 === 'gt' + sentinel_end) {
                            if (bs > 0) { result += HTML_SENTINEL_CHAR; for (var b = 0; b < bs - 1; b++) result += HTML_ESCAPE_CHAR; result += 'gt' + sentinel_end; }
                            else { result += '&gt;'; }
                            i = j + 3; continue;
                        }
                    }
                }
                result += str[i++];
            }
            // Fix marked's double-escaping of & inside <code> blocks.
            // C++ sends & -> &amp;, but marked escapes &amp; -> &amp;amp; inside code.
            result = result.replace(/&amp;amp;/g, '&amp;');
            return result;
        }

        // True if the ``` at tail[i] begins a fenced code block.  Per CommonMark a
        // fence only starts at the beginning of a line (up to 3 leading spaces); a
        // ``` in the middle of a line (e.g., prose that mentions backticks, or an LLM
        // reasoning about markdown) is literal text, NOT a fence.  Treating it as one
        // corrupts the fence counter, which stalls progressive rendering and can
        // force-collapse a still-active thinking block.
        function isFenceMarker(tail, i) {
            var spaces = 0;
            var k = i;
            while (k > 0 && tail[k - 1] === ' ') { spaces++; k--; }
            if (spaces > 3) return false;
            return k === 0 || tail[k - 1] === '\n';
        }

        /* ------------------------------------------------------------------ */
        /*  Code region masking (O(N))                                        */
        /* ------------------------------------------------------------------ */
        /*  A '$' inside a code span or fenced block is a shell/env reference, */
        /*  never a math delimiter -- and rendered LaTeX in code we might      */
        /*  cut and paste would be useless.  So before math extraction, the   */
        /*  content of all code regions is masked out and restored verbatim   */
        /*  (still C++-escaped) after marked.parse().                         */
        /*                                                                     */
        /*  Complexity: one forward scan -- the index only moves forward.     */
        /*  Inline spans are handled per line: all backtick runs on the line  */
        /*  are gathered in a single pass and matched to same-length closers  */
        /*  with monotonically advancing per-length pointers, so every run is */
        /*  visited a bounded number of times even when many backticks are    */
        /*  unpaired -- strictly O(N) over the whole text.                    */
        /*                                                                     */
        /*  Streaming: a delta can start inside a fence opened by an earlier  */
        /*  delta (forced mid-fence render), so the caller passes the fence   */
        /*  parity at the delta's start; the parity at the delta's end is     */
        /*  returned for the next call.                                        */
        function maskCodeRegions(text, startInFence) {
            var codeContents = [];
            var out = [];
            var i = 0, L = text.length;
            var inFence = !!startInFence;
            var fenceRunLen = 3;          // opener run length (unknown if startInFence)
            var fenceIndent = 0;          // opener's leading spaces (sentinel alignment)
            var fenceBuf = '';            // pending fence content lines
            var heldLine = '';            // final candidate closer line, held for next delta
            var lineStart = 0;            // start of the current line

            // If the text itself contains %code_N% tokens (LLM output), use a
            // different placeholder family to avoid a restore collision (same
            // idea as the mth escape system).
            var prefix = /%code_\d+%/.test(text) ? 'codeB_' : 'code_';

            function pushTo(pos) {
                if (pos > i) out.push(text.substring(i, pos));
                i = pos;
            }

            function flushFence(withNewline) {
                if (fenceBuf !== '') {
                    codeContents.push(fenceBuf);
                    // Emit the sentinel at the fence opener's indent: a
                    // column-0 sentinel is shallower than an indented fence's
                    // enclosing list item, which would make marked close the
                    // fence empty and demote the sentinel to prose (the fence
                    // content leaking out below the box as a paragraph).
                    out.push(' '.repeat(fenceIndent) +
                             HTML_SENTINEL_CHAR + prefix + (codeContents.length - 1) +
                             HTML_SENTINEL_CHAR + (withNewline ? '\n' : ''));
                }
                fenceBuf = '';
            }

            // Inline code spans for one line, in one pass.  i sits at the
            // line's first backtick (not a fence).  All backtick runs on the
            // line are gathered in a single forward scan, then each opener is
            // matched to the next same-length run (the closer) using a
            // monotonically advancing pointer per run length -- each run is
            // visited a bounded number of times, so this is O(line length)
            // even with many unpaired backticks.  Spans are same-line only
            // (cross-line spans are pathological in LLM output; the
            // restriction keeps line structure intact).  Different-length
            // runs inside a span are content.
            function processLineSpans() {
                var lineEnd = text.indexOf('\n', i);
                if (lineEnd === -1) lineEnd = L;

                var runs = [];
                var r = i;
                while (r < lineEnd) {
                    if (text[r] === '`') {
                        var r2 = r;
                        while (r2 < lineEnd && text[r2] === '`') r2++;
                        runs.push({ start: r, end: r2, len: r2 - r });
                        r = r2;
                    } else {
                        r++;
                    }
                }

                var emit = i;
                var nextFor = {};   // run length -> candidate index in runs
                var idx = 0;
                while (idx < runs.length) {
                    var op = runs[idx];
                    var q = (nextFor[op.len] !== undefined) ? nextFor[op.len] : (idx + 1);
                    while (q < runs.length &&
                           (runs[q].len !== op.len || runs[q].start < op.end)) q++;
                    nextFor[op.len] = q;
                    if (q < runs.length) {
                        var cl = runs[q];
                        if (op.start > emit) out.push(text.substring(emit, op.start));
                        codeContents.push(text.substring(op.end, cl.start));
                        out.push('`' + HTML_SENTINEL_CHAR + prefix + (codeContents.length - 1) +
                                 HTML_SENTINEL_CHAR + '`');
                        emit = cl.end;
                        idx = q + 1;   // closer is consumed
                    } else {
                        // No same-length closer on the line: literal backticks.
                        if (op.end > emit) out.push(text.substring(emit, op.end));
                        emit = op.end;
                        idx++;
                    }
                }
                if (lineEnd > emit) out.push(text.substring(emit, lineEnd));
                if (lineEnd < L) out.push('\n');   // preserve line structure
                i = (lineEnd < L) ? lineEnd + 1 : L;
                lineStart = i;
            }

            // If we start inside a fence opened by an earlier delta, the
            // previous delta's marked auto-closed its fence; open a synthetic
            // one here so this delta's remaining fence content (and its real
            // closer line) forms a complete code block as well.
            if (inFence) out.push('```\n');

            while (i < L) {
                if (inFence) {
                    // Consume one line; check if it closes the fence: at most 3
                    // leading spaces, a backtick run of length >= fenceRunLen,
                    // then only spaces.
                    var ce = text.indexOf('\n', i);
                    var line = text.substring(i, ce === -1 ? L : ce);
                    var p = 0;
                    while (p < line.length && line[p] === ' ') p++;
                    var ls = p, rb = 0;
                    while (p + rb < line.length && line[p + rb] === '`') rb++;
                    var rest = line.substring(p + rb);
                    if (ls <= 3 && rb >= fenceRunLen && rest.replace(/ /g, '') === '') {
                        flushFence(true);
                        out.push(line + (ce === -1 ? '' : '\n'));
                        i = (ce === -1 ? L : ce) + 1;
                        inFence = false;
                        lineStart = i;
                        continue;
                    }
                    if (ce === -1) {
                        // Final line, no newline yet.  If it is a closer-line
                        // CANDIDATE (<=3 spaces + only backticks), the line may
                        // still complete into a closer with the next delta --
                        // hold it out of the content so the next commit can
                        // judge the COMPLETED line (a closer split across a
                        // commit boundary would otherwise leave a stray
                        // backtick in the content and never close the fence).
                        if (/^ {0,3}`*$/.test(line)) {
                            heldLine = line;
                        } else {
                            fenceBuf = fenceBuf === '' ? line : fenceBuf + '\n' + line;
                        }
                        i = L;
                        break;
                    }
                    fenceBuf = fenceBuf === '' ? line : fenceBuf + '\n' + line;
                    i = ce + 1;
                    lineStart = i;
                    continue;
                }

                if (text[i] !== '`') {
                    // Literal text up to the next backtick (chunked: one push).
                    var nb = text.indexOf('`', i);
                    var stop = nb === -1 ? L : nb;
                    var seg = text.substring(i, stop);
                    var nl = seg.lastIndexOf('\n');
                    if (nl !== -1) lineStart = i + nl + 1;
                    out.push(seg);
                    i = stop;
                    continue;
                }

                // A backtick run.
                var j = i;
                while (j < L && text[j] === '`') j++;
                var n = j - i;

                // Fence opener?  Same rule as isFenceMarker(): a run of 3+
                // backticks at text start or after \n, with at most 3 leading
                // spaces.
                var b = i, sp = 0;
                while (b > 0 && text[b - 1] === ' ' && sp < 3) { b--; sp++; }
                if (n >= 3 && (b === 0 || text[b - 1] === '\n')) {
                    // Emit the opening fence line (info string) verbatim.
                    var nl2 = text.indexOf('\n', j);
                    pushTo(nl2 === -1 ? L : nl2 + 1);
                    i = nl2 === -1 ? L : nl2 + 1;
                    inFence = true;
                    fenceRunLen = n;
                    fenceIndent = sp;
                    lineStart = i;
                    continue;
                }

                // Inline spans: process the whole line in one pass.
                processLineSpans();
            }
            pushTo(L);
            var fenceOpen = inFence;
            var bufAtEnd = fenceBuf;            // capture before flushFence clears it
            if (fenceOpen) flushFence(false);   // unclosed fence at end of delta
            return { text: out.join(''), codeContents: codeContents,
                     prefix: prefix, endParity: fenceOpen ? 1 : 0,
                     // Fence state for the next delta (fence-continuation
                     // append): the last content line lacks its \n (the delta
                     // ended mid-line, so the next append needs no leading
                     // newline -- a held closer candidate completes a line,
                     // so it does not count as mid-line), the fence already
                     // has content (so the next append does need one), the
                     // opener's run length (3 = unknown when resuming across
                     // a delta boundary), and the held closer candidate line
                     // (the next commit judges the COMPLETED line).
                     endMidLine: fenceOpen && bufAtEnd !== '' && heldLine === '' &&
                                 text.charAt(L - 1) !== '\n',
                     endHasContent: fenceOpen && bufAtEnd !== '',
                     endFenceRunLen: fenceOpen ? fenceRunLen : 0,
                     endHeldLine: fenceOpen ? heldLine : '' };
        }

export { htmlUnescapeSentinels, maskCodeRegions };
