        const outputDiv = document.getElementById('output');
        const statusDiv = document.getElementById('status');
        let speedInfo = '';
        let userScrolledAway = false;  // set when user scrolls up during generation

        // Speaker icon below the export arrow (top-right controls): the
        // audio state, and the control for it.  A click mutes or unmutes here
        // at once and asks lim for the same thing -- the request rides
        // "Aon"/"Aoff" to the server, which relays it to lim over lim.cmds --
        // so lim acts at its next safe point.  The state always travels
        // absolutely, never as a flip, so a repeat click or a second tab
        // cannot disagree with the first.  Whether the speech is audible
        // (the autoplay-locked AudioContext) is a separate concern, reported
        // by the status bar.
        let audioState = 'off';      // the state lim has confirmed (SEG_AUDIO_STATE)
        let audioRequested = null;   // what the icon has just asked for, 'on' or
                                     // 'off' (null: nothing pending).  The glyph and
                                     // the playback gate follow it, so a click is
                                     // visible and a mute audible at once.
                                     // audioState itself is never changed here, so
                                     // the pump's release and the turn-displayed
                                     // uplink keep their exact meaning and the
                                     // deferred prompt stays correct.  A broadcast
                                     // clears it, so the terminal stays
                                     // authoritative.
        const audioIcon = document.getElementById('audioState');
        // Speaker glyphs, built from escapes so this file stays ASCII.
        const AUDIO_ICON_ON  = '\u{1F50A}';  // loud speaker
        const AUDIO_ICON_OFF = '\u{1F507}';  // muted speaker
        function audioShown() {
            return (audioRequested !== null) ? audioRequested : audioState;
        }
        function applyAudioIcon() {
            const shown = audioShown();
            const on = (shown === 'on');
            audioIcon.textContent = on ? AUDIO_ICON_ON : AUDIO_ICON_OFF;
            const tip = 'Audio output: ' + shown +
                        ' (click to turn ' + (on ? 'off' : 'on') + ')';
            audioIcon.title = tip;
            audioIcon.setAttribute('aria-label', tip);
        }
        audioIcon.addEventListener('click', function () {
            if (!wsConn || wsConn.readyState !== 1) {
                setStatus('Disconnected: audio toggle not sent', 'disconnected');
                return;
            }
            // Toggle off what the glyph shows, so a second click before the
            // broadcast lands flips back instead of repeating the same ask.
            const want = (audioShown() === 'on') ? 'off' : 'on';
            audioRequested = want;
            if (want === 'off') audioMuteNow();
            else pumpAudio();
            applyAudioIcon();
            wsConn.send('A' + want);
        });
        applyAudioIcon();
        function setStatus(text, cls) {
            statusDiv.textContent = text;
            statusDiv.className = 'status ' + cls;
        }

        /* ------------------------------------------------------------------ */
        /*  Spoken audio: server-side TTS, client-side playback and pacing   */
        /*                                                                    */
        /*  The server synthesizes each paragraph (Kokoro, on the server --  */
        /*  the slow part) and streams it as a pair: a binary PCM frame      */
        /*  (byte 0x01, uint32-LE rate, int16-LE mono) followed by a         */
        /*  SEG_AUDIO_PARA segment with the paragraph text.  This viewer     */
        /*  enqueues the pairs and plays them with Web Audio, sample-        */
        /*  accurately scheduled; each paragraph's text reaches the page     */
        /*  just before its own audio starts, AUDIO_MIN_GAP between          */
        /*  paragraphs.  The browser owns the playback clock, so display and */
        /*  audio cannot drift.  Fail open: while the gate is off, the       */
        /*  AudioContext is not running (a browser autoplay policy -- some   */
        /*  hosts start it running, a suspended one needs a one-time click), */
        /*  or there is no Web Audio at all, the queued text is released     */
        /*  without audio -- exactly as a closed server gate would be; a     */
        /*  device problem never wedges the display.                         */
        /*                                                                    */
        /*  The uplink (the old render-chunk uplink stays gone) is two       */
        /*  messages: "D<n>" -- the n-th turn's last paragraph has reached   */
        /*  this page (n = the SEG_TURN_ENDs seen; the server counts the     */
        /*  same way) -- and "S" -- everything released so far has reached   */
        /*  this page (the answer to a tool call's display-sync request).    */
        /*  The server's reply byte on lim.events is what defers lim's >>>   */
        /*  prompt, or a tool call held for the speech (LIM_TTS_SYNC), so    */
        /*  the terminal and the page never fall out of step.                */
        /* ------------------------------------------------------------------ */
        const AUDIO_MIN_GAP = 0.5;  // seconds between paragraphs
        // Backlog bounds: NON-held queued playback over
        // AUDIO_QUEUE_MAX_SEC is released as plain text (a long LLM turn
        // must not pile up a multi-hour audio backlog the page chases
        // for minutes); the interrupted-turn hold (the queue at a pause,
        // re-spoken on the resume) is exempt -- it is the user's
        // deliberate hold, not a runaway LLM.
        const AUDIO_QUEUE_MAX_SEC = 180;
        let audioCtx = null;        // AudioContext (lazy).  Its live state
                                    // is the unlock: some hosts (embedded
                                    // editors) start it running, the rest
                                    // start it suspended until a gesture
                                    // resumes it.
        let audioQueue = [];        // {text, buffer, shown, turn}: text is
                                    // the escaped SEG_LLM_TEXT payload, shown
                                    // at the paragraph's audio start; turn is
                                    // the SEG_TURN_ENDs seen at queue time
                                    // (the paragraph's own turn minus one --
                                    // its items precede their turn end on the
                                    // wire)
        let audioPlaying = null;    // the in-flight AudioBufferSourceNode
        let liveSource = null;      // the live node: at most one source may
                                    // sound at a time (a pause/flush whose
                                    // stop() silently failed would otherwise
                                    // keep playing under the replayed
                                    // paragraph -- two offset voices)
        let dyingSource = null;     // the last stopped source, kept so a
                                    // failed stop() is retried before the
                                    // next source starts (a repeat stop is
                                    // a no-op)
        let audioCurrent = null;    // the in-flight paragraph (not in queue)
        let audioCurrentTimer = null;
        let audioNextStart = 0;     // ctx time: when the previous audio ends
        let audioPaused = false;    // the interrupted-turn hold (SEG_AUDIO pause)
        let audioHeldCount = 0;     // queue items exempt from the backlog
                                    // drop: the interrupted-turn hold (the
                                    // whole queue at the pause) -- the
                                    // resume re-speaks it, it is not
                                    // backlog to release as text
        let audioDisplayTurn = -1;  // the turn whose last paragraph is still
                                    // to reach the page: D<audioDisplayTurn>
                                    // is owed (turnDisplayedDue: when it is due)
        let audioTurnCount = 0;     // SEG_TURN_ENDs seen (the n in "D<n>")
        let audioSyncOwed = false;  // lim holds a tool call for the speech:
                                    // "S" is owed once nothing queued or
                                    // in flight is left to display
        let pendingAudioPcm = null; // the binary frame awaiting its SEG_AUDIO_PARA
        let audioHintShown = false; // the one-time "click to enable" status hint
        let audioStateSynced = false; // the first SEG_AUDIO_STATE of this
                                      // connection was seen (its count
                                      // re-syncs audioTurnCount)

        function audioGateOn() {
            return (audioShown() === 'on') &&
                   audioCtx !== null && audioCtx.state === 'running';
        }

        // Stop the live source (if any), remembering it for a retry
        // before the next source starts: a stop() that silently failed
        // is the double-voice desync (the stopped source keeps playing
        // under the replayed paragraph).
        function killLiveSource() {
            if (liveSource) {
                liveSource.onended = null;
                try { liveSource.stop(); } catch (e) { }
                dyingSource = liveSource;
                liveSource = null;
            }
        }

        // Before starting a source: kill a desynced live one and retry
        // the last stopped one (a repeat stop is a no-op; a first stop
        // that did not take is caught).
        function reapStaleSources() {
            if (liveSource) {
                console.warn('[ws] audio: desynced live source at schedule ' +
                             'time (killed it)');
                liveSource.onended = null;
                try { liveSource.stop(); } catch (e) { }
                liveSource = null;
            }
            if (dyingSource) {
                try { dyingSource.stop(); } catch (e) { }
                dyingSource = null;
            }
        }

        // The owed "D<n>" (the n-th turn's last paragraph has reached the
        // page) is due when nothing of the owed turn is still queued.  Its
        // paragraphs were queued BEFORE their own turn end, so they carry
        // tag n-1 (the SEG_TURN_ENDs seen at queue time -- one less than
        // n); a /continue resume drains across the turn end, so items of
        // the resumed (newer) turn -- tags >= n -- may also be queued and
        // never block it.  An in-flight paragraph (already pulled out of
        // the queue) reaches the page when its display timer runs, and the
        // due check fires there: the prompt follows the last paragraph's
        // display -- never a playback-duration heuristic.
        function turnDisplayedDue() {
            if (audioDisplayTurn < 0) return false;
            for (const item of audioQueue) {
                if (item.turn === audioDisplayTurn - 1) return false;
            }
            return true;
        }

        function ensureAudioCtx() {
            if (!audioCtx) {
                try {
                    const AC = window.AudioContext || window.webkitAudioContext;
                    if (AC) audioCtx = new AC();
                } catch (e) { audioCtx = null; }
            }
            return audioCtx;
        }

        // Browser autoplay policy: an AudioContext may start suspended
        // until a user gesture resumes it (some hosts start it running
        // already -- the gate reads the live state, so those play without
        // a gesture).  The user's gestures happen in the terminal, so any
        // click on the page unlocks a suspended context.  Until it is
        // running the queue fails open to text.
        document.addEventListener('pointerdown', function () {
            const ctx = ensureAudioCtx();
            if (ctx && ctx.state !== 'running') {
                ctx.resume().then(function () {
                    if (audioState === 'on') setStatus(speedInfo || 'Ready', 'connected');
                    pumpAudio();
                }).catch(function () { });
            }
        }, true);

        // True while a segment is still streaming: in raw mode (its
        // committed base renders incrementally as the tail grows), or
        // not rendered at all (a wrapper-less retry).  A committed
        // segment (its turn's end sweep removed raw mode) renders as a
        // whole: extending it would full-re-render the entire segment
        // on every append (O(n^2) over the transcript).
        function segmentOpen(seg) {
            return !seg.wrapper || seg.wrapper.hasAttribute('data-raw');
        }

        // The display pipeline for one paced paragraph: append to the
        // segment stream and render (the tail onmessage runs for an
        // LLM-text segment).  Called at the paragraph's playback start
        // -- or immediately, on a fail-open.  A paragraph extends the
        // open (raw) LLM segment of its turn; when the last segment is
        // already committed (the previous turn's end sweep removed its
        // raw mode), the paragraph opens a fresh segment instead (see
        // segmentOpen).
        function displayParagraph(text) {
            const last = segments.length > 0 ? segments[segments.length - 1] : null;
            if (last && last.type === SEG_LLM_TEXT && segmentOpen(last)) {
                last.tail += text;
            } else {
                segments.push({ type: SEG_LLM_TEXT, base: '', tail: text });
            }
            const margin = 120;
            const wasAtBottom = (window.innerHeight + window.scrollY) >= (document.body.offsetHeight - margin);
            render(wasAtBottom);
        }

        // The uplink: the n-th turn's last paragraph has reached the page.
        // Per-turn, so a later turn's queued audio never extends an
        // earlier turn's prompt wait.
        function sendTurnDisplayed(n) {
            if (n === audioDisplayTurn) audioDisplayTurn = -1;
            if (wsConn && wsConn.readyState === 1) {
                wsConn.send('D' + n);
            }
        }

        // Both owed uplinks are answered at the same moments -- whenever the
        // page catches up with what was sent (a paragraph displayed, a
        // fail-open release): the owed "D<n>" (this turn's last paragraph)
        // and, when lim holds a tool call for the speech (LIM_TTS_SYNC), the
        // owed "S" (nothing queued and nothing in flight is left).
        function pumpDisplayOwed() {
            if (turnDisplayedDue()) sendTurnDisplayed(audioDisplayTurn);
            if (audioSyncOwed && audioQueue.length === 0 && !audioCurrent)
                sendAudioSynced();
        }

        // The other uplink: everything released so far has reached the page,
        // so lim's held tool call may run.
        function sendAudioSynced() {
            audioSyncOwed = false;
            if (wsConn && wsConn.readyState === 1) wsConn.send('S');
        }

        function scheduleAudioItem(item) {
            const ctx = audioCtx;
            const gap = (audioNextStart > 0) ? AUDIO_MIN_GAP : 0;
            const start = Math.max(ctx.currentTime + 0.05, audioNextStart + gap);
            audioNextStart = start + item.buffer.duration;
            audioCurrent = item;
            // Show the text when the audio starts (a little early, so the
            // paragraph is on the page by the time the voice reaches it).
            const delayMs = Math.max(0, (start - ctx.currentTime) * 1000 - 50);
            audioCurrentTimer = setTimeout(function () {
                audioCurrentTimer = null;
                try {
                    // `shown` (not a pause flag) is the display test: a
                    // pause that landed BEFORE this paragraph's display
                    // timer fired cleared that timer, so the re-speak must
                    // display it; a pause that landed after the display
                    // (the in-flight paragraph's re-speak) skips it
                    // (already on the page -- never shown twice).
                    if (!item.shown) {
                        displayParagraph(item.text);
                        // The turn may have ended while this paragraph was
                        // queued: its turn-end sweep already ran, and a
                        // final paragraph without a trailing blank line
                        // stays uncommitted in raw mode (its trailing
                        // newline could still grow into a break) --
                        // invisible until the next sweep.  This item's turn
                        // is closed (its turn end outran its paced display),
                        // so commit it now.
                        if (audioTurnCount > item.turn) {
                            const seg = segments[segments.length - 1];
                            if (seg && seg.wrapper && seg.wrapper.hasAttribute('data-raw')) {
                                renderRawTail(seg.wrapper, segments.length - 1);
                            }
                        }
                    }
                    item.shown = true;
                    if (audioGateOn()) {
                        // At most one live source (a stale one would sound
                        // under this one -- two offset voices).
                        reapStaleSources();
                        const src = ctx.createBufferSource();
                        src.buffer = item.buffer;
                        src.connect(ctx.destination);
                        src.onended = function () {
                            if (liveSource === src) liveSource = null;
                            audioPlaying = null;
                            audioCurrent = null;
                            pumpAudio();
                        };
                        src.start(start);
                        audioPlaying = src;
                        liveSource = src;
                    }
                } catch (err) {
                    // The display pipeline can throw (a render failure):
                    // clear the in-flight state (a stuck audioCurrent
                    // would freeze the pump's turn-ended check) so the
                    // rest of the queue still drains, and let the
                    // turn-displayed report below run (the server's
                    // prompt wait must not ride on a failed render).
                    console.error('[ws] ERROR displaying a paced paragraph:', err);
                    audioCurrent = null;
                    audioPlaying = null;
                }
                // This paragraph has reached the page (its audio may still
                // be playing): the owed uplinks may be answered.
                pumpDisplayOwed();
            }, delayMs);
        }

        // Shift the queue front, keeping the held-prefix count in step
        // (a played held item is no longer held -- the count tracks the
        // prefix, so new arrivals behind it stay subject to the bound).
        function dequeueAudioItem() {
            const item = audioQueue.shift();
            if (audioHeldCount > 0) audioHeldCount--;
            return item;
        }

        function pumpAudio() {
            if (audioPaused || audioPlaying) return;
            while (audioQueue.length > 0) {
                const item = audioQueue[0];
                if (item.buffer && audioGateOn()) {
                    dequeueAudioItem();
                    scheduleAudioItem(item);
                    return;  // the source's onended drives the next pump
                }
                // No audio for this paragraph (nothing synthesized) or the
                // gate is off/locked: fail open -- display it now, no
                // pacing (an already-shown item -- a replay held by a
                // pause -- is never displayed twice).
                dequeueAudioItem();
                if (!item.shown) {
                    displayParagraph(item.text);
                    item.shown = true;
                }
                pumpDisplayOwed();
            }
            // Queue drained (or the in-flight paragraph is the owed turn's
            // last, already displayed -- the prompt follows the display,
            // not the playback, as with a closed gate).
            pumpDisplayOwed();
        }

        // The interrupted-turn hold (SEG_AUDIO pause): stop and KEEP the
        // queue -- a resume re-speaks the in-flight paragraph from its
        // start (its display is kept when it already ran, shown), then the
        // rest, then whatever the server sends next.  The pending uplink
        // (audioDisplayTurn) is kept: the server's deferred-prompt wait
        // persists across the pause, and the re-spoken tail's last
        // paragraph still answers it.
        function audioPause() {
            audioPaused = true;
            // audioDisplayTurn is kept: the server's deferred-prompt wait
            // persists across the pause, and the re-spoken tail's last
            // paragraph still answers it (the due check fires on the
            // resume, not here -- the pump is paused).
            if (audioCurrentTimer) { clearTimeout(audioCurrentTimer); audioCurrentTimer = null; }
            killLiveSource();
            audioPlaying = null;
            if (audioCurrent) {
                audioQueue.unshift(audioCurrent);
                audioCurrent = null;
            }
            // The whole queue is now the hold: exempt it from the
            // backlog drop (the resume re-speaks it -- releasing it as
            // text would destroy the hold).
            audioHeldCount = audioQueue.length;
            audioNextStart = 0;
        }

        function audioResume() {
            // Unpause; the held queue pumps with the gate -- the state
            // broadcast that reopens the gate may arrive after this
            // command, and it pumps on its own (a pump with the gate
            // closed would release the held queue as text, losing its
            // audio).  audioDisplayTurn was kept through the pause, so the
            // re-spoken tail's last paragraph answers the still-armed
            // wait when it reaches the page.
            audioPaused = false;
            if (audioGateOn()) pumpAudio();
        }

        // A preemption or /audio off: release the queued audio as plain
        // text (no audio), in order -- the not-yet-displayed in-flight
        // paragraph first, then the queue.  The text must never be
        // withheld (fail open).
        function audioFlush() {
            audioPaused = false;
            audioHeldCount = 0;  // the hold is released with the queue
            audioDisplayTurn = -1;
            audioSyncOwed = false;  // the server resolves lim's wait itself
            if (audioCurrentTimer) { clearTimeout(audioCurrentTimer); audioCurrentTimer = null; }
            killLiveSource();
            audioPlaying = null;
            if (audioCurrent && !audioCurrent.shown) displayParagraph(audioCurrent.text);
            audioCurrent = null;
            for (const item of audioQueue.splice(0)) {
                if (!item.shown) displayParagraph(item.text);
            }
            audioNextStart = 0;
        }

        // A local mute (the icon): stop the voice at once.  audioState is not
        // touched, so the pump's release path and the turn-displayed uplink
        // keep their exact meaning: the pump sees the gate closed and drains
        // what is queued as plain text, answering the owed uplink as it goes.
        // audioFlush cannot be reused for this -- it drops audioDisplayTurn,
        // which a server-driven flush gets away with because the server
        // resolves lim's wait itself.
        function audioMuteNow() {
            if (audioCurrentTimer) { clearTimeout(audioCurrentTimer); audioCurrentTimer = null; }
            killLiveSource();
            audioPlaying = null;
            if (audioCurrent) {
                if (!audioCurrent.shown) displayParagraph(audioCurrent.text);
                audioCurrent = null;
            }
            audioNextStart = 0;
            pumpAudio();
        }

        function queueAudioPara(text) {
            audioQueue.push({ text: text, buffer: pendingAudioPcm, shown: false,
                              turn: audioTurnCount });
            pendingAudioPcm = null;
            pumpAudio();
            // The bound applies to the NON-held tail only: the hold (the
            // interrupted turn's remainder) is queued ahead of the new
            // arrivals and is never released as text -- re-speaking it is
            // the point of the resume.  A held prefix beyond the bound is
            // the user's deliberate hold, not a runaway LLM.
            if (nonHeldDuration() > AUDIO_QUEUE_MAX_SEC) audioDropBacklog();
        }

        // Queued playback duration of the non-held tail (the arrivals
        // after the hold prefix -- the only backlog the bound targets).
        function nonHeldDuration() {
            let d = 0;
            for (let i = audioHeldCount; i < audioQueue.length; i++)
                if (audioQueue[i].buffer) d += audioQueue[i].buffer.duration;
            return d;
        }

        // The playback backlog bound: the NON-held queued audio would
        // outlast AUDIO_QUEUE_MAX_SEC (a long LLM turn piling up a
        // multi-hour backlog) -- release the non-held tail as plain text
        // now: the page catches up to the wire and the owed "D<n>" stays
        // due, while the in-flight paragraph keeps playing and the held
        // prefix (the interrupted-turn hold) stays queued for its
        // resume.  One visible notice: the released text otherwise
        // scrolls by silently.
        function audioDropBacklog() {
            const start = Math.min(audioHeldCount, audioQueue.length);
            if (start >= audioQueue.length) return;  // hold only: keep it
            const dropped = audioQueue.splice(start);
            for (const item of dropped) {
                if (!item.shown) displayParagraph(item.text);
            }
            console.info('[audio] backlog bound: ' + dropped.length +
                         ' paragraph(s) released as text (held prefix ' +
                         start + ' kept)');
            setStatus('Audio backlog released as text', 'connected');
            pumpDisplayOwed();
        }

        function onBrowserAudioControl(cmd) {
            if (cmd === 'pause') audioPause();
            else if (cmd === 'resume') audioResume();
            else if (cmd === 'off' || cmd === 'flush') audioFlush();
            else if (cmd === 'sync') onBrowserSyncRequest();
            // 'on': nothing to do -- the SEG_AUDIO_STATE replay drives the
            // icon, and queued pairs (if any) are already pumping.
        }

        // lim holds a tool call for the speech (LIM_TTS_SYNC): answer as soon
        // as everything released so far is on the page -- now when the gate
        // is closed or locked (nothing is paced, so nothing is outstanding)
        // or when no paragraph is queued, otherwise when the last one
        // displays (pumpDisplayOwed).  The gate test is audioGateOn(), the
        // same one the pacing uses: a local mute or a suspended context is
        // already caught up and must answer at once.
        function onBrowserSyncRequest() {
            if (!audioGateOn() || (audioQueue.length === 0 && !audioCurrent)) {
                sendAudioSynced();
                return;
            }
            audioSyncOwed = true;
        }

        function onBrowserTurnEnd() {
            audioTurnCount += 1;
            // The turn-displayed uplink: the server defers lim's >>> prompt
            // on it while the speech gate is on (a closed gate releases
            // every paragraph immediately -- nothing to report).
            if (audioState !== 'on') return;
            if (audioQueue.length === 0 && !audioCurrent) {
                sendTurnDisplayed(audioTurnCount);  // already displayed (or an empty turn)
            } else {
                audioDisplayTurn = audioTurnCount;  // due when its last paragraph shows
            }
        }

        /* ------------------------------------------------------------------ */
        /*  Segment-based renderer                                            */
        /* ------------------------------------------------------------------ */
        /*  Content arrives tagged with control-character prefixes:
        /*    \x02 = LLM text   -> rendered through marked.parse()
        /*    \x03 = Tool label -> inserted as raw HTML
        /*    \x04 = Other HTML -> inserted as raw HTML (results, user input, etc.)
        /*    \x08 = audio command (payload on/off/pause/resume/flush/sync) ->
        /*         the playback queue (the server's speech gate, mirrored;
        /*         'sync' is lim's tool-call display-sync request)
        /*    \x13 = audio state (payload "on"/"off") -> speaker icon in the
        /*         status bar, shown while the speech is audible
        /*    \x14 = spoken paragraph -> the playback queue (its text, paired
        /*         with the preceding binary PCM frame; displayed in step
        /*         with its own playback)
        /*    BINARY frame = PCM audio (byte 0x01, uint32-LE rate, a reserved
        /*         zero byte -- even payload offset -- int16-LE mono) -- the
        /*         Web Audio engine's input
        /*
        /*  Each segment renders independently. Markdown code fences in one
        /*  LLM segment can never swallow a tool-label div from another segment.
        /* ------------------------------------------------------------------ */

        const SEG_LLM_TEXT   = '\x02';
        const SEG_TOOL_LABEL = '\x03';
        const SEG_HTML       = '\x04';
        const SEG_SPEED      = '\x05';
        const SEG_THINK      = '\x06';
        const SEG_TURN_END   = '\x07';
        // Speech queue command (payload on/off/pause/resume/flush, consumed
        // inline).  The server also sends lim's on/off/pause/resume through
        // this byte, mirrored to the playback queue (see onBrowserAudioControl).
        const SEG_AUDIO      = '\x08';
        // Speaker-icon state (payload "on <n>"/"off <n>" for toggles, a
        // leading space plus "on <n>"/"off <n>" for the connect replay --
        // the marker, not the position, marks the authoritative count:
        // resyncs audioTurnCount).  Server -> browser only; a control
        // byte LLM text effectively never contains (a newline could, so
        // \x0a is out).
        const SEG_AUDIO_STATE = '\x13';
        // A spoken paragraph (payload: the paragraph text, this segment's
        // stream encoding).  Pairs with the binary PCM frame that precedes
        // it on the wire (absent: the paragraph is displayed without audio).
        // It enters the playback queue, not the segment stream directly --
        // displayParagraph() feeds it in at its playback start.
        const SEG_AUDIO_PARA  = '\x14';

        /* Browser escape contract characters (mirrors tokens.h) */
        const HTML_SENTINEL_CHAR = '%';   // Sentinel char: used in lt, gt, mth_N
        const HTML_ESCAPE_CHAR   = '\\';  // Escape char for HTML sentinels

        /* ------------------------------------------------------------------ */
        /*  Math sentinel escaping (mirrors parsers.cc)                        */
        /* ------------------------------------------------------------------ */
        /*  The internal math sentinel mth_N can appear literally in LLM     */
        /*  output.  To prevent marked/browser from interpreting it as an      */
        /*  HTML tag, we escape on input and unescape before DOM insertion.   */
        /*  Escape char: _ (underscore).                                      */
        /* ------------------------------------------------------------------ */

        // Escape mth_N tokens in incoming SSE payloads.
        // Mirrors escape_one_token() in parsers.cc with '_' as the escape char.
        function escapeMth(str) {
            var start_pos = 0;
            while (start_pos < str.length) {
                var pos = str.indexOf(HTML_SENTINEL_CHAR, start_pos);
                if (pos === -1) break;

                // Skip any underscores after the sentinel char.
                var scan = pos + 1;
                while (scan < str.length && str[scan] === '_') scan++;

                // Check if suffix matches 'mth_N@' where N is digits.
                var match = true;
                if (str.substring(scan, scan + 4) !== 'mth_') {
                    match = false;
                } else {
                    var k = scan + 4;
                    while (k < str.length && str[k] >= '0' && str[k] <= '9') k++;
                    if (k >= str.length || str[k] !== HTML_SENTINEL_CHAR) {
                        match = false;
                    }
                }

                if (match) {
                    // Insert one more underscore after the first char.
                    str = str.substring(0, pos + 1) + '_' + str.substring(pos + 1);
                    start_pos = pos + 2 + (k - scan);
                } else {
                    start_pos = pos + 1;
                }
            }
            return str;
        }

        // Unescape mth_N tokens before DOM insertion.
        // Mirrors unescape_one_token() in parsers.cc with '_' as the escape char.
        function unescapeMth(str) {
            var start_pos = 0;
            while (start_pos < str.length) {
                var pos = str.indexOf(HTML_SENTINEL_CHAR, start_pos);
                if (pos === -1) break;

                // Count underscores after the first char.
                var scan = pos + 1;
                var bs = 0;
                while (scan < str.length && str[scan] === '_') { bs++; scan++; }

                // Check if suffix matches 'mth_N@' where N is digits.
                var match = true;
                if (str.substring(scan, scan + 4) !== 'mth_') {
                    match = false;
                } else {
                    var k = scan + 4;
                    while (k < str.length && str[k] >= '0' && str[k] <= '9') k++;
                    if (k >= str.length || str[k] !== HTML_SENTINEL_CHAR) {
                        match = false;
                    }
                }

                if (match) {
                    if (bs > 0) {
                        // Remove one underscore: first + (bs-1) underscores + mth_N@.
                        var replacement = HTML_SENTINEL_CHAR;
                        for (var b = 0; b < bs - 1; b++) replacement += '_';
                        replacement += str.substring(scan, k + 1);
                        str = str.substring(0, pos) + replacement + str.substring(k + 1);
                        start_pos = pos + replacement.length;
                    } else {
                        // No underscores -- raw token, leave alone.
                        start_pos = k + 1;
                    }
                } else {
                    start_pos = pos + 1;
                }
            }
            return str;
        }

        // Unescape lt and gt sentinel tokens before DOM insertion.
        // Uses HTML_ESCAPE_CHAR as escape char (same as C++ side, mirrors parsers.cc).
        // Example when HTML_SENTINEL_CHAR='|' and HTML_ESCAPE_CHAR='\'
        // Escaped: |\lt| -> literal text |lt|
        // Raw:     |lt|  -> HTML entity &lt;
        function htmlUnescapeSentinels(str) {
            var pieces = [];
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
                            if (bs > 0) { pieces.push(HTML_SENTINEL_CHAR); for (var b = 0; b < bs - 1; b++) pieces.push(HTML_ESCAPE_CHAR); pieces.push('lt' + sentinel_end); }
                            else { pieces.push('&lt;'); }
                            i = j + 3; continue;
                        }
                        if (s3 === 'gt' + sentinel_end) {
                            if (bs > 0) { pieces.push(HTML_SENTINEL_CHAR); for (var b = 0; b < bs - 1; b++) pieces.push(HTML_ESCAPE_CHAR); pieces.push('gt' + sentinel_end); }
                            else { pieces.push('&gt;'); }
                            i = j + 3; continue;
                        }
                    }
                }
                pieces.push(str[i++]);
            }
            // Fix marked's double-escaping of & inside <code> blocks.
            // C++ sends & -> &amp;, but marked escapes &amp; -> &amp;amp; inside code.
            return pieces.join('').replace(/&amp;amp;/g, '&amp;');
        }

        // Unescape sentinels in math tex content before passing to KaTeX.
        // Unlike the HTML version, converts sentinels back to raw characters
        // (not HTML entities) since KaTeX expects plain text input.
        function unescapeMathTex(str) {
            var s = HTML_SENTINEL_CHAR.replace(/[|\\{}()[\]^$+*?.]/g, '\\$&');
            var e = HTML_ESCAPE_CHAR.replace(/[|\\{}()[\]^$+*?.]/g, '\\$&');
            str = str.replace(new RegExp(s + 'lt' + s, 'g'), '<').replace(new RegExp(s + 'gt' + s, 'g'), '>');
            // Also handle escaped forms
            str = str.replace(new RegExp(s + e + 'lt' + s, 'g'), HTML_SENTINEL_CHAR + 'lt' + HTML_SENTINEL_CHAR)
                     .replace(new RegExp(s + e + 'gt' + s, 'g'), HTML_SENTINEL_CHAR + 'gt' + HTML_SENTINEL_CHAR);
            return str.replace(/&amp;/g, '&');
        }

        /* Toggle think block visibility.  Survives re-renders because the
           wrapper div stores a data-think-collapsed attribute. */
        function toggleThinkBlock(headerEl) {
            var body = headerEl.nextElementSibling;
            var block = headerEl.parentElement;
            var collapsed = body.classList.toggle('hidden');
            headerEl.classList.toggle('collapsed', collapsed);
            block.setAttribute('data-think-collapsed', collapsed ? '1' : '0');
        }

        // Collapse a think-block's body (adds hidden/collapsed classes and attribute).
        function collapseThinkBlock(blockEl, attrValue) {
            var th = blockEl.querySelector('.think-header');
            var tb = blockEl.querySelector('.think-body');
            if (th && tb) {
                tb.classList.add('hidden');
                th.classList.add('collapsed');
                blockEl.setAttribute('data-think-collapsed', attrValue || '1');
            }
        }

        /* Fallback copy for insecure (HTTP) contexts where navigator.clipboard is unavailable. */
        function fallbackCopy(text, btn) {
            const ta = document.createElement('textarea');
            ta.value = text;
            ta.style.position = 'fixed';
            ta.style.left = '-9999px';
            ta.style.top = '-9999px';
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            try {
                const successful = document.execCommand('copy');
                btn.textContent = successful ? 'Copied!' : 'Failed';
            } catch (e) {
                btn.textContent = 'Failed';
            }
            setTimeout(function() {
                btn.textContent = 'Copy';
                document.body.removeChild(ta);
            }, 1500);
        }

        // Segments: array of { type, base, tail } -- base is the committed
        // (already rendered) prefix, tail the unrendered suffix.  SEG_SPEED
        // keeps { type, content }: speed payloads are push-only and filtered
        // out before any index-dependent logic.  onmessage extends the tail
        // with one small append per chunk (O(tail), not O(S): progressive-
        // render commits completed pieces from the tail to base, so the tail
        // stays small); a copy of a whole segment happens only on the rare
        // speed-blocked coalesce merge and on whole-segment re-renders.
        //
        // Per-segment render state lives ON the segment object, not in
        // parallel index-keyed arrays: coalesceSegments() and the speed
        // filter splice the array, so anything keyed by index would drift
        // out of alignment with the segments behind the splice point.
        //   seg.wrapper      the segment's wrapper div (undefined until
        //                    render() creates it; coalesceSegments removes
        //                    a merged segment's wrapper from the DOM).
        //   seg.renderedLen  the total content length (base + tail) last
        //                    rendered into the wrapper; a shorter total
        //                    (undo/restore) triggers a full re-render.
        // The wrapper's data-seg attribute mirrors the segment's current
        // index (resynced after splices by resyncSegAttrs) and
        // data-rendered-len mirrors the committed base; both are kept for
        // external inspection (the export zips wrappers positionally and
        // the rest of the viewer never reads them).
        let segments = [];

        // Attach one escaped payload to the segment stream: type is the
        // pending prefix for it, or null for untagged text.  A payload that
        // continues the last segment (same type, any type except SEG_SPEED,
        // which is push-only) extends its tail with one small append instead
        // of starting a new segment -- the wire can carry several same-type
        // prefix+payload units in one frame.  Everything else starts a new
        // segment.  (Same-type pairs that a speed segment blocks are merged
        // by coalesceSegments() on the next frame.)
        function attachPayload(type, payload) {
            if (type === null) {
                // Untagged text (no prefix before it): append to whatever
                // the last segment is, or start LLM text.
                if (segments.length > 0) {
                    var last = segments[segments.length - 1];
                    if (last.type === SEG_SPEED) last.content += payload;
                    else last.tail += payload;
                } else {
                    segments.push({ type: SEG_LLM_TEXT, base: '', tail: payload });
                }
            } else if (type === SEG_SPEED) {
                segments.push({ type: SEG_SPEED, content: payload });
            } else if (segments.length > 0 && segments[segments.length - 1].type === type) {
                segments[segments.length - 1].tail += payload;
            } else {
                segments.push({ type: type, base: '', tail: payload });
            }
        }

        // Track whether the user manually scrolled away from the bottom during
        // the current generation turn.  If so, skip the auto-scroll at turn end.

        /* ------------------------------------------------------------------ */
        /*  O(1) streaming with progressive paragraph-boundary rendering       */
        /* ------------------------------------------------------------------ */
        /*  During streaming, append raw text and progressively render         */
        /*  completed paragraphs through marked + KaTeX. Each character is     */
        /*  parsed exactly once -> O(n) total.                                */
        /* ------------------------------------------------------------------ */

        // Render the raw tail of a single segment.  Called by progressiveRender()
        // on a mid-stream force commit, and by finishAllRawSegments() (and the
        // turn-end sweep) on finish.  Only renders the tail -- the committed
        // base is never re-parsed.
        function renderRawTail(wrapperDiv, segIndex, finish, commitEnd) {
            if (finish === undefined) finish = true;
            var seg = segments[segIndex];
            var renderedPrefixLen = seg.base.length;

            var tail = (commitEnd === undefined) ? seg.tail
                : seg.tail.substring(0, commitEnd - renderedPrefixLen);
            if (tail.length === 0) {
                if (finish) wrapperDiv.removeAttribute('data-raw');
                return;
            }

            // Render + insert (handles fence continuation: when the tail
            // starts inside a fence an earlier commit left open, the fence
            // lines are appended to the existing <pre><code> instead of being
            // re-rendered as a synthetic-fence block).
            var inserted = commitDeltaHtml(wrapperDiv, segIndex, tail);
            var firstInserted = inserted.firstInserted;
            var lastInserted = inserted.lastInserted;

            if (finish) {
                wrapperDiv.removeAttribute('data-raw');
            } else {
                // Mid-stream force-render: keep streaming so the next delta renders
                // incrementally instead of triggering a full O(n) re-render.
                // commitEnd trims a pending would-be-fence-opener run off the
                // tail (progressiveRender passes it); the full length otherwise.
                wrapperDiv.setAttribute('data-rendered-len', String(commitEnd));
            }

            // Commit the rendered tail to base: each byte moves from tail to
            // base exactly once.
            seg.base += tail;
            seg.tail = seg.tail.substring(tail.length);

            // Math: the old full-target renderMathInDiv, decomposed --
            // convert the raw math pieces this commit inserted plus every
            // piece earlier commits recorded, in auto-render's exact scope
            // and structure.  Each raw piece is rendered exactly once; the
            // committed base is never rescanned.
            //
            // Copy buttons: O(new content) -- the range pass covers every
            // new code block (a delta without ``` can still create a <pre>:
            // the mask's synthetic fence or a 4-space indented code block);
            // fence continuation only appends to an existing <pre>.
            // finishAllRawSegments() runs the one full-page sweep at turn
            // end as the safety net.
            if (firstInserted) {
                finishMathInInserted(firstInserted, lastInserted);
                convertPendingMathSites(wrapperDiv);
                // Null anchor covers a fence that is the segment's first
                // inserted node (see progressiveRender).
                injectCopyButtonsInRange(firstInserted.previousSibling, lastInserted);
            }

            // Only collapse a THINK segment when it is truly finishing (turn end, or
            // a non-think segment has followed).  A mid-stream force-render must NOT
            // collapse -- thinking is still in progress and the user needs to see it.
            if (seg.type === SEG_THINK && finish) {
                collapseThinkBlock(wrapperDiv);
            }

            seg.renderedLen = seg.base.length + seg.tail.length;
        }

        function finishAllRawSegments() {
            for (var i = 0; i < segments.length; i++) {
                var seg = segments[i];
                var wrapperDiv = seg.wrapper;
                if (!wrapperDiv) continue;
                if (!wrapperDiv.hasAttribute('data-raw')) continue;
                renderRawTail(wrapperDiv, i);
            }

            // The one full-page copy-button sweep (turn end): the safety net
            // for any <pre> the per-step range pass missed.  It is O(page)
            // when it runs, but it runs once per turn end -- not per chunk --
            // so it is amortized O(1) per chunk; the per-step cost is the
            // range-only injectCopyButtonsInRange.  The copy-btn-host guard
            // keeps the sweep idempotent (no double-hosting).
            injectCopyButtons(outputDiv);

            // Auto-collapse think blocks when thinking is done.
            autoCollapseThinkBlocks();
        }

        // True if the ``` at c(i) begins a fenced code block.  Per CommonMark a
        // fence only starts at the beginning of a line (up to 3 leading spaces); a
        // ``` in the middle of a line (e.g., prose that mentions backticks, or an LLM
        // reasoning about markdown) is literal text, NOT a fence.  Treating it as one
        // corrupts the fence counter, which stalls progressive rendering and can
        // force-collapse a still-active thinking block.  c is the segment's char
        // accessor (it crosses the base/tail boundary).
        function isFenceMarker(c, i) {
            var spaces = 0;
            var k = i;
            while (k > 0 && c(k - 1) === ' ') { spaces++; k--; }
            if (spaces > 3) return false;
            return k === 0 || c(k - 1) === '\n';
        }

        // Whitespace test that matches JS regex \s exactly -- it must agree with
        // the list/header guard patterns, which use \s.
        var WS_RE = /^\s$/;

        function scanIntAttr(el, name, def) {
            var v = parseInt(el.getAttribute(name));
            return isNaN(v) ? def : v;
        }

        // True if the # run starting at p0Pos has length 1..6 and ends exactly at
        // L (the ($) end-of-text case of #{1,6}(\s|$)).  Bounded work: a run
        // longer than six stops matching immediately.  c is the segment's char
        // accessor.
        function endHeadingAt(c, p0Pos, L) {
            if (p0Pos < 0) return false;
            var h = p0Pos + 1;
            while (h < L && c(h) === '#') h++;
            return h - p0Pos <= 6 && h === L;
        }

        // Try to progressively render completed paragraphs from the raw tail.
        // Splits at the last \n\n so that code fences spanning multiple
        // paragraphs are not broken: we keep one incomplete paragraph as buffer.
        // Only parses the new delta -- never re-parses already-rendered content.
        // O(N) total: each wrapper keeps a "waiting episode" of scan state in
        // data attributes, so every call examines ONLY the characters appended
        // since the previous call (no character is examined more than a bounded
        // number of times per episode):
        //   data-scan-hwm     furthest absolute offset scanned so far; the next
        //                     scan resumes here.  It only ever increases over the
        //                     segment's lifetime, so every position is examined a
        //                     bounded number of times (total O(N)); it may briefly
        //                     trail rendered-len by <=2 after a mid-stream force-
        //                     render outruns a deferred lookahead.
        //   data-in-fence     fence parity over [0 .. data-scan-hwm) -- the
        //                     exact state to resume from (closed when absent).
        //   data-last-break   furthest \n\n found OUTSIDE a fence this episode
        //                     (absolute index of the first \n); -1 if none yet.
        //   data-break-fence  fence parity just after that break, i.e. up to
        //                     last-break + 2 -- the would-be render end.
        //   data-max-list     max absolute position of a line-start list marker
        //                     (\d+[.)]\s or bare - * +) seen this episode; the
        //                     "any list marker in tail" guard is just an O(1)
        //                     compare against renderEnd (marker positions only grow).
        //   data-max-head     same for block-header markers #{1,6}(\s|$).
        //   data-pend-line / data-pend-phase / data-pend-cur
        //                     line-start \d+[.)]\s pattern whose deciding char has
        //                     not arrived yet ('d' = still in digits, 'a' = after
        //                     [.)] waiting for \s); pend-cur is the absolute
        //                     position of the next character it consumes.
        //   data-pend-head    line start whose # run currently ends exactly at the
        //                     end of the text with length 1..6 (live ($) case).
        //   data-p0-state / data-p0-pos
        //                     status of testing the first non-whitespace char
        //                     after data-last-break (the old trimmed-regex guard):
        //                     'p' none seen yet, 'd' in \d+, 'a' after [.)] waiting
        //                     \s, 'n' after \d+- waiting \s, 't' in a # run,
        //                     'l' list item, 'h' header, 'r' ordinary text.
        //
        // A force-commit (no break to split at) renders the WHOLE unrendered
        // tail, so its end sits at the live end of the text -- where a
        // would-be fence-opener run may still be growing.  If the text ends in
        // a LINE-START backtick run of length 1-2 (up to 3 leading spaces, the
        // fence rule), the run may complete to 3+ -- a fence -- with the next
        // delta.  Committing the partial run now would render it as literal
        // prose; the next delta's remaining backticks (1-2) can never open the
        // fence, so the fence content escapes as prose and later fence lines
        // misalign (an empty box between two prose chunks).  Return the safe
        // commit end (exclusive): the run's start when it is a pending
        // would-be opener, else the full text length.  A complete run of 3+
        // is a real fence (the continuation protocol handles it); a mid-line
        // run can never become a fence; a run followed by a non-backtick next
        // delta is judged literal when that delta renders it.
        // c is the segment's char accessor; L2 the virtual text length.
        function forceCommitEnd(c, L2, from) {
            if (L2 <= from) return L2;
            var p = L2 - 1, n = 0;
            while (p >= 0 && c(p) === '`') { n++; p--; }
            if (n < 1 || n > 2) return L2;
            if (p + 1 < from) return L2;   // run crosses the render boundary (shouldn't)
            var q = p, sp = 0;
            while (q >= 0 && c(q) === ' ' && sp < 3) { sp++; q--; }
            if (sp === 3 && q >= 0 && c(q) === ' ') return L2;  // 4+ leading spaces
            if (q >= 0 && c(q) !== '\n') return L2;             // mid-line run
            return p + 1;   // the run's start
        }
        function progressiveRender(wrapperDiv, segIndex) {
            var seg = segments[segIndex];
            // Virtual full text: the committed base plus the unrendered tail.
            // at(pos) reads either half, so the scan's bounded lookbehind
            // (m-1, isFenceMarker's <=4-char backscan, forceCommitEnd's
            // trailing run) works across the base/tail boundary: after a
            // mid-stream force commit, data-scan-hwm can lag the new base by
            // <=2 held positions.
            var L = seg.base.length + seg.tail.length;
            function at(pos) {
                return pos < seg.base.length ? seg.base[pos] : seg.tail[pos - seg.base.length];
            }

            // How much has already been rendered: the committed prefix.
            var renderedPrefixLen = seg.base.length;

            // Resume point: furthest offset examined so far.  data-scan-hwm only
            // ever increases over the segment's lifetime (a commit does not reset
            // it), so every position is scanned once -- that bounds total work to
            // O(N).  It may briefly sit below renderedPrefixLen when a mid-stream
            // force-render outruns a deferred lookahead; rescanning those <=2 held
            // positions is bounded and re-runs the fence probe correctly.
            var hwm = scanIntAttr(wrapperDiv, 'data-scan-hwm', -1);
            if (hwm < 0) hwm = 0;

            // Fence parity over [0 .. hwm) -- the state to resume with.
            var inFence    = wrapperDiv.getAttribute('data-in-fence') === '1';
            var lastBreak  = scanIntAttr(wrapperDiv, 'data-last-break', -1);
            var breakFence = scanIntAttr(wrapperDiv, 'data-break-fence', 0);
            var maxList    = scanIntAttr(wrapperDiv, 'data-max-list', -1);
            var maxHead    = scanIntAttr(wrapperDiv, 'data-max-head', -1);
            var pendLine   = scanIntAttr(wrapperDiv, 'data-pend-line', -1);
            var pendPhase  = wrapperDiv.getAttribute('data-pend-phase') || 'd';
            var pendCur    = scanIntAttr(wrapperDiv, 'data-pend-cur', -1);
            var pendHead   = scanIntAttr(wrapperDiv, 'data-pend-head', -1);
            var p0State    = wrapperDiv.getAttribute('data-p0-state') || 'p';
            var p0Pos      = scanIntAttr(wrapperDiv, 'data-p0-pos', -1);

            // Scan ONLY the new suffix [hwm, L), tracking fence state, paragraph
            // breaks outside fences, and the marker positions feeding the tail guards.
            // Position m is never "consumed" while one of its lookahead tests is still
            // undecided (text ends mid \n\n or mid ```): it is deferred so the next
            // call re-runs it once the missing characters have arrived.
            var deferredPos = -1;
            for (var m = hwm; m < L; ) {
                var c = at(m);

                if (!inFence && c === '\n' && m === L - 1) {
                    deferredPos = m;   // pair (m, m+1) cannot be decided yet
                    break;
                }
                if (c === '`' && (m === L - 1 || (m === L - 2 && at(m + 1) === '`'))) {
                    deferredPos = m;   // a ``` triple starting at m can still complete
                    break;
                }

                // Continuation of a line-start list pattern (\d+[.)]\s) whose
                // deciding character arrives with a later token.
                if (pendLine >= 0 && pendCur === m) {
                    if (pendPhase === 'd') {
                        if (c >= '0' && c <= '9') {
                            pendCur = m + 1;
                        } else if (c === '.' || c === ')') {
                            pendPhase = 'a';
                            pendCur = m + 1;
                        } else {
                            pendLine = -1;          // pattern dead
                        }
                    } else {                        // 'a': waiting for the \s after [.)]
                        if (WS_RE.test(c)) maxList = Math.max(maxList, pendLine);
                        pendLine = -1;              // decided either way
                    }
                }

                // Line-start marker recording (fence-blind, like the old whole-tail
                // regexes).  Only the MAX position is kept: the guards ask whether
                // ANY such marker sits at/after renderEnd, and positions only grow.
                if ((m === 0 || at(m - 1) === '\n')) {
                    if (c === '-' || c === '*' || c === '+') {
                        maxList = m;
                    } else if (c >= '0' && c <= '9') {
                        var d = m + 1;
                        while (d < L && at(d) >= '0' && at(d) <= '9') d++;
                        if (d < L && (at(d) === '.' || at(d) === ')')) {
                            if (d + 1 < L) {
                                if (WS_RE.test(at(d + 1))) maxList = m;
                            } else {
                                pendLine = m;      // the \s may arrive next token
                                pendPhase = 'a';
                                pendCur = d + 1;
                            }
                        } else if (d === L) {
                            pendLine = m;          // digits still arriving
                            pendPhase = 'd';
                            pendCur = d;
                        }
                    } else if (c === '#') {
                        var h2 = m + 1;
                        while (h2 < L && at(h2) === '#') h2++;
                        if (h2 - m <= 6) {         // run is >= 1 since c === '#'
                            if (h2 < L) {
                                if (WS_RE.test(at(h2))) maxHead = m;
                            } else {
                                pendHead = m;      // (\s|$): $ holds while run ends text
                            }
                        }
                    }
                }

                // First non-whitespace char after the current last break drives the
                // "list/header at start of tail" guards (the old trimmed-regexes).
                if (m >= lastBreak + 2) {
                    if (p0State === 'p') {
                        if (!WS_RE.test(c)) {
                            if (c === '-' || c === '*' || c === '+') p0State = 'l';
                            else if (c === '#') { p0State = 't'; p0Pos = m; }
                            else if (c >= '0' && c <= '9') p0State = 'd';
                            else p0State = 'r';
                        }
                    } else if (p0State === 'd') {  // accumulating \d+ : next char decides
                        if (!(c >= '0' && c <= '9')) {
                            if (c === '.' || c === ')') p0State = 'a';
                            else if (c === '-') p0State = 'n';
                            else p0State = 'r';
                        }
                    } else if (p0State === 'a' || p0State === 'n') {
                        p0State = WS_RE.test(c) ? 'l' : 'r';   // \d+[.)]\s / \d+-\s
                    } else if (p0State === 't') {              // # run; bounded re-scan
                        var h3 = p0Pos + 1;
                        while (h3 < L && at(h3) === '#') h3++;
                        if (c === '#') {
                            if (h3 - p0Pos > 6) p0State = 'r'; // too many #: not a header
                            // else stay 't' -- (\s|$) still undecided at end of text
                        } else {
                            p0State = (h3 - p0Pos <= 6 && WS_RE.test(c)) ? 'h' : 'r';
                        }
                    }
                }

                // Fence toggle: a ``` only counts at line start (up to 3 leading
                // spaces); mid-line backticks are literal prose, NOT a fence.  The +3
                // jump matches the original scan and skips only backtick positions,
                // which can never affect break or marker detection; the head position
                // itself ran all checks above first (a p0 search that meets a fence
                // must see its leading backtick, exactly like the trimmed-regex).
                if (c === '`' && at(m + 1) === '`' && at(m + 2) === '`' &&
                    isFenceMarker(at, m)) {
                    inFence = !inFence;
                    m += 3;
                    continue;
                }

                // Paragraph break outside a fence.  On a hit we skip the second \n
                // (net +2) exactly like the original scan, so "\n\n\n" registers a
                // single break at the first position and delta boundaries are
                // unchanged from before.
                if (!inFence && c === '\n' && at(m + 1) === '\n') {
                    lastBreak = m;
                    breakFence = inFence ? 1 : 0;   // == parity up to m + 2 (render end)
                    p0State = 'p';                  // restart first-non-whitespace search
                    p0Pos = -1;
                    m += 2;
                    continue;
                }

                m += 1;
            }

            // Persist episode state: the next call resumes from deferredPos (if a
            // lookahead was left undecided) or from L, with fence parity at that
            // exact resume offset.
            wrapperDiv.setAttribute('data-scan-hwm', String(deferredPos >= 0 ? deferredPos : L));
            wrapperDiv.setAttribute('data-in-fence', inFence ? '1' : '0');
            wrapperDiv.setAttribute('data-last-break', String(lastBreak));
            wrapperDiv.setAttribute('data-break-fence', breakFence ? '1' : '0');
            wrapperDiv.setAttribute('data-max-list', String(maxList));
            wrapperDiv.setAttribute('data-max-head', String(maxHead));
            wrapperDiv.setAttribute('data-pend-line', String(pendLine));
            if (pendLine >= 0) {
                wrapperDiv.setAttribute('data-pend-phase', pendPhase);
                wrapperDiv.setAttribute('data-pend-cur', String(pendCur));
            } else {
                wrapperDiv.removeAttribute('data-pend-phase');
                wrapperDiv.removeAttribute('data-pend-cur');
            }
            wrapperDiv.setAttribute('data-pend-head', String(pendHead));
            wrapperDiv.setAttribute('data-p0-state', p0State);
            if (p0Pos >= 0) {
                wrapperDiv.setAttribute('data-p0-pos', String(p0Pos));
            } else {
                wrapperDiv.removeAttribute('data-p0-pos');
            }

            if (lastBreak < 0) {
                // No paragraph break outside a fence yet.  If the unrendered tail is
                // very long, force-render it so the user sees progress: no split
                // means no risk of breaking code fences or lists.
                var tailLen = L - renderedPrefixLen;
                if (tailLen > 2000) {
                    // Mid-stream: render but keep the segment in raw mode
                    // (finish=false) so the next delta commits incrementally
                    // instead of leaving raw mode and paying a full O(n)
                    // re-render of the whole segment on every subsequent delta
                    // (quadratic for long code blocks).  Fence continuation is
                    // safe now: commitDeltaHtml appends fence lines to the
                    // existing <pre><code>, so a long code block stays a single
                    // block.  The turn-end finishAllRawSegments() sweep
                    // force-finishes the segment, as for think blocks today.
                    // Never end the commit mid would-be-fence-opener run
                    // (see forceCommitEnd): a trailing line-start backtick
                    // run of 1-2 may complete to a fence with the next
                    // delta; committing it now would render it as prose and
                    // the fence could never form.  data-scan-hwm is already
                    // parked at the run, so the next call re-judges the
                    // COMPLETED run at the same position (bounded re-scan).
                    var forceEnd = forceCommitEnd(at, L, renderedPrefixLen);
                    if (forceEnd === renderedPrefixLen) {
                        // The whole unrendered tail is the pending run (and/or
                        // its leading spaces): wait for the deciding character.
                        return;
                    }
                    renderRawTail(wrapperDiv, segIndex, false, forceEnd);
                }
                return;
            }

            var renderEnd = lastBreak + 2;

            // Refuse to commit while a fence is left open at renderEnd: the parity
            // was recorded when the break was found, so no from-index-0 re-scan.
            if (breakFence) {
                return;
            }

            // Resolve the live ($) end-of-text header now that text may continue
            // past its # run.
            if (pendHead >= 0) {
                var dh = pendHead + 1;
                while (dh < L && at(dh) === '#') dh++;
                var hrun = dh - pendHead;
                if (dh < L) {
                    // $ no longer applies once text continues past the run.
                    if (hrun <= 6 && WS_RE.test(at(dh))) maxHead = Math.max(maxHead, pendHead);
                    wrapperDiv.setAttribute('data-pend-head', '-1');
                    pendHead = -1;
                } else if (hrun > 6) {
                    wrapperDiv.setAttribute('data-pend-head', '-1');   // more than six #
                    pendHead = -1;
                }
            }

            // --- Tail guards (tailAfter = [renderEnd .. L)); all O(1): ---

            // First non-whitespace char of the tail is a list item (old trim+regex);
            // if so, this break splits a list in half -- skip it and wait.
            if (p0State === 'l') return;

            // Any line-start list marker in the tail -- would render the list before
            // its surrounding context text.
            if (maxList >= renderEnd) return;

            // First non-whitespace char of the tail is an ATX block header ($ case
            // included); if so, this break would render content before its heading.
            if (p0State === 'h' || (p0State === 't' && endHeadingAt(at, p0Pos, L))) return;

            // Any line-start block header in the tail ($ case included via pendHead);
            // a heading mid-tail must not be rendered after its own content.
            if (maxHead >= renderEnd || pendHead >= renderEnd) return;

            var deltaText = seg.tail.substring(0, renderEnd - seg.base.length);

            // Render + insert (handles fence continuation: when the delta
            // starts inside a fence a previous commit left open, the fence
            // lines are appended to the existing <pre><code> instead of being
            // re-rendered as a synthetic-fence block).
            var inserted = commitDeltaHtml(wrapperDiv, segIndex, deltaText);
            var firstInserted = inserted.firstInserted;
            var lastInserted = inserted.lastInserted;

            // Commit the rendered delta from tail to base: each byte moves
            // exactly once.
            seg.base += deltaText;
            seg.tail = seg.tail.substring(deltaText.length);

            // Advance the rendered prefix.  The scan state is position-based, so it
            // carries over instead of resetting: data-scan-hwm keeps advancing (no
            // re-scan of already-rendered content), fence parity lives at that
            // offset, and a marker position below renderEnd can never block a later
            // commit (the guards compare against the new renderEnd).  Only the
            // committed break itself and the first-non-whitespace search restart.
            wrapperDiv.setAttribute('data-rendered-len', String(renderEnd));
            if (maxList >= renderEnd) {
                wrapperDiv.setAttribute('data-max-list', String(maxList));
            } else {
                wrapperDiv.removeAttribute('data-max-list');
            }
            if (maxHead >= renderEnd) {
                wrapperDiv.setAttribute('data-max-head', String(maxHead));
            } else {
                wrapperDiv.removeAttribute('data-max-head');
            }
            if (pendLine >= renderEnd) {
                wrapperDiv.setAttribute('data-pend-line', String(pendLine));
                wrapperDiv.setAttribute('data-pend-phase', pendPhase);
                wrapperDiv.setAttribute('data-pend-cur', String(pendCur));
            } else {
                wrapperDiv.removeAttribute('data-pend-line');
                wrapperDiv.removeAttribute('data-pend-phase');
                wrapperDiv.removeAttribute('data-pend-cur');
            }
            if (pendHead >= renderEnd) {
                wrapperDiv.setAttribute('data-pend-head', String(pendHead));
            } else {
                wrapperDiv.removeAttribute('data-pend-head');
            }
            wrapperDiv.removeAttribute('data-last-break');
            wrapperDiv.removeAttribute('data-break-fence');
            wrapperDiv.setAttribute('data-p0-state', 'p');
            wrapperDiv.removeAttribute('data-p0-pos');

            // Render KaTeX and copy buttons ONLY on the newly inserted nodes --
            // O(inserted) per step, not O(n) rescanning of already-rendered
            // content.  The copy pass runs on every commit (no backtick gate):
            // a delta without ``` can still create a <pre> (the mask's
            // synthetic fence when a re-stashed continuation renders, or a
            // 4-space indented code block), and the old per-step scan hosted
            // it on this same commit.
            if (firstInserted) {
                var anchor = firstInserted.previousSibling || firstInserted;
                renderMathInRange(anchor, lastInserted);
                recordMathSites(wrapperDiv, firstInserted, lastInserted);
                // Null anchor when firstInserted has no previous sibling:
                // the range then starts at the parent's first child, so a
                // fence opening a segment's first commit gets its button
                // here, not only from the turn-end sweep.
                injectCopyButtonsInRange(firstInserted.previousSibling, lastInserted);
            }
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
        /*  with monotonically advancing per-length pointers -- the matching  */
        /*  is O(runs x distinct run lengths) per line, i.e. O(line) for the  */
        /*  bounded run-length variety of real text, even with many unpaired  */
        /*  backticks.                                                        */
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
            var fenceLines = [];          // pending fence content lines
            var heldLine = '';            // final candidate closer line, held for next delta

            // If the text itself contains %code_N% tokens (LLM output), use a
            // different placeholder family to avoid a restore collision (same
            // idea as the mth escape system).
            var prefix = /%code_\d+%/.test(text) ? 'codeB_' : 'code_';

            function pushTo(pos) {
                if (pos > i) out.push(text.substring(i, pos));
                i = pos;
            }

            // The fence content with the legacy fenceBuf ternary's quirk
            // preserved (the byte-identical contract): an empty line arriving
            // while the content is still empty was discarded (the ternary
            // reset to that line instead of appending it), so leading blank
            // lines never reach the <pre>, and a fence whose lines are all
            // blank has no content at all (no sentinel is emitted).
            function fenceContent() {
                var k = 0;
                while (k < fenceLines.length && fenceLines[k] === '') k++;
                return k === fenceLines.length ? '' : fenceLines.slice(k).join('\n');
            }

            function flushFence(withNewline) {
                var content = fenceContent();
                if (content !== '') {
                    codeContents.push(content);
                    // Emit the sentinel at the fence opener's indent: a
                    // column-0 sentinel is shallower than an indented fence's
                    // enclosing list item, which would make marked close the
                    // fence empty and demote the sentinel to prose (the fence
                    // content leaking out below the box as a paragraph).
                    out.push(' '.repeat(fenceIndent) +
                             HTML_SENTINEL_CHAR + prefix + (codeContents.length - 1) +
                             HTML_SENTINEL_CHAR + (withNewline ? '\n' : ''));
                }
                fenceLines.length = 0;
            }

            // Inline code spans for one line, in one pass.  i sits at the
            // line's first backtick (not a fence).  All backtick runs on the
            // line are gathered in a single forward scan, then each opener is
            // matched to the next same-length run (the closer) using a
            // monotonically advancing pointer per run length -- the matching
            // is O(runs x distinct run lengths), i.e. O(line length) for the
            // bounded run-length variety of real text, even with many
            // unpaired backticks.  Spans are same-line only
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
                            fenceLines.push(line);
                        }
                        i = L;
                        break;
                    }
                    fenceLines.push(line);
                    i = ce + 1;
                    continue;
                }

                if (text[i] !== '`') {
                    // Literal text up to the next backtick (chunked: one push).
                    var nb = text.indexOf('`', i);
                    var stop = nb === -1 ? L : nb;
                    var seg = text.substring(i, stop);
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
                    continue;
                }

                // Inline spans: process the whole line in one pass.
                processLineSpans();
            }
            pushTo(L);
            var fenceOpen = inFence;
            var bufAtEnd = fenceContent();          // capture before flushFence clears it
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

        // CommonMark closer rule (matching maskCodeRegions): at most 3
        // leading spaces, a backtick run of length >= fenceRunLen, then only
        // spaces.
        function isFenceCloseLine(line, fenceRunLen) {
            var p = 0;
            while (p < line.length && line[p] === ' ') p++;
            if (p > 3) return false;
            var rb = 0;
            while (p + rb < line.length && line[p + rb] === '`') rb++;
            if (rb < fenceRunLen) return false;
            var q = p + rb;
            while (q < line.length) {
                if (line[q] !== ' ') return false;
                q++;
            }
            return true;
        }

        // Find the line in delta that closes a fence already open before the
        // delta starts.  firstLinePartial: the delta starts mid-line
        // (the previous commit ended mid-line), so the first line is a
        // continuation of an earlier fence line and can never be the closer.
        // Returns { contentEnd, closeEnd } -- contentEnd is the start of the
        // close line (fence content is delta[0..contentEnd)), closeEnd is the
        // index just past the close line's newline (or delta.length when the
        // close line is the last line without a trailing newline) -- or null
        // when no close line is present.  Single O(delta) scan.
        function findFenceCloseInDelta(delta, fenceRunLen, firstLinePartial) {
            var L = delta.length;
            var lineStart = 0;
            var i = 0;
            function checkLine(ls, le) {
                if (!isFenceCloseLine(delta.substring(ls, le), fenceRunLen)) return null;
                return { contentEnd: ls, closeEnd: le === L ? L : le + 1 };
            }
            while (i < L) {
                if (delta[i] === '\n') {
                    // The first line is a continuation of an earlier fence
                    // line when firstLinePartial; it can never be the closer.
                    if (!(lineStart === 0 && firstLinePartial)) {
                        var res = checkLine(lineStart, i);
                        if (res) return res;
                    }
                    lineStart = i + 1;
                }
                i++;
            }
            // Final line (no trailing newline) can still be the closer --
            // unless the whole delta is one partial first line.
            if (lineStart === 0 && firstLinePartial) return null;
            return checkLine(lineStart, L);
        }

        // Proper prefixes of the C++ stream-escape tokens -- %lt%, %gt% and
        // their backslash-escaped forms, plus &amp; (C++ escapes every &, so
        // a bare & in the raw stream is always the start of one).  A fence
        // commit that ends mid-token must hold the partial back and prepend
        // it to the next commit, or the split token renders as literal text.
        var PARTIAL_ESCAPE_PREFIXES =
            ['&amp', '%\\lt', '&am', '%lt', '%gt', '%\\l', '%\\g', '&a', '%l', '%g', '%\\', '&', '%'];

        // Longest suffix of s (length <= 4) that is a proper prefix of a
        // stream-escape token, or '' when s does not end mid-token.  O(1).
        // Must run on the RAW (pre-unescape) stream text: a user-literal
        // '%lt%' (escaped form in the stream: '%\lt%') is NOT a partial.
        // A trailing COMPLETE token is not a partial either: its final char
        // closes the token (holding it would split the token from the next
        // commit's content and change how the pair unescapes).
        function longestPartialEscapeSuffix(s) {
            if (/(?:%\\?(?:lt|gt)%|&amp;)$/.test(s)) return '';
            for (var n = Math.min(4, s.length); n >= 1; n--) {
                var suf = s.substring(s.length - n);
                if (PARTIAL_ESCAPE_PREFIXES.indexOf(suf) !== -1) return suf;
            }
            return '';
        }

        // Plan a fence-continuation commit: the delta starts inside a fence
        // that a previous commit left open.  Pure function (no DOM) so the
        // plan is unit-testable; the caller performs the DOM ops:
        //   appendText  the fence content in this delta, unescaped for
        //               textContent ( %lt% %gt% -> < > , &amp; -> & ), or
        //               null when the delta has no fence content (it starts
        //               at the close line).  The caller prepends '\n' when
        //               the previous commit ended at a line boundary AND the
        //               block already has content (it knows both; this
        //               function does not).
        //   rest        text after the close line, to be run through the
        //               normal pipeline (marked etc.) with parity 0.
        //   closeFound  the fence closed inside this delta.
        //   endMidLine  when the fence is still open: the appended content's
        //               last line lacks its newline (a held closer candidate
        //               completes a line, so it does not count as mid-line).
        //   pending     a partial escape token held back from the (still open)
        //               fence content's end; prepend it to the NEXT commit.
        //   heldLine    a closer candidate line held back from the (still
        //               open) fence content's end; the NEXT commit judges the
        //               completed line (candidate + its first line).
        // pending: partial escape token held back by the previous commit.
        // heldLine: closer candidate line held back by the previous commit.
        function fenceContinuationCommit(delta, fenceRunLen, firstLinePartial, pending, heldLine) {
            pending = pending || '';
            heldLine = heldLine || '';
            var work = delta;

            // A held closer candidate: the completed line = heldLine + the
            // delta's first line.  Judge it before anything else.
            if (heldLine !== '') {
                var nl = work.indexOf('\n');
                var firstLine = nl === -1 ? work : work.substring(0, nl);
                var combined = heldLine + firstLine;
                if (nl === -1 && /^ {0,3}`*$/.test(combined)) {
                    // Still unterminated and still a candidate: keep holding;
                    // nothing to append this commit.  (pending is always ''
                    // here: a held line means the previous content ended on a
                    // complete line, so no escape token is split.)
                    return { appendText: null, rest: '', closeFound: false,
                             endMidLine: false, pending: '', heldLine: combined };
                }
                if (nl !== -1 && isFenceCloseLine(combined, fenceRunLen)) {
                    // The completed line is the closer: no content from it.
                    return {
                        appendText: (pending !== '') ? unescapeMathTex(pending) : null,
                        rest: work.substring(nl + 1),
                        closeFound: true, endMidLine: false,
                        pending: '', heldLine: ''
                    };
                }
                if (nl !== -1) {
                    // The completed line is a content line.
                    work = combined + work.substring(nl);
                } else {
                    // No newline yet and no longer a candidate: the completed
                    // line is content, still mid-line.
                    work = combined;
                }
                firstLinePartial = false;   // the first line is now complete
            }

            var close = findFenceCloseInDelta(work, fenceRunLen, firstLinePartial);
            var rest = close ? work.substring(close.closeEnd) : '';
            var newHeld = '';
            var rawBase;
            if (close) {
                rawBase = work.substring(0, close.contentEnd);
            } else {
                // The fence stays open: hold a final closer candidate line
                // (a commit boundary may land mid-closer-line on any commit)
                // so the next commit can judge the COMPLETED line.
                var lastNl = work.lastIndexOf('\n');
                var finalLine = work.substring(lastNl + 1);
                if (finalLine !== '' && /^ {0,3}`*$/.test(finalLine)) {
                    newHeld = finalLine;
                    rawBase = work.substring(0, lastNl + 1);
                } else {
                    rawBase = work;
                }
            }
            var raw = pending + rawBase;
            // Match the mask's convention: the last content line does not keep
            // its newline (the \n before the close line, or a trailing \n at
            // delta end, is a line terminator, not content).  Without this,
            // every append would add a spurious trailing newline to <pre>.
            if (raw.length > 0 && raw.charAt(raw.length - 1) === '\n') {
                raw = raw.substring(0, raw.length - 1);
            }
            // An escape token split across commits renders as literal text, so
            // when the fence stays open, hold any partial token at the end of
            // the (pending + new) content for the next commit.  When the fence
            // closes, the combined raw text is unescaped whole (the partial
            // either completes or is a literal).
            var newPending = '';
            var content = raw;
            if (!close) {
                newPending = longestPartialEscapeSuffix(raw);
                if (newPending !== '') {
                    content = raw.substring(0, raw.length - newPending.length);
                }
            }
            return {
                appendText: (content !== '') ? unescapeMathTex(content) : null,
                rest: rest,
                closeFound: !!close,
                endMidLine: !close && newHeld === '' && work.length > 0 &&
                            work.charAt(work.length - 1) !== '\n',
                pending: newPending,
                heldLine: newHeld
            };
        }

        // Strip dangerous URLs (javascript:, data:, vbscript:,
        // protocol-relative //) from href/src attributes in HTML produced by
        // marked.parse().  The bundled marked does no URL cleaning of its own,
        // so this is the primary URL defense.  Quoted values use a strict
        // allowlist (default-deny).  Unquoted values -- which raw HTML can
        // carry and which marked passes through verbatim -- block only
        // executable schemes (decoding character-reference colons), so that
        // legitimate unquoted tokens in prose and code spans are left intact.
        function sanitizeMarkdownHtml(html) {
            return html.replace(/(href|src)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`]+))/gi, function(m, attr, dval, sval, uval) {
                if (dval !== undefined || sval !== undefined) {
                    var val = (dval !== undefined ? dval : sval).trim();
                    if (/^\/\//.test(val)) return attr + '=""';
                    if (/^(https?:|mailto:|#|\/)/i.test(val)) return m;
                    return attr + '=""';
                }
                var u = uval.replace(/&colon;|&#0*58;|&#x0*3a;/gi, ':');
                if (/^\/\//.test(u)) return attr + '=""';
                if (/^(javascript|vbscript|data):/i.test(u)) return attr + '=""';
                return m;
            });
        }

        // Open every anchor in a new tab so clicking a URL (in LLM text or a
        // think block) never navigates the viewer away from the session.  Runs
        // over the marked output as a string, like the sanitize/scrub passes
        // above; adds the attributes only when absent.
        function forceLinksNewTab(html) {
            return html.replace(/<a\b([^>]*)>/gi, function(m, attrs) {
                if (/\btarget\s*=/i.test(attrs)) return m;
                return '<a target="_blank" rel="noopener noreferrer"' + attrs + '>';
            });
        }

        // Second-layer defense, applied to the marked output (before code
        // regions are restored, so it never sees fence content):
        //   1. Remove <script>...</script> element pairs entirely.
        //   2. Remove on* handler attributes from real tags only.
        // The CSP (script-src 'self') is the primary boundary and blocks these
        // in the live DOM; this scrub additionally keeps the DOM clean so the
        // exported HTML (which carries no CSP) cannot inherit an executable
        // <script> or handler, and stops an unterminated <script> from making
        // the browser treat the rest of a streaming fragment as script text.
        // Code spans show "<script>" as "&lt;script&gt;" (entity-escaped by
        // marked) and fences are sentinel-masked, so neither matches here.
        function scrubDangerousHtml(html) {
            html = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, '');
            html = html.replace(/<[a-z][a-z0-9]*(?:"[^"]*"|'[^']*'|[^<>])*\/?>/gi, function(tag) {
                return tag.replace(/\son\w+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '');
            });
            return html;
        }

        // Shared pipeline: mask code regions, extract math delimiters, run
        // through marked, render KaTeX.  Used by both rawTextToHtml (streaming)
        // and segToHtml (full re-render).  Every step is a single linear pass
        // over its input, so the pipeline is O(N) per call; progressive
        // rendering feeds each character exactly once, so O(N) per segment.
        function convertTextToHtml(text, startInFence) {
            var mathBlocks = [];
            var masked = maskCodeRegions(text, startInFence);
            var content = masked.text;

            content = content.replace(/\$\$([\s\S]*?)\$\$/g, function(_, m) {
                mathBlocks.push({ tex: m.trim(), display: true, srcEsc: m });
                return HTML_SENTINEL_CHAR + 'mth_' + (mathBlocks.length - 1) + HTML_SENTINEL_CHAR;
            });

            // Extract inline math $...$ so that | inside $a|b$ doesn't get
            // treated as a table delimiter by marked.  $ pairs inside code
            // regions can't reach here (masked above).  Candidates are still
            // validated at restore time: a $ pair in prose is usually an
            // env-var reference, not math.
            content = content.replace(/\$([^\$\n]+?)\$/g, function(_, m) {
                mathBlocks.push({ tex: m.trim(), display: false, srcEsc: m });
                return HTML_SENTINEL_CHAR + 'mth_' + (mathBlocks.length - 1) + HTML_SENTINEL_CHAR;
            });

            var html;
            if (typeof marked !== 'undefined') {
                var content2 = content.replace(/\\\\/g, '\x00\x00');
                html = marked.parse(content2, { breaks: true });
                html = html.replace(/\x00\x00/g, '\\\\');
                html = sanitizeMarkdownHtml(html);
                html = scrubDangerousHtml(html);
                html = forceLinksNewTab(html);
            } else {
                var esc = content.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
                html = '<pre style="white-space:pre-wrap;">' + esc + '</pre>';
            }

            // Restore masked code content verbatim (still C++-escaped: &amp;
            // and %lt%/%gt% tokens).  Runs before htmlUnescapeSentinels so the
            // %lt%/%gt% inside resolve to entities like everywhere else.
            var codeRe = new RegExp(HTML_SENTINEL_CHAR + masked.prefix + '(\\d+)' + HTML_SENTINEL_CHAR, 'g');
            html = html.replace(codeRe, function(_, idx) {
                return masked.codeContents[parseInt(idx)];
            });
            html = htmlUnescapeSentinels(html);

            // Render math blocks directly with KaTeX -- no raw delimiters in DOM.
            html = html.replace(new RegExp(HTML_SENTINEL_CHAR.replace(/[|\\{}()[\]^$+*?.]/g, '\\$&') + 'mth_(\\d+)' + HTML_SENTINEL_CHAR.replace(/[|\\{}()[\]^$+*?.]/g, '\\$&'), 'g'), function(_, idx) {
                var block = mathBlocks[parseInt(idx)];
                // A token this call's extraction never created: a literal
                // %mth_N% from the stream text that escaped escapeMth when
                // split across input chunks (the per-chunk escape sees no
                // closing % on the first side).  Emit it back as literal
                // text -- the same way unescapeMth leaves raw tokens alone --
                // instead of crashing the render loop mid-iteration.
                if (!block) return _;
                // tex: raw, for KaTeX input only.  srcHtml: the HTML-entity
                // form of the candidate, used by every non-render fallback --
                // a sentinel-unescaped < or > would be parsed as a real tag by
                // the later innerHTML, so the fallback must emit entities (the
                // way the main text path does), not raw characters.
                var tex = unescapeMathTex(block.tex);
                var srcHtml = htmlUnescapeSentinels(block.srcEsc);
                if (!block.display) {
                    // Inline $...$ validation (LIM_INLINE_LATEX=1): the same
                    // byte sequence in prose is usually a shell/env reference,
                    // so render only candidates that look like deliberate
                    // inline math:
                    //   1. TeX convention: a math delimiter never abuts
                    //      whitespace.  This is what kills the adjacent-env-var
                    //      pairing artifacts: in "$HOME $PATH" / "$HOME and
                    //      $PATH" the non-greedy pair captures "HOME " /
                    //      "HOME and ", which ends in whitespace.
                    //   2. Backticks never appear in math -- they mark code.
                    //   3. It must actually parse as math.
                    // Clean unspaced pairs like $N$ and $H_0$ render as math;
                    // only a parse failure (or mode 0) leaves them literal.
                    // $ pairs in code regions never reach here (masked above
                    // by maskCodeRegions).  Fallback is the exact original
                    // text (srcEsc is the untrimmed capture), HTML-escaped.
                    if (!LIM_INLINE_LATEX_ENABLED) return '$' + srcHtml + '$';
                    var src = block.srcEsc;
                    if (/\s/.test(src.charAt(0)) || /\s/.test(src.charAt(src.length - 1))) {
                        return '$' + srcHtml + '$';
                    }
                    if (src.indexOf('`') !== -1) return '$' + srcHtml + '$';
                    if (typeof katex !== 'undefined' && typeof katex.renderToString === 'function') {
                        try {
                            return katex.renderToString(tex, { displayMode: false, throwOnError: true });
                        } catch(e) {}
                    }
                    return '$' + srcHtml + '$';
                }
                // Display $$...$$: intentional block math -- render as before.
                if (typeof katex !== 'undefined' && typeof katex.renderToString === 'function') {
                    try {
                        var result = katex.renderToString(tex, { displayMode: true, throwOnError: false });
                        if (!result.includes('katex-error')) return result;
                    } catch(e) {}
                }
                return '$$' + srcHtml + '$$';
            });

            return { html: html, endParity: masked.endParity,
                     endMidLine: masked.endMidLine,
                     endHasContent: masked.endHasContent,
                     endFenceRunLen: masked.endFenceRunLen,
                     endHeldLine: masked.endHeldLine };
        }

        // Persist fence-continuation state on the wrapper from a pipeline
        // result.  A delta can start inside a fence opened by an earlier
        // delta (forced mid-fence render), so the parity is persisted on the
        // wrapper; the other fence-state attributes feed the fence-continuation
        // append (data-fence-midline / data-fence-content decide the
        // leading-newline rule; data-fence-runlen is the closer rule).
        function writeFenceAttrs(wrapperDiv, r) {
            if (!wrapperDiv) return;
            wrapperDiv.setAttribute('data-fence-parity', r.endParity ? '1' : '0');
            if (r.endParity) {
                if (r.endMidLine) wrapperDiv.setAttribute('data-fence-midline', '1');
                else wrapperDiv.removeAttribute('data-fence-midline');
                if (r.endHasContent) wrapperDiv.setAttribute('data-fence-content', '1');
                else wrapperDiv.removeAttribute('data-fence-content');
                wrapperDiv.setAttribute('data-fence-runlen', String(r.endFenceRunLen || 3));
            } else {
                wrapperDiv.removeAttribute('data-fence-midline');
                wrapperDiv.removeAttribute('data-fence-content');
                wrapperDiv.removeAttribute('data-fence-runlen');
            }
        }

        function rawTextToHtml(text, segType, wrapperDiv) {
            var v = wrapperDiv ?
                (wrapperDiv.getAttribute('data-fence-parity') === '1' ? 1 : 0) : 0;
            var r = convertTextToHtml(text, v);
            writeFenceAttrs(wrapperDiv, r);
            return r.html;
        }

        // Last <pre><code> element among the nodes from firstNode to
        // lastNode (siblings, inclusive) -- the open fence's code element,
        // when an inserted commit ends inside an unclosed fence.  O(new
        // nodes only), not O(wrapper).
        function findLastPreCode(firstNode, lastNode) {
            if (!firstNode) return null;
            var found = null;
            var node = firstNode;
            while (node) {
                if (node.nodeType === 1) {
                    var pres = (node.nodeName === 'PRE') ?
                        [node] : Array.prototype.slice.call(node.querySelectorAll('pre'));
                    if (pres.length > 0) found = pres[pres.length - 1];
                }
                if (node === lastNode) break;
                node = node.nextSibling;
            }
            return found ? found.querySelector('code') : null;
        }

        // marked terminates the <pre><code> content of ANY fence with \n --
        // even when the fence is UNTERMINATED and the source's last line has
        // no newline (and an empty fence emits a lone \n).  The fence-
        // continuation protocol assumes the stashed <code> holds the mask's
        // convention (no terminator after the last content line), so strip
        // marked's added trailing \n at stash time.  Without this, a commit
        // boundary landing at a line terminator renders a blank line (the
        // continuation's leading-\n prefix meets marked's \n), and a
        // boundary mid-line splits the line in two.  The last child is a
        // single text node at this point (fresh from the sentinel restore).
        function stripCodeTrailingNewline(codeEl) {
            if (!codeEl) return;
            var last = codeEl.lastChild;
            if (last && last.nodeType === 3 &&
                last.nodeValue.charAt(last.nodeValue.length - 1) === '\n') {
                last.nodeValue = last.nodeValue.slice(0, -1);
            }
        }

        // Render deltaText and insert it into the segment wrapper (or its
        // .think-body), handling fence continuation: when the delta starts
        // inside a fence the previous commit left open (data-fence-parity=1
        // and a stashed code element), the fence lines are appended as a
        // text node to the EXISTING <pre><code> instead of being rendered
        // through marked as a synthetic-fence block -- which would split one
        // logical code block into one <pre> per commit.  When the fence
        // closes inside the delta, only the post-close remainder goes
        // through marked.  Returns { firstInserted, lastInserted }.
        function commitDeltaHtml(wrapperDiv, segIndex, deltaText) {
            var segType = segments[segIndex].type;
            var target = (segType === SEG_THINK) ?
                wrapperDiv.querySelector('.think-body') : wrapperDiv;
            var firstInserted = null, lastInserted = null;

            function insertHtml(html) {
                var fragment = htmlFragment(html);
                while (fragment.firstChild) {
                    if (!firstInserted) firstInserted = fragment.firstChild;
                    lastInserted = fragment.firstChild;
                    target.appendChild(fragment.firstChild);
                }
            }

            // Normal-pipeline render with sentinel hold-back: if the delta
            // ends inside an open fence AND its tail is a partial sentinel,
            // render the trimmed text and hold the partial for the next
            // commit (a sentinel split across commits would otherwise render
            // as literal text).  When the fence is not open at the end, the
            // full text renders as before (a trailing partial in non-fence
            // text is pre-existing behavior, unchanged).
            function renderWithHold(text) {
                var start = wrapperDiv.getAttribute('data-fence-parity') === '1' ? 1 : 0;
                var hold = longestPartialEscapeSuffix(text);
                var r = null, used = false;
                if (hold !== '') {
                    var rt = convertTextToHtml(
                        text.substring(0, text.length - hold.length), start);
                    if (rt.endParity) { r = rt; used = true; }
                }
                if (!used) r = convertTextToHtml(text, start);
                writeFenceAttrs(wrapperDiv, r);
                return { r: r, hold: used ? hold : '' };
            }

            if (wrapperDiv.getAttribute('data-fence-parity') === '1' &&
                wrapperDiv.__openFenceCode) {
                var runLen = scanIntAttr(wrapperDiv, 'data-fence-runlen', 3);
                var partial = wrapperDiv.getAttribute('data-fence-midline') === '1';
                var hasContent = wrapperDiv.getAttribute('data-fence-content') === '1';
                var heldNow = wrapperDiv.__fenceHeldLine || '';
                var pendNow = wrapperDiv.__fencePending || '';
                // An empty stashed fence (no content line committed yet) whose
                // opener line was committed WITHOUT its newline: the mask's
                // fenceLines is empty, so endMidLine was false even though the
                // text ended mid-line on the opener run.  The next delta then
                // starts with the opener's missing terminator \n -- not
                // content: consume it, or the box gains a spurious leading
                // blank line.  With content already present (or a held/pending
                // line to judge first) a leading \n is a genuine terminator.
                var contDelta = deltaText;
                if (!hasContent && heldNow === '' && pendNow === '' &&
                    deltaText.charAt(0) === '\n') {
                    contDelta = deltaText.substring(1);
                }
                var plan = fenceContinuationCommit(contDelta, runLen, partial,
                    pendNow, heldNow);
                if (plan.appendText !== null) {
                    var prefix = (!partial && hasContent) ? '\n' : '';
                    wrapperDiv.__openFenceCode.appendChild(
                        document.createTextNode(prefix + plan.appendText));
                    if (!plan.closeFound) {
                        // Fence still open: content now exists.
                        wrapperDiv.setAttribute('data-fence-content', '1');
                    }
                }
                if (plan.closeFound) {
                    // Fence closed in this delta: clear continuation state;
                    // the post-close remainder renders normally (parity 0).
                    wrapperDiv.__openFenceCode = null;
                    wrapperDiv.__fencePending = null;
                    wrapperDiv.__fenceHeldLine = null;
                    wrapperDiv.setAttribute('data-fence-parity', '0');
                    wrapperDiv.removeAttribute('data-fence-midline');
                    wrapperDiv.removeAttribute('data-fence-content');
                    wrapperDiv.removeAttribute('data-fence-runlen');
                    if (plan.rest !== '') {
                        var rr = renderWithHold(plan.rest);
                        insertHtml(rr.r.html);
                        if (rr.r.endParity) {
                            // The remainder opened a new fence: stash it.
                            wrapperDiv.__openFenceCode =
                                findLastPreCode(firstInserted, lastInserted);
                            stripCodeTrailingNewline(wrapperDiv.__openFenceCode);
                            wrapperDiv.__fencePending = rr.hold || null;
                            wrapperDiv.__fenceHeldLine =
                                rr.r.endHeldLine || null;
                        } else {
                            wrapperDiv.__fencePending = null;
                            wrapperDiv.__fenceHeldLine = null;
                        }
                    }
                } else if (plan.endMidLine) {
                    // Still open, appended content ends mid-line.
                    wrapperDiv.setAttribute('data-fence-midline', '1');
                    wrapperDiv.__fencePending = plan.pending || null;
                    wrapperDiv.__fenceHeldLine = plan.heldLine || null;
                } else {
                    wrapperDiv.removeAttribute('data-fence-midline');
                    wrapperDiv.__fencePending = plan.pending || null;
                    wrapperDiv.__fenceHeldLine = plan.heldLine || null;
                }
                // (No close: stash and parity are unchanged.)
            } else {
                var rr = renderWithHold(deltaText);
                insertHtml(rr.r.html);
                // Stash (or clear) the open fence's code element.
                if (rr.r.endParity) {
                    wrapperDiv.__openFenceCode =
                        findLastPreCode(firstInserted, lastInserted);
                    stripCodeTrailingNewline(wrapperDiv.__openFenceCode);
                    wrapperDiv.__fencePending = rr.hold || null;
                    wrapperDiv.__fenceHeldLine = rr.r.endHeldLine || null;
                } else {
                    wrapperDiv.__openFenceCode = null;
                    wrapperDiv.__fencePending = null;
                    wrapperDiv.__fenceHeldLine = null;
                }
            }
            return { firstInserted: firstInserted, lastInserted: lastInserted };
        }

        // Parse an HTML string into a DocumentFragment (no outerHTML wrapper).
        function htmlFragment(htmlStr) {
            var template = document.createElement('template');
            template.innerHTML = unescapeMth(htmlStr);
            return template.content;
        }

        // Try progressive paragraph-boundary rendering of the segment's
        // tail (the chunk was already appended there by attachPayload).
        function appendRawText(wrapperDiv, segIndex) {
            progressiveRender(wrapperDiv, segIndex);
        }

        // Merge adjacent same-type segments into one.  attachPayload's eager
        // same-type append handles the common case with one small tail
        // append; this pass catches the residual: a pair that became
        // adjacent only after the speed segment sitting between them was
        // filtered out on a previous frame.  Speed is filtered AFTER this pass, so a
        // speed-blocked pair merges on the next frame -- even if that frame
        // carries only a speed payload.  The merge requires the survivor to
        // still be open (segmentOpen): merging into a committed segment
        // would full-re-render it (the paced paragraphs deliberately stay
        // separate from the previous turn's committed segment).  The merged
        // segment keeps the first segment's base (the rendered prefix is
        // unchanged) and takes the second segment whole into its tail, so
        // the full text order stays base + tail1 + base2 + tail2.
        function coalesceSegments() {
            let i = 1;
            while (i < segments.length) {
                if (segments[i].type !== SEG_SPEED &&
                    segments[i].type === segments[i - 1].type &&
                    segments[i].base.length + segments[i].tail.length > 0 &&
                    segmentOpen(segments[i - 1])) {
                    segments[i - 1].tail +=
                        segments[i].base + segments[i].tail;
                    // The merged segment's wrapper (already showing the
                    // committed part of its content) is removed from the DOM
                    // in place: its content re-renders through the surviving
                    // segment's wrapper from the merged tail.  Removing it
                    // here -- not in the end trim -- keeps the wrappers of
                    // the segments AFTER the merge point, which the splice
                    // shifts.
                    removeSegmentWrapper(segments[i]);
                    segments.splice(i, 1);
                } else {
                    i++;
                }
            }
        }

        // Detach a segment's wrapper from the DOM (no-op when it has none).
        // The segment object itself is discarded by the caller's splice.
        function removeSegmentWrapper(seg) {
            if (!seg.wrapper) return;
            if (seg.wrapper.parentNode === outputDiv)
                outputDiv.removeChild(seg.wrapper);
            seg.wrapper = undefined;
            seg._segAttr = undefined;
        }

        // The coalesce merge and the speed filter splice the segment array,
        // shifting the index of every segment after the splice point: make
        // the wrappers' data-seg attributes track the current index.  The
        // _segAttr cache skips the setAttribute when the value is current.
        function resyncSegAttrs() {
            for (let i = 0; i < segments.length; i++) {
                const seg = segments[i];
                if (seg.wrapper && seg._segAttr !== i) {
                    seg._segAttr = i;
                    seg.wrapper.setAttribute('data-seg', String(i));
                }
            }
        }

        // Auto-collapse think blocks when a non-THINK segment appears.
        function autoCollapseThinkBlocks() {
            for (let i = 0; i < segments.length; i++) {
                const seg = segments[i];
                if (seg.type !== SEG_THINK || !seg.wrapper) continue;
                if (!seg.wrapper.hasAttribute('data-think-collapsed')) {
                    collapseThinkBlock(seg.wrapper, 'auto');
                }
            }
        }
        /* ------------------------------------------------------------------ */
        /*  Incremental render helpers                                        */
        /* ------------------------------------------------------------------ */

        // Materialize a segment's full text (base + tail), O(S) once: used
        // only by whole-segment re-renders (the non-raw and shrink paths).
        function segToText(seg) {
            return seg.base + seg.tail;
        }

        function segToHtml(seg) {
            if (seg.type === SEG_LLM_TEXT) {
                return convertTextToHtml(segToText(seg)).html;
            } else if (seg.type === SEG_THINK) {
                var html = convertTextToHtml(segToText(seg)).html;
                return '<div class="think-header">' +
                    '<span class="arrow">&#9660;</span> Thinking' +
                    '</div>' +
                    '<div class="think-body">' + html + '</div>';
            } else {
                return segToText(seg);
            }
        }

        // Inject copy buttons into <pre><code> blocks within a specific parent div.
        // Buttons are placed in a wrapper div around each <pre> so they stay visible
        // when the code block is scrolled (the <pre> has overflow-y: auto).
        function injectCopyButtons(parentDiv) {
            parentDiv.querySelectorAll('pre code').forEach(function(codeEl) {
                const pre = codeEl.parentElement;
                if (!pre || pre.classList.contains('copy-btn-host')) return;
                pre.classList.add('copy-btn-host');

                const wrapper = document.createElement('div');
                wrapper.className = 'code-block-wrapper';
                pre.parentNode.insertBefore(wrapper, pre);
                wrapper.appendChild(pre);

                const btn = document.createElement('button');
                btn.className = 'copy-btn';
                btn.textContent = 'Copy';
                btn.addEventListener('click', function() {
                    const textToCopy = codeEl.textContent;

                    if (navigator.clipboard && navigator.clipboard.writeText) {
                        navigator.clipboard.writeText(textToCopy).then(function() {
                            btn.textContent = 'Copied!';
                            setTimeout(function() { btn.textContent = 'Copy'; }, 1500);
                        }).catch(function(err) {
                            console.warn('Clipboard API failed:', err);
                            fallbackCopy(textToCopy, btn);
                        });
                    } else {
                        fallbackCopy(textToCopy, btn);
                    }
                });
                wrapper.appendChild(btn);
            });
        }

        // Inject copy buttons only into <pre><code> blocks within the nodes between
        // startNode (exclusive) and endNode (inclusive); a null startNode starts
        // at the parent's first child (covering the range's first node).  Avoids
        // O(n^2) rescanning of already-processed code blocks on every
        // progressive-render step.
        function injectCopyButtonsInRange(startNode, endNode) {
            var parent = (startNode || endNode).parentNode;
            var nodes = [];
            var node = startNode ? startNode.nextSibling : parent.firstChild;
            while (node && node !== endNode) {
                nodes.push(node);
                node = node.nextSibling;
            }
            nodes.push(endNode);

            var tmp = document.createElement('div');
            nodes.forEach(function(n) { tmp.appendChild(n); });

            injectCopyButtons(tmp);

            // Move nodes back into the real DOM, preserving order.
            // Each insertBefore must target the node AFTER the last-inserted one,
            // otherwise all nodes end up in reverse order (each new insert goes
            // before the previous one at startNode.nextSibling).  With a null
            // start the first node goes back before the first remaining child.
            var ref = startNode;
            while (tmp.firstChild) {
                var n = tmp.firstChild;
                parent.insertBefore(n, ref ? ref.nextSibling : parent.firstChild);
                ref = n;
            }
        }


        function renderMathInDiv(parentDiv) {
            if (typeof renderMathInElement === 'function') {
                renderMathInElement(parentDiv, {
                    // No single-$ delimiter: inline math is fully handled by the
                    // validated pipeline in convertTextToHtml; a blind $ pairing
                    // over the DOM would re-render env vars that the pipeline
                    // deliberately left as raw text.
                    delimiters: [
                        { left: '$$',  right: '$$',  display: true  },
                        { left: '\\(', right: '\\)', display: false },
                        { left: '\\[', right: '\\]', display: true  }
                    ],
                    // Tool labels (e.g. exec_shell("find ... \( -type f ...\)"))
                    // are raw diagnostic text, never intended math: skip them
                    // entirely so shell commands are never typeset as KaTeX.
                    ignoredClasses: ['tool-label'],
                    throwOnError: false
                });
            }
        }

        // Render math with KaTeX only on the nodes between startNode (exclusive)
        // and endNode (inclusive) within their shared parent.  This avoids the
        // O(n^2) behaviour of rescanning already-rendered content on every
        // progressive-render step: each new fragment is rendered exactly once.
        function renderMathInRange(startNode, endNode) {
            if (!LIM_INLINE_LATEX_ENABLED || typeof renderMathInElement !== 'function') return;

            // Render directly into a standalone temp div without extracting real
            // nodes -- this avoids reordering block-level elements that can happen
            // when moving DOM nodes in and out of a container.  Instead, we collect
            // all text nodes in range, extract their $...$ content, render it with
            // katex.renderToString, and replace the delimiters inline.
            var parent = startNode.parentNode;
            var textNodes = [];
            var node = startNode.nextSibling;
            while (node && node !== endNode) {
                if (node.nodeType === 3) textNodes.push(node);
                node = node.nextSibling;
            }
            if (endNode.nodeType === 3) textNodes.push(endNode);
            else if (endNode) {
                var walker = document.createTreeWalker(endNode, NodeFilter.SHOW_TEXT);
                while (walker.nextNode()) textNodes.push(walker.currentNode);
            }

            // $$ only: inline $...$ is handled (with validation) by the
            // convertTextToHtml pipeline; a blind $ pairing over DOM text nodes
            // would re-render env vars the pipeline deliberately left raw.
            var delimRe = /\$\$([^\$]+?)\$\$/g;
            textNodes.forEach(function(tn) {
                var text = tn.nodeValue;
                if (!text.includes('$')) return;
                var fragments = [];
                var lastIdx = 0;
                var m;
                while ((m = delimRe.exec(text)) !== null) {
                    if (m.index > lastIdx) fragments.push(document.createTextNode(text.substring(lastIdx, m.index)));
                    var tex = m[1].trim();
                    if (typeof katex !== 'undefined') {
                        try {
                            var result = katex.renderToString(tex, { displayMode: true, throwOnError: false });
                            if (!result.includes('katex-error')) {
                                fragments.push(result);
                            } else {
                                fragments.push(document.createTextNode(m[0]));
                            }
                        } catch(e) {
                            fragments.push(document.createTextNode(m[0]));
                        }
                    } else {
                        fragments.push(document.createTextNode(m[0]));
                    }
                    lastIdx = m.index + m[0].length;
                }
                if (fragments.length === 0) return;
                if (lastIdx < text.length) fragments.push(document.createTextNode(text.substring(lastIdx)));
                // Replace the text node with a fragment containing math spans.
                // Text nodes can't have children, so we must swap it out.
                var frag = document.createDocumentFragment();
                fragments.forEach(function(f) {
                    if (typeof f === 'string') {
                        var t = document.createElement('template');
                        t.innerHTML = f;
                        while (t.content.firstChild) frag.appendChild(t.content.firstChild);
                    } else {
                        frag.appendChild(f);
                    }
                });
                tn.parentNode.replaceChild(frag, tn);
            });
        }

        /*  Incremental auto-render (the force/finish math pass).            */
        /*  The old force/finish path ran renderMathInDiv (KaTeX             */
        /*  auto-render) over the whole target on every force/finish: its    */
        /*  only non-idempotent effect was converting raw math delimiters    */
        /*  the pipeline left in the DOM (display math whose KaTeX render    */
        /*  failed, and literal \( \[ delimiters) -- raw $$ pairs in prose   */
        /*  are pipeline failures, so they always become katex-error spans.  */
        /*  That effect is reproduced incrementally: commits record the      */
        /*  raw math pieces they insert (DOM-invisible); the force/finish    */
        /*  pass converts the newly inserted pieces plus every recorded      */
        /*  piece, in auto-render's exact element scope and output structure */
        /*  (one <span> per piece, katex-error span on failure, pre/code/    */
        /*  script/style/textarea/noscript/option and .tool-label skipped).  */
        /*  Each raw piece is rendered exactly once; base is never           */
        /*  rescanned.                                                       */
        var MATH_DELIMS = [
            { left: '$$',  right: '$$',  display: true  },
            { left: '\\(', right: '\\)', display: false },
            { left: '\\[', right: '\\]', display: true  }
        ];
        // auto-render's ignoredTags plus the viewer's ignoredClasses.
        var MATH_IGNORED_TAGS = { pre: 1, code: 1, script: 1, style: 1,
                                  textarea: 1, noscript: 1, option: 1 };
        var MATH_LEFT_RE = new RegExp('(' + MATH_DELIMS.map(function (d) {
            return d.left.replace(/[-/\\^$*+?.()|[\]{}]/g, '\\$&');
        }).join('|') + ')');

        // auto-render's right-delimiter search: first occurrence of `right`
        // with a backslash-escaped character skipped and { } depth tracked.
        function findDelimRight(right, s, start) {
            for (var n = start, depth = 0; n < s.length; ) {
                var o = s[n];
                if (depth <= 0 && s.slice(n, n + right.length) === right) return n;
                if (o === '\\') n++;
                else if (o === '{') depth++;
                else if (o === '}') depth--;
                n++;
            }
            return -1;
        }

        // auto-render's delimiter parse (its piece splitter): first left
        // delimiter, then the balanced right delimiter; an incomplete piece
        // ends the scan (the rest is text).  Pieces cover the whole string:
        // text pieces carry the raw data, math pieces the raw delimiters and
        // the tex (auto-render passes the whole rawData through when it
        // starts with \begin{).
        function mathPieces(str) {
            var pieces = [];
            var e = str;
            var m;
            while ((m = e.search(MATH_LEFT_RE)) !== -1) {
                if (m > 0) pieces.push({ type: 'text', data: e.slice(0, m) });
                e = e.slice(m);
                var d = MATH_DELIMS[0];
                for (var i = 1; i < MATH_DELIMS.length; i++)
                    if (e.indexOf(MATH_DELIMS[i].left, 0) === 0) { d = MATH_DELIMS[i]; break; }
                var n = findDelimRight(d.right, e, d.left.length);
                if (n === -1) break;
                var raw = e.slice(0, n + d.right.length);
                pieces.push({ type: 'math',
                              raw: raw,
                              tex: /^\\begin{/.test(raw) ? raw : raw.slice(d.left.length, n),
                              display: d.display });
                e = e.slice(n + d.right.length);
            }
            if (e !== '') pieces.push({ type: 'text', data: e });
            return pieces;
        }

        function mathIgnoredEl(el) {
            return !!MATH_IGNORED_TAGS[el.nodeName.toLowerCase()] ||
                (' ' + el.className + ' ').indexOf(' tool-label ') !== -1;
        }

        // auto-render's element walk: text nodes outside the ignored scope,
        // recursing only into non-ignored elements.
        function walkMathTextNodes(el, cb) {
            for (var i = 0; i < el.childNodes.length; i++) {
                var c = el.childNodes[i];
                if (c.nodeType === 3) cb(c);
                else if (c.nodeType === 1 && !mathIgnoredEl(c)) walkMathTextNodes(c, cb);
            }
        }

        // The text nodes of the inserted range firstNode..lastNode (both
        // inclusive, siblings), in auto-render's element scope.
        function mathTextNodesInRange(firstNode, lastNode, cb) {
            var node = firstNode;
            while (node) {
                if (node.nodeType === 3) cb(node);
                else if (node.nodeType === 1 && !mathIgnoredEl(node))
                    walkMathTextNodes(node, cb);
                if (node === lastNode) break;
                node = node.nextSibling;
            }
        }

        // auto-render's per-text-node render (its piece renderer): text
        // pieces stay text nodes; each math piece renders into its own
        // <span> via katex.render (throwOnError:false: a parse failure is a
        // katex-error span inside the <span>, exactly as auto-render).
        function renderMathNodeAuto(textNode) {
            var pieces = mathPieces(textNode.nodeValue);
            var hasMath = false;
            for (var i = 0; i < pieces.length; i++)
                if (pieces[i].type === 'math') { hasMath = true; break; }
            if (!hasMath) return;
            var frag = document.createDocumentFragment();
            pieces.forEach(function (p) {
                if (p.type === 'text') {
                    frag.appendChild(document.createTextNode(p.data));
                } else {
                    var span = document.createElement('span');
                    katex.render(p.tex, span, { displayMode: p.display, throwOnError: false });
                    frag.appendChild(span);
                }
            });
            textNode.parentNode.replaceChild(frag, textNode);
        }

        // Progressive commits: record the raw math pieces this commit
        // inserted (auto-render scope) on the wrapper for the force/finish
        // conversion.  DOM-invisible; same gate as the old force/finish
        // renderMathInDiv (which ran regardless of LIM_INLINE_LATEX_ENABLED).
        function recordMathSites(wrapperDiv, firstNode, lastNode) {
            if (typeof renderMathInElement !== 'function') return;
            var pending = wrapperDiv.__mathPending ||
                (wrapperDiv.__mathPending = []);
            mathTextNodesInRange(firstNode, lastNode, function (tn) {
                var pieces = mathPieces(tn.nodeValue);
                for (var i = 0; i < pieces.length; i++)
                    if (pieces[i].type === 'math' && pending.indexOf(tn) === -1) {
                        pending.push(tn);
                        break;
                    }
            });
        }

        // Force/finish: convert the raw math pieces in this commit's
        // inserted nodes, in auto-render's structure.
        function finishMathInInserted(firstNode, lastNode) {
            if (typeof renderMathInElement !== 'function') return;
            mathTextNodesInRange(firstNode, lastNode, renderMathNodeAuto);
        }

        // Force/finish: convert every raw math piece earlier commits
        // recorded.  A recorded node may be detached (a later whole-segment
        // re-render): skip it; its replacement already ran its own
        // full-target auto-render (renderMathInDiv) and cleared the list.
        function convertPendingMathSites(wrapperDiv) {
            var pending = wrapperDiv.__mathPending;
            wrapperDiv.__mathPending = null;
            if (!pending) return;
            if (typeof renderMathInElement !== 'function') return;
            pending.forEach(function (tn) {
                if (tn.parentNode) renderMathNodeAuto(tn);
            });
        }

        function render(wasAtBottom) {
            let hasChanges = false;

            for (let i = 0; i < segments.length; i++) {
                const seg = segments[i];
                const total = seg.base.length + seg.tail.length;
                if (seg.wrapper) {
                    if (total !== seg.renderedLen) {
                        hasChanges = true;

                        const wrapperDiv = seg.wrapper;
                        // Streaming text/think segment in raw mode: the tail already
                        // holds the new content (onmessage appended it); commit
                        // whatever is now renderable.
                        if (wrapperDiv.hasAttribute('data-raw')) {
                            if (total > seg.renderedLen) {
                                appendRawText(wrapperDiv, i);
                            } else {
                                // Content shrank (undo/restore): materialize
                                // base + tail, full re-render, leave raw mode.
                                wrapperDiv.innerHTML = unescapeMth(segToHtml(seg));
                                wrapperDiv.removeAttribute('data-raw');
                                wrapperDiv.__openFenceCode = null;   // DOM replaced
                                wrapperDiv.__fencePending = null;
                                wrapperDiv.__fenceHeldLine = null;
                                wrapperDiv.__mathPending = null;
                                injectCopyButtons(wrapperDiv);
                                renderMathInDiv(wrapperDiv);
                            }
                            seg.renderedLen = total;
                        } else {
                            // Non-streaming segment changed -- full re-render.
                            // Preserve collapsed state of think blocks across re-renders.
                            var wasThinkCollapsed = wrapperDiv.getAttribute('data-think-collapsed') === '1';

                            // Before replacing innerHTML, check whether each <pre>
                            // inside this segment was scrolled to the bottom.  We'll
                            // restore that state after re-rendering so that streaming
                            // code blocks (e.g., exec_shell output) always stay at the
                            // bottom like a terminal, unless the user scrolled up.
                            const preWasAtBottom = [];
                            wrapperDiv.querySelectorAll('pre').forEach(function(pre) {
                                const nearBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 8;
                                preWasAtBottom.push(nearBottom);
                            });

                            wrapperDiv.innerHTML = unescapeMth(segToHtml(seg));
                            wrapperDiv.__openFenceCode = null;   // DOM replaced
                            wrapperDiv.__fencePending = null;
                            wrapperDiv.__fenceHeldLine = null;
                            wrapperDiv.__mathPending = null;
                            injectCopyButtons(wrapperDiv);
                            renderMathInDiv(wrapperDiv);

                            const pres = wrapperDiv.querySelectorAll('pre');
                            for (let p = 0; p < pres.length && p < preWasAtBottom.length; p++) {
                                if (preWasAtBottom[p]) {
                                    pres[p].scrollTop = pres[p].scrollHeight;
                                }
                            }

                            // Restore collapsed state of think blocks.
                            if (wasThinkCollapsed) collapseThinkBlock(wrapperDiv);

                            seg.renderedLen = total;
                        }
                    }
                } else {
                    // New segment -- create wrapper div.
                    // LLM text and think segments start in raw-text streaming mode
                    // so that incoming tokens are O(1) appends.  Progressive rendering
                    // converts completed paragraphs to markdown/KaTeX as they appear.
                    hasChanges = true;

                    const wrapperDiv = document.createElement('div');
                    wrapperDiv.setAttribute('data-seg', String(i));
                    seg._segAttr = i;

                    if (seg.type === SEG_LLM_TEXT || seg.type === SEG_THINK) {
                        wrapperDiv.setAttribute('data-raw', '1');
                        wrapperDiv.setAttribute('data-rendered-len', '0');
                        wrapperDiv.setAttribute('data-scan-hwm', '0');

                        if (seg.type === SEG_THINK) {
                            // Think block: create the collapsible structure immediately,
                            // but put raw text inside .think-body.
                            wrapperDiv.className = 'think-block';
                            var header = document.createElement('div');
                            header.className = 'think-header';
                            var arrow = document.createElement('span');
                            arrow.className = 'arrow';
                            arrow.innerHTML = '&#9660;';
                            header.appendChild(arrow);
                            header.appendChild(document.createTextNode(' Thinking'));
                            wrapperDiv.appendChild(header);

                            var body = document.createElement('div');
                            body.className = 'think-body';
                            wrapperDiv.appendChild(body);

                            // LIM_THINK_EXPAND=0: start think blocks collapsed
                            // (still expandable) rather than expanded while
                            // streaming.  The '1' state is what the re-render
                            // path preserves, so the collapse survives full
                            // re-renders too.
                            if (LIM_THINK_EXPAND === 0) collapseThinkBlock(wrapperDiv);
                        }
                        // for LLM text, .think-body for think blocks).
                        progressiveRender(wrapperDiv, i);
                        seg.renderedLen = seg.base.length + seg.tail.length;
                        // Attach only after the append: a progressiveRender
                        // throw leaves the wrapper detached and unattached,
                        // so the next frame retries the new-segment path.
                        outputDiv.appendChild(wrapperDiv);
                        seg.wrapper = wrapperDiv;
                    } else {
                        wrapperDiv.innerHTML = unescapeMth(segToHtml(seg));
                        outputDiv.appendChild(wrapperDiv);
                        seg.wrapper = wrapperDiv;
                        // renderedLen only once the render passes survive: a
                        // throw there leaves it unset, so the next frame's
                        // changed branch re-renders and retries them.
                        injectCopyButtons(wrapperDiv);
                        renderMathInDiv(wrapperDiv);
                        seg.renderedLen = total;
                    }
                }
            }

            // Auto-collapse think blocks when thinking is done.
            // When a non-THINK segment appears after THINK segments, the LLM has
            // finished reasoning -- render any remaining raw tails, then collapse.
            if (segments.length > 0 && segments[segments.length - 1].type !== SEG_THINK) {
                var autoCollapsed = false;
                for (let i = 0; i < segments.length; i++) {
                    const seg = segments[i];
                    if (seg.type !== SEG_THINK || !seg.wrapper) continue;
                    const block = seg.wrapper;
                    if (block.hasAttribute('data-raw')) {
                        renderRawTail(block, i);
                    }
                    if (!block.hasAttribute('data-think-collapsed')) {
                        collapseThinkBlock(block, 'auto');
                        autoCollapsed = true;
                    }
                }
                if (autoCollapsed) hasChanges = true;
            }

            // Defensive: wrappers are created 1:1 with segments and removed
            // with their segment (the coalesce merge), so this normally
            // never fires.  If it does, the removed child's segment keeps a
            // stale seg.wrapper pointing at the detached node and silently
            // renders into the void until the segment is discarded.
            while (outputDiv.children.length > segments.length) {
                outputDiv.removeChild(outputDiv.lastChild);
            }
            // Auto-scroll only when the user was near the bottom before the new
            // content was rendered.  This lets the user scroll back to read earlier
            // output without being forcibly pulled back to the bottom while
            // generation continues.
            if (hasChanges && wasAtBottom) {
                window.scrollTo(0, document.body.scrollHeight);
                userScrolledAway = false;
            } else if (hasChanges && !wasAtBottom) {
                // User scrolled up during generation -- remember this so we skip
                // the auto-scroll at turn end.
                userScrolledAway = true;
            }
        }

        /* ------------------------------------------------------------------ */
        /*  WebSocket connection                                              */
        /* ------------------------------------------------------------------ */

        // The /ws connection (set by connect()).
        var wsConn = null;

        function connect() {
            const pageHost = window.location.host;
            const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            if (!LIM_WS_TOKEN) {
                // Loaded without the #token= fragment: the server rejects the
                // /ws upgrade.  Point at the URL lim prints.
                setStatus('No connection token: load the URL lim printed (or lim.viewer_url in the LIM config dir)', 'disconnected');
                return;
            }
            let ws = new WebSocket(proto + '//' + pageHost + '/ws?token=' + encodeURIComponent(LIM_WS_TOKEN));
            wsConn = ws;
            // PCM frames arrive as ArrayBuffers (the default would be Blob,
            // which needs an async decode the onmessage handler avoids).
            ws.binaryType = 'arraybuffer';

            ws.onopen = () => {
                setStatus(speedInfo || 'Ready', 'connected');
                // Announce that this page answers display-sync requests
                // (lim's held tool calls, LIM_TTS_SYNC): a tab loaded before
                // they existed can never answer "S", so the server holds a
                // wait only while at least one connected page can.
                if (ws.readyState === 1) ws.send('Scap');
            };

            ws.onmessage = (event) => {
                try {
                let data = event.data;

                // A PCM frame (binary): byte 0x01 (PCM v1), a uint32-LE
                // sample rate, a reserved zero byte (keeps the payload on an
                // even offset -- an Int16Array view), int16-LE mono samples.
                // It pairs with the SEG_AUDIO_PARA segment that follows it on
                // the wire (WebSocket order is the pairing's contract).
                if (typeof data !== 'string') {
                    if (data.byteLength >= 6 && new Uint8Array(data, 0, 1)[0] === 1) {
                        const sr = new DataView(data).getUint32(1, true);
                        const pcm = new Int16Array(data, 6, Math.floor((data.byteLength - 6) / 2));
                        const ctx = ensureAudioCtx();
                        let buffer = null;
                        if (ctx) {
                            buffer = ctx.createBuffer(1, pcm.length, sr);
                            const ch = buffer.getChannelData(0);
                            for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
                        }
                        pendingAudioPcm = buffer;
                    }
                    return;
                }

                // Reload command (SOH control char 0x01): wipes the transcript
                // (segments + DOM) but does NOT discard the rest of the frame
                // (the replay that follows the reload on /load).  Strip the
                // marker and continue parsing.  Fired only by the replay path;
                // /clear never reloads the browser.  The old session's audio
                // queue is dropped with the transcript (the audioTurnCount
                // survives: the server counts SEG_TURN_ENDs, not reloads).
                if (data.includes('\x01')) {
                    segments = [];
                    outputDiv.innerHTML = '';
                    userScrolledAway = false;
                    audioFlush();
                    data = data.replace(/\x01/g, '');
                    if (data.length === 0) return;
                }

                let lastIdx = 0;
                // The pending segment type, scoped to this message: content
                // that follows a prefix (up to the next prefix or the end of
                // the message) is attached with that prefix's type.  Segments
                // are created lazily by attachPayload, so a bare prefix at the
                // end of the message creates no empty segment (empty segments
                // would be destroyed and recreated on every chunk -- the root
                // cause of the post-generation CPU spike).  Untagged text at
                // a message start (no pending type) is appended to the last
                // segment, or treated as LLM text when there is none.
                let pendingType = null;
                // Flag: set when SEG_TURN_END (\x07) is seen in this frame.
                // Survives subsequent prefix overwrites so we can act on it after coalescing.
                let turnEnded = false;

                for (let i = 0; i < data.length; i++) {
                    const ch = data[i];
                    if (ch === SEG_LLM_TEXT || ch === SEG_TOOL_LABEL || ch === SEG_HTML || ch === SEG_SPEED || ch === SEG_THINK || ch === SEG_TURN_END || ch === SEG_AUDIO || ch === SEG_AUDIO_STATE || ch === SEG_AUDIO_PARA) {
                        // Append any text between the last prefix and this one to the
                        // segment that was opened by the last prefix.  When multiple
                        // prefixes arrive in a single WebSocket frame (e.g., three
                        // stream_html() calls read together), the content of each
                        // segment sits between its own prefix and the next prefix.
                        // A SEG_AUDIO_PARA run goes to the playback queue instead
                        // (displayed in step with its own audio, not now).
                        if (i > lastIdx) {
                            const chunk = escapeMth(data.substring(lastIdx, i));
                            if (pendingType === SEG_AUDIO_PARA) queueAudioPara(chunk);
                            else attachPayload(pendingType, chunk);
                            pendingType = null;
                        }
                        // Remember this prefix; create the segment lazily when content arrives.
                        // Control signals set their flag/state and are never used as
                        // pendingType (so subsequent prefixes in the same frame still
                        // work normally).
                        if (ch === SEG_TURN_END) {
                            turnEnded = true;
                            onBrowserTurnEnd();
                        } else if (ch === SEG_AUDIO) {
                            // A speech queue command (payload on/off/pause/
                            // resume/flush), consumed inline: a control
                            // signal, never a segment.
                            const m = /^[a-z]+/.exec(data.substring(i + 1));
                            if (m) onBrowserAudioControl(m[0]);
                            i += (m ? m[0].length : 0);
                            pendingType = null;
                        } else if (ch === SEG_AUDIO_STATE) {
                            // Payload (n = the server's SEG_TURN_ENDs
                            // already broadcast), consumed inline: a
                            // control signal (the speaker icon), never a
                            // segment.  The connect replay -- marked by a
                            // leading space, which only it carries --
                            // re-syncs the uplink counter: a tab that
                            // outlived a server restart (or joined late)
                            // starts at zero and its "D<n>" would never
                            // match the server's pending wait.  The
                            // marker makes the replay authoritative
                            // regardless of arrival order (a toggle
                            // broadcast can beat it to the wire; its
                            // count, though current, is the wrong base
                            // while a turn end is still held in the
                            // server's hold and the tab would count it
                            // again when it is broadcast).
                            const replay = (data[i + 1] === ' ');
                            const p = (replay) ? i + 2 : i + 1;
                            audioState = (data.startsWith('on', p)) ? 'on' : 'off';
                            // lim has spoken: the broadcast is authoritative,
                            // so the icon's pending ask is cleared.
                            audioRequested = null;
                            let sp = data.indexOf(' ', p);
                            let end = (sp >= 0) ? sp : p + ((audioState === 'on') ? 2 : 3);
                            if (sp >= 0) {
                                let d = sp + 1;
                                while (d < data.length &&
                                       data[d] >= '0' && data[d] <= '9') d++;
                                if (replay && !audioStateSynced && d > sp + 1) {
                                    audioTurnCount =
                                        parseInt(data.substring(sp + 1, d), 10);
                                }
                                end = d - 1;
                            }
                            if (replay) audioStateSynced = true;
                            i = end;
                            pendingType = null;
                            if (audioState === 'on' && !audioHintShown) {
                                ensureAudioCtx();
                                if (audioCtx && audioCtx.state !== 'running') {
                                    // Autoplay policy: the context starts
                                    // suspended and needs one user gesture.
                                    // The one-time hint points at it (a
                                    // later speed frame or the unlock
                                    // itself clears the bar).
                                    audioHintShown = true;
                                    setStatus('Click the page once to enable audio', 'connected');
                                }
                            }
                            applyAudioIcon();
                            if (audioState === 'on') pumpAudio();
                        } else {
                            pendingType = ch;
                        }
                        lastIdx = i + 1;
                    }
                }

                if (lastIdx < data.length) {
                    const chunk = escapeMth(data.substring(lastIdx));
                    if (pendingType === SEG_AUDIO_PARA) queueAudioPara(chunk);
                    else attachPayload(pendingType, chunk);
                }
                coalesceSegments();

                // Extract speed/context diagnostics and update the status bar, then
                // remove speed segments BEFORE any index-dependent logic (render,
                // finishAllRawSegments) so the array is in its final layout when
                // render() walks it.  The coalesce merge and this filter both
                // shift the index of the segments after the splice point, so
                // re-point the wrappers' data-seg attributes afterwards.
                for (const seg of segments) {
                    if (seg.type === SEG_SPEED && seg.content.length > 0) {
                        speedInfo = seg.content;
                        setStatus(speedInfo, 'connected');
                    }
                }
                segments = segments.filter(seg => seg.type !== SEG_SPEED);
                resyncSegAttrs();

                // Capture scroll state once, before any DOM mutations (think-block
                // collapse can shrink the page and make wasAtBottom true even when
                // the user intentionally scrolled away).
                const margin = 120;
                const wasAtBottom = (window.innerHeight + window.scrollY) >= (document.body.offsetHeight - margin);

                render(wasAtBottom);
                if (turnEnded) {
                    finishAllRawSegments();

                    // Scroll to bottom at end of turn unless the user manually
                    // scrolled away during generation.  This must happen AFTER
                    // both render() and finishAllRawSegments() so the page height
                    // includes all newly rendered content.
                    if (!userScrolledAway) {
                        window.scrollTo(0, document.body.scrollHeight);
                    }
                    userScrolledAway = false;
                }
                } catch(e) {
                    console.error('[ws] ERROR in onmessage handler:', e);
                    console.trace('[ws] Stack trace:');
                }
            };

            ws.onclose = () => {
                setStatus('Disconnected', 'disconnected');
                // Server state is unknown while the socket is down, and the
                // flush below stops playback here: show the muted glyph
                // rather than a live speaker that cannot sound.  A reload
                // picks up the authoritative state from the connect replay.
                audioState = 'off';
                audioRequested = null;  // nothing can be in flight from here
                applyAudioIcon();
                // No auto-reconnect: the socket is gone and the pending
                // queue can never report (the server's fail-open resolves
                // the prompt), so stop the in-flight audio.
                audioFlush();
            };
        }

        /* ------------------------------------------------------------------ */
        /*  Export session as standalone HTML                                  */
        /* ------------------------------------------------------------------ */

        // Finish rendering raw segments within a given container element.
        // Like finishAllRawSegments() but operates on an arbitrary parent
        // (e.g., a DOM clone) rather than the live outputDiv.
        function finishRawSegmentsInElement(container) {
            // The clone's children are the live wrappers, one per segment in
            // order (the trim invariant), so zip by position.  The unrendered
            // part of each segment is exactly its tail (the committed base is
            // what the wrapper already shows).
            var children = container.children;
            for (var i = 0; i < segments.length && i < children.length; i++) {
                var seg = segments[i];
                var wrapperDiv = children[i];
                if (!wrapperDiv.hasAttribute('data-raw')) continue;
                var tail = seg.tail;
                if (tail.length === 0) { wrapperDiv.removeAttribute('data-raw'); continue; }
                var html = rawTextToHtml(tail, seg.type, wrapperDiv);
                var target = (seg.type === SEG_THINK) ?
                    wrapperDiv.querySelector('.think-body') : wrapperDiv;
                if (target) target.innerHTML += html;
                wrapperDiv.removeAttribute('data-raw');
            }
            container.querySelectorAll('.think-block').forEach(function (block) {
                if (!block.hasAttribute('data-think-collapsed')) {
                    collapseThinkBlock(block, 'auto');
                }
            });
        }

        // Compute a CSP sha256 hash (base64) of the given inline script text.
        // Returns null when WebCrypto is unavailable (non-secure context).
        async function cspSha256(text) {
            try {
                var buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
                var bytes = new Uint8Array(buf);
                var bin = '';
                for (var i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
                return 'sha256-' + btoa(bin);
            } catch (e) {
                return null;
            }
        }

        // Defense in depth for the exported document: the export's CSP
        // (hash-only script-src, no 'unsafe-inline') is the primary boundary,
        // but scrub the serialized body anyway so the file carries no
        // executable content even if a downstream tool strips the meta CSP.
        // Runs on the DOM clone, so it also catches payloads the renderer's
        // scrubDangerousHtml never sees -- that scrub runs before code
        // regions are restored in convertTextToHtml, so a <script> element
        // or on* handler quoted inside a code fence reaches the live DOM
        // inert (blocked by its CSP) and would otherwise be serialized into
        // the export verbatim.  Removes: <script> elements, inline on* event
        // handlers, srcdoc, and executable URL schemes (javascript:,
        // vbscript:, data: except on <img src>, protocol-relative //) from
        // href/src/xlink:href and object/embed data.
        function scrubExportClone(clone) {
            clone.querySelectorAll('script').forEach(function(s) { s.remove(); });
            clone.querySelectorAll('*').forEach(function(el) {
                var tag = el.tagName.toLowerCase();
                for (var i = el.attributes.length - 1; i >= 0; i--) {
                    var attr = el.attributes[i];
                    var name = attr.name.toLowerCase();
                    if ((name.indexOf('on') === 0 && name.length > 2) || name === 'srcdoc') {
                        el.removeAttribute(attr.name);
                    } else if (name === 'href' || name === 'src' || name === 'xlink:href' ||
                               (name === 'data' && (tag === 'object' || tag === 'embed'))) {
                        var val = attr.value.replace(/[\u0000-\u001F\u007F]+/g, '');
                        var isImgSrc = name === 'src' && tag === 'img';
                        if (/^(javascript|vbscript):/i.test(val) ||
                            (!isImgSrc && /^data:/i.test(val)) ||
                            val.indexOf('//') === 0) {
                            el.removeAttribute(attr.name);
                        }
                    }
                }
            });
        }

        async function exportHtml() {
            var now = new Date();
            var ts = now.getFullYear() + '-' +
                String(now.getMonth() + 1).padStart(2, '0') + '-' +
                String(now.getDate()).padStart(2, '0') + '_' +
                String(now.getHours()).padStart(2, '0') + '-' +
                String(now.getMinutes()).padStart(2, '0') + '-' +
                String(now.getSeconds()).padStart(2, '0');
            var filename = 'lim_export_' + ts + '.html';

            // Finish rendering any remaining raw segments (including active think blocks)
            // into a DOM clone so the export is complete without mutating the live session.
            var outputDiv = document.getElementById('output');
            var clone = outputDiv.cloneNode(true);
            finishRawSegmentsInElement(clone);
            scrubExportClone(clone);

            var bodyContent = clone.innerHTML;

            var cssText = '';
            document.querySelectorAll('style').forEach(function(s) {
                cssText += s.textContent + '\n';
            });

            // Inline KaTeX CSS with embedded fonts so exports render math correctly offline.
            try {
                var katexCss = await fetch('libs/katex-standalone.css').then(function(r) { return r.text(); });
                cssText += katexCss + '\n';
            } catch(e) {
                // Fallback: no KaTeX CSS, math may look unstyled.
            }

            // Minimal inline script to keep think-block toggling and copy buttons working
            // in the exported file without needing the full viewer JS or WebSocket connection.
            // (The export's CSP blocks remote images (issue 10) and -- by hashing this
            // script instead of granting 'unsafe-inline' -- any script or inline handler
            // in the serialized body; the live viewer's delegated think-header listener
            // is not serialized, so the headers are wired here.)
            // exportScriptText is the exact source between the <script> tags; the CSP
            // hash below is computed over these bytes, so keep it in one place.  It
            // contains no HTML entities, so file bytes equal parsed text.
            var exportScriptText = '\n' +
                'function toggleThinkBlock(headerEl){var b=headerEl.nextElementSibling;var bl=headerEl.parentElement;var c=b.classList.toggle("hidden");headerEl.classList.toggle("collapsed",c);bl.setAttribute("data-think-collapsed",c?"1":"0")}\n' +
                'document.querySelectorAll(".think-header").forEach(function(h){h.addEventListener("click",function(){toggleThinkBlock(h)})});\n' +
                'document.querySelectorAll(".copy-btn").forEach(function(btn){btn.addEventListener("click",function(){var code=btn.parentElement.querySelector("code");if(navigator.clipboard){navigator.clipboard.writeText(code.textContent).then(function(){btn.textContent="Copied!";setTimeout(function(){btn.textContent="Copy"},1500)})}})});\n';
            // Hash-only script-src: per the CSP spec, 'unsafe-inline' also permits
            // inline event handlers and javascript: URLs -- exactly the payloads
            // scrubExportClone removes -- so it must not appear in the export.
            // The one legitimate script is allowed by its SHA-256 hash.  When
            // WebCrypto is unavailable (non-secure context -- the loopback/tunnel
            // setups are secure, so this is a rare fallback), the script is
            // dropped and script-src is 'none': the export stays safe, think-block
            // toggling and copy buttons simply stop working.
            var scriptSrc = "script-src 'none'";
            var exportScript = '';
            var scriptHash = await cspSha256(exportScriptText);
            if (scriptHash) {
                scriptSrc = "script-src '" + scriptHash + "'";
                exportScript = '<script>' + exportScriptText + '<' + '/script>';
            }

            // Build a standalone HTML document.  KaTeX CSS (with fonts embedded as
            // data URIs) is inlined above so that pre-rendered KaTeX spans display
            // correctly in the exported file -- no CDN or external font files needed.
            var html = '<!DOCTYPE html>\n' +
                '<html lang="en">\n<head>\n' +
                '  <meta charset="UTF-8">\n' +
                '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n' +
                "  <meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'self'; " + scriptSrc + "; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:;\">\n" +
                '  <title>LIM Session Export</title>\n' +
                '  <style>\n' + cssText + '\n  </style>\n' +
                '</head>\n<body>\n' +
                bodyContent + '\n' +
                exportScript + '\n' +
                '<hr style="border-color:#555;margin-top:30px;">\n' +
                '<p style="color:#888;font-size:0.75em;text-align:center;">Exported from LIM on ' + now.toISOString() + '</p>\n' +
                '</body>\n</html>';

            var blob = new Blob([html], { type: 'text/html' });
            var url = URL.createObjectURL(blob);
            var a = document.createElement('a');
            a.href = url;
            a.download = filename;
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }



        // LIM_INLINE_LATEX_ENABLED: overridden by limServer.py (via LIM_INLINE_LATEX env var).
        // 1 = default: inline $...$ renders when the candidate doesn't abut
        // whitespace (which leaves adjacent-env-var pairings like "$HOME $PATH"
        // literal), contains no backticks, and parses as math; 0 = never render
        // inline $...$.  Code regions are never treated as math in either mode.
        var LIM_INLINE_LATEX_ENABLED = 1;

        // LIM_THINK_EXPAND: overridden by limServer.py (from
        // lim.viewer_config, written by lim).  1 = default: think blocks
        // render expanded while streaming and auto-collapse once thinking
        // is done.  0 = render think blocks collapsed from the start (still
        // expandable).
        var LIM_THINK_EXPAND = 1;

        // LIM_WS_TOKEN: read from the page URL's fragment (#token=...).
        // The browser never sends fragments to the server, so the token is
        // known only to this page.  lim prints this URL; the server also
        // stores it in lim.viewer_url (mode 0640).  Required for the /ws
        // upgrade so other local users cannot read the stream (issue 8).
        var LIM_WS_TOKEN = (function () {
            var m = /[#&]token=([^&]+)/.exec(window.location.hash);
            return m ? m[1] : "";
        })();

        // Wire the export button now that the page's script-src no longer
        // permits inline onclick="..." handlers.  The button is in the DOM
        // above this (end-of-body) script, so it is available synchronously.
        var exportBtn = document.querySelector('.export-btn');
        if (exportBtn) exportBtn.addEventListener('click', exportHtml);

        // Think-block headers use one delegated click handler (both the
        // streaming and full-re-render paths create them), replacing the old
        // inline onclick="toggleThinkBlock(this)" that script-src 'self'
        // blocks.  All think-headers are descendants of outputDiv.
        outputDiv.addEventListener('click', function(e) {
            var h = e.target.closest('.think-header');
            if (h) toggleThinkBlock(h);
        });

        connect();
