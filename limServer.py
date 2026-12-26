#!/usr/bin/env python3
import asyncio
import os
import re
import secrets
import socket
from pathlib import Path
from aiohttp import web

# Kill ONNX Runtime's vendor telemetry before onnxruntime is imported
# (kokoro-onnx's lazy TTS load imports it on the first /audio on; the
# flag must be in the environment by then, and import-time telemetry
# init is what emits the "Failed to persist telemetry device ID"
# warning).  setdefault so an explicit user choice always wins.
os.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')

# The FIFO and inter-process marker files live in LIM_CONFIG_DIR
# (user-owned, under the user's home) so other local users cannot
# pre-create them (issue 8).
LIM_CONFIG_DIR = os.environ.get('LIM_CONFIG_DIR',
                                os.path.join(os.environ.get('HOME', '/tmp'), '.config', 'lim'))
os.makedirs(LIM_CONFIG_DIR, exist_ok=True)

FIFO_PATH = os.path.join(LIM_CONFIG_DIR, "lim.fifo")

# The server -> lim event FIFO: one byte written when the browser reports
# a turn's last paragraph displayed (or a fail-open resolves the wait;
# see _turn_displayed_notify), or when everything released so far has
# reached its page for a tool call waiting on the speech (LIM_TTS_SYNC;
# see _sync_request).  lim blocks on a read of it to defer the >>> prompt
# (no polling).  Only used while audio is on (lim sends the request only
# then).
EVENTS_PATH = os.path.join(LIM_CONFIG_DIR, "lim.events")

# The browser -> lim command FIFO: the viewer's audio requests, relayed
# verbatim to lim (one byte per request, the state absolute -- see
# _write_audio_request).  The server never applies a request itself: lim
# owns the audio state and the /audio semantics, so a click has to come
# back around through it to do exactly what /audio on|off does.
CMDS_PATH = os.path.join(LIM_CONFIG_DIR, "lim.cmds")

# Configurable port via environment variable (default: 8765)
LIM_PORT = int(os.environ.get('LIM_PORT', '8765'))

# Viewer-facing settings (LIM_INLINE_LATEX and LIM_THINK_EXPAND, the raw lim
# values), written by lim at session start to
# LIM_CONFIG_DIR/lim.viewer_config -- the single source of truth.  The server
# is persistent, so it must NOT read these from its own environment: the
# server's env is fixed at its (first) startup and goes stale when a later lim
# launches with different values (the bug the config file fixes).  lim, fresh
# from the shell every launch, rewrites the file; the server re-reads it on
# every page/JS load, so a browser reload picks up the current values without
# a server restart.  Defaults below apply only when the file is absent (a
# standalone server with no lim session yet).
VIEWER_CONFIG_PATH = os.path.join(LIM_CONFIG_DIR, "lim.viewer_config")

def read_viewer_config():
    cfg = {'LIM_INLINE_LATEX': '1', 'LIM_THINK_EXPAND': '1'}
    try:
        with open(VIEWER_CONFIG_PATH, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, _, val = line.partition('=')
                cfg[key.strip()] = val.strip()
    except OSError:
        pass  # file absent/unreadable -> defaults
    # Normalize each value to a literal '0'/'1': safe to splice into
    # viewer.js (it can never be anything else, so no script can be injected
    # through it).  Shared by serve_viewer (HTML) and serve_viewer_js (JS) so
    # the two always agree.
    return {k: ('0' if v == '0' else '1') for k, v in cfg.items()}

# Random token: delivered in the page URL's fragment (#token=...), which the
# browser never sends to the server, and required for the /ws upgrade.  It is
# written to LIM_CONFIG_DIR/lim.viewer_url (mode 0640, readable only by lim
# and the sharing user); lim reads it to print the URL and the VS Code
# extension reads it to open the page.  The served page and JS stay token-free,
# so other local users cannot obtain it and cannot connect to /ws (issue 8).
WS_TOKEN = secrets.token_hex(16)
VIEWER_URL_PATH = os.path.join(LIM_CONFIG_DIR, "lim.viewer_url")

def allowed_ws_origins():
    """Origins the viewer page itself can have when it connects to /ws:
    the loopback names and this machine's own name, all on LIM_PORT, plus
    the origin of LIM_VIEWER_URL when set (a custom tunnel local port
    changes the page's origin; lim and the server read the same env var).
    viewer.html is served by this server and connects back to the same
    host (window.location.host), so no other origin is legitimate.
    WebSockets are not covered by CORS, so without this check JavaScript
    on any website the user has open could subscribe to the stream
    through an SSH tunnel."""
    hosts = {'localhost', '127.0.0.1'}
    try:
        name = socket.gethostname()
        hosts.add(name)
        hosts.add(name.split('.')[0])
    except OSError:
        pass
    origins = {'http://' + h + ':' + str(LIM_PORT) for h in hosts}
    m = re.match(r'https?://[^/]+', os.environ.get('LIM_VIEWER_URL', ''))
    if m:
        origins.add(m.group(0))
    return origins

# ---------------------------------------------------------------------------
# Wire format: segment prefixes (mirror output.cc)
# ---------------------------------------------------------------------------
# The FIFO carries one or more segments per write: a one-byte prefix
# followed by content.  Small writes (controls, short segments) are atomic
# at the pipe level, but a large LLM-text write can still be split across
# FIFO reads -- the consumer below carries the pending segment type across
# queue items for exactly that reason.  \x01 (reload), \x07 (turn end)
# and \x09 (turn-displayed request) are bare control signals without
# content.  SEG_AUDIO is a command from lim (payload on/off -- the
# in-session /audio toggle, plus the off that lim asserts at session
# start and clean exit; pause/resume -- the interrupted-turn temporary
# mute and its /continue re-open; flush -- the /clear drain, which
# releases the browser's queue and the unspoken hold as plain text
# but leaves the gate open), handled by the consumer.
# The server -> browser side carries the display segments, the speaker-
# icon state (SEG_AUDIO_STATE, payload "on"/"off" plus a SEG_TURN_END
# count; the connect replay's payload carries a leading space marking
# it authoritative -- that count re-syncs a (re)connecting tab's uplink
# counter, see _state_payload), the speech queue commands (SEG_AUDIO
# payload pause/resume/off/flush -- the browser's playback queue mirrors
# the server's gate, see the TTS note), SEG_AUDIO_PARA (a spoken
# paragraph's text, paired with the binary PCM frame that precedes it on
# the wire -- the browser plays the frame and paces its display to the
# playback), and binary PCM frames (byte 0x01, a uint32-LE sample rate, a
# reserved zero byte -- the payload offset must be even for the browser's
# Int16Array view -- then int16-LE mono samples; the browser's Web Audio
# plays them, the server does no playback of its own).  The browser ->
# server uplink is two text message types: "D<n>" (the n-th turn's last
# paragraph has reached the page -- at the browser's playback pace, not
# the wire's; see _turn_displayed_notify) and "S" (everything released so
# far has reached the page -- the answer to a tool call's display-sync
# request; see _sync_request).
SEG_RELOAD     = '\x01'
SEG_LLM_TEXT   = '\x02'
SEG_TOOL_LABEL = '\x03'
SEG_HTML       = '\x04'
SEG_SPEED      = '\x05'
SEG_THINK      = '\x06'
SEG_TURN_END   = '\x07'
SEG_AUDIO      = '\x08'
SEG_NOTIFY     = '\x09'
# The speaker-icon state, server -> browser ONLY (payload "on"/"off"): a
# control byte LLM text effectively never contains (a newline could, so
# \x0a is out).  Never in the lim -> server FIFO, so it is NOT in
# SEG_PREFIXES (the consumer would split LLM text on every newline).
SEG_AUDIO_STATE = '\x13'
# A spoken paragraph, server -> browser ONLY (payload: the paragraph
# text, SEG_LLM_TEXT's stream encoding).  It pairs with the binary PCM
# frame that precedes it on the wire (absent when nothing could be
# synthesized -- the browser then displays it without audio).  Like
# SEG_AUDIO_STATE it never rides the lim -> server FIFO, so it is NOT in
# SEG_PREFIXES (the consumer would split LLM text on it).
SEG_AUDIO_PARA  = '\x14'
# Browser -> lim audio requests, one byte each on lim.cmds.  The state is
# absolute (never a flip), so a repeat click or a second tab cannot leave
# lim and the viewer disagreeing about what was asked for.  Must match
# SEG_AUDIO_CMD_ON/OFF in output.cc.
CMD_AUDIO_ON  = '\x15'
CMD_AUDIO_OFF = '\x16'
SEG_PREFIXES = (SEG_RELOAD, SEG_LLM_TEXT, SEG_TOOL_LABEL, SEG_HTML,
                SEG_SPEED, SEG_THINK, SEG_TURN_END, SEG_AUDIO, SEG_NOTIFY)
# An internal hold item, never on the wire: lim's mid-turn display-sync
# request (LIM_TTS_SYNC -- the SEG_AUDIO 'sync' control).  It is queued in
# the hold in FIFO order so the open paragraph ahead of it is released as a
# final paragraph first, and the wait arms only once every preceding
# paragraph has been sent.
HOLD_SYNC = 'sync'

# ---------------------------------------------------------------------------
# Spoken audio: server-side TTS, client-side playback and pacing
# ---------------------------------------------------------------------------
# The FIFO carries the LLM output as SEG_* segments, and this server's
# consumer HOLDS every segment in arrival order (_hold) and RELEASES them
# in order: non-LLM segments verbatim when reached, SEG_LLM_TEXT
# paragraph-by-paragraph -- split at the blank line, the unit the
# viewer's progressive renderer commits.  Each released paragraph is
# synthesized (clean_for_speech -- the server mirror of the viewer's
# textForSpeech, plus voice.py's REPLACE_MAP -- then Kokoro with lim's
# voice, af_bella, speed 1.2, en-us) and handed to the browser as a
# pair: a binary PCM frame (int16-LE mono) followed by a SEG_AUDIO_PARA
# segment carrying the paragraph text.  Synthesis stays on the server
# (the slow part); the server never plays anything -- the browser's Web
# Audio does.
#
# Playback and display pacing move to the browser with the audio: the
# viewer (viewer.js) enqueues each (text, PCM) pair and, with Web
# Audio's sample-accurate scheduling, displays each paragraph just
# before its own audio starts, a fixed gap (AUDIO_MIN_GAP) between
# paragraphs.  The browser owns the playback clock, so display and audio
# cannot drift -- and with it the server-side pacing is gone: no
# predicted playback end, no sounddevice, no dead-device failure class
# (a dead or locked browser audio device fails open in the viewer --
# text released, audio dropped -- with no round-trip).  The server's
# drain runs at synthesis speed, so by the time a turn ends the browser
# usually holds the whole turn's audio and plays it out alone.
#
# Fail open (hard constraint): the gate (_audio_on and _tts is not
# None) is re-checked at every LLM segment; while it is closed the whole
# hold is released immediately, verbatim, unspoken -- on /audio off, or
# when the TTS model will not load.  Unspoken text must never be
# withheld.  A punctuation-only or all-code paragraph cleans to nothing,
# and a paragraph whose pieces all fail synthesis goes out as
# SEG_AUDIO_PARA without a PCM frame -- the browser displays it without
# audio (a zero-phoneme piece crashes kokoro_onnx; one bad piece's
# synthesis failure is skipped, not fatal).  The only text that can sit
# in the hold is an open paragraph of a still-streaming run: once the
# run closes (a later segment -- turn end, a tool call -- follows) its
# remainder is the final paragraph, sent like any other.
#
# A control write can sit in the FIFO queue behind the LLM backlog (the
# LLM outruns the speech), so the release loop scans the queue at every
# paragraph boundary (_pending_signal) and applies the first pending
# control at the boundary, not after the whole backlog: 'off' (lim's
# clean exit sends the same off) closes the gate, tells the browser to
# flush its queue (the queued audio is released as plain text, sent
# BEFORE the hold's verbatim release -- the queue content precedes the
# hold's), and releases the rest verbatim, unspoken; 'pause' (lim's
# interrupted-turn temporary mute) closes the gate, keeps the hold for
# the resume, and tells the browser to stop and hold its queue (a
# 'resume' -- a /continue -- reopens both, the held audio re-spoken from
# its paragraph before the new text); 'turn' (an LLM-text prefix after a
# SEG_TURN_END -- the user typed a new prompt) or 'reload' (a SEG_RELOAD
# -- /load rebuild) preempts the speech: the browser's queue is flushed
# to plain text, the old turn's hold remainder is released verbatim, and
# the new turn is sent as soon as it arrives -- a prompt never waits for
# the previous turn's audio and the conversation stays in sync.
#
# The >>> prompt deferral (lim's SEG_TURN_NOTIFY, the lim.events reply)
# follows the browser's playback pace, not the wire's: the viewer sends
# "D<n>" (n = the SEG_TURN_ENDs it has seen -- the server counts the
# same way, so the counts agree) when the n-th turn's last paragraph
# reaches its page, and the server writes the reply byte on that uplink,
# with fail-opens for a closed gate, a missing browser, and a browser
# that leaves (see _turn_displayed_notify / _on_browser_displayed).
# The turn end + notify themselves are processed as soon as dequeued:
# the release drain stops on a queued SEG_NOTIFY (the 'end' of
# _pending_signal), so the 120 s backstop arms without waiting for the
# unspoken remainder's synthesis -- the prompt always returns on its
# own (lim mirrors the bound locally; see wait_prompt_ready).
#
# The tool-call sync (LIM_TTS_SYNC, default on) is the same handshake at a
# sync point instead of a turn end: lim's SEG_AUDIO 'sync' control is queued in
# the hold behind whatever it still holds (the open paragraph goes out as a
# final paragraph), then the browsers are asked and the "S" uplink resolves
# lim's wait once everything released so far has reached the page -- the
# spoken preamble finishes before the tool runs (see _sync_request).  With
# the default LIM_TTS_SYNC=0 the thinking and the tools keep running while
# the audio plays.
#
# Audio is per-session: lim asserts off at session start (a fresh
# process silences a server left on by a crashed predecessor) and on
# clean exit, and /audio on is the in-session opt-in.  A server restart
# (reboot, /reset) starts fresh with audio off.  The Kokoro model
# (kokoro_onnx) loads lazily on the first /audio on (a couple of
# seconds; the TTS dependency is not required at all when audio is never
# used).  The browser sends nothing but the "D<n>" display replies (the
# old render-chunk uplink stays gone), does no TTS of its own, and
# unlocks its AudioContext on a user gesture (a browser autoplay policy,
# not a LIM one): until then the viewer fails open to text, as with a
# closed gate.  No console status lines: the icon in the browser's
# status bar carries the state.
TTS_MODEL_PATH = os.environ.get('LIM_TTS_MODEL',
                                os.path.join(os.environ.get('HOME', '/tmp'), 'kokoro-v1.0.onnx'))
TTS_VOICES_PATH = os.environ.get('LIM_TTS_VOICES',
                                 os.path.join(os.environ.get('HOME', '/tmp'), 'voices-v1.0.bin'))
TTS_VOICE = os.environ.get('LIM_VOICE', 'af_bella')  # fallback; refreshed per /audio on
TTS_SPEED = 1.2       # voice.py: kokoro.create(..., speed=1.2, lang="en-us")
TTS_LANG = 'en-us'    # voice.py


def _tts_voice():
    """The voice the current lim session selected.  The server is
    persistent and its own env is stale, so lim writes LIM_VOICE into
    lim.viewer_config at startup (the same channel as LIM_INLINE_LATEX);
    read here verbatim -- NOT via read_viewer_config, whose 0/1
    normalization is the JS-splice contract for boolean flags, not a
    voice name.  Falls back to the server's env, then the default."""
    try:
        with open(VIEWER_CONFIG_PATH, 'r') as f:
            for line in f:
                if line.startswith('LIM_VOICE='):
                    v = line.partition('=')[2].strip()
                    if v:
                        return v
    except OSError:
        pass
    return os.environ.get('LIM_VOICE', 'af_bella')
# The paragraph (the blank-line unit the viewer's progressive renderer
# commits) is still the release unit: typical paragraphs are a single
# Kokoro synthesis, so the inter-paragraph pause lands where the
# reader's eye also pauses.  A paragraph is cut into word-boundary
# pieces of at most TTS_MAX_CHARS only when oversized: it bounds one
# synthesis's latency for monster paragraphs.  The pieces are
# concatenated into one PCM frame -- the cut point is a word boundary
# and Kokoro's trimmed output carries its own trailing silence.
TTS_MAX_CHARS = int(os.environ.get('LIM_TTS_MAX_CHARS', '1000'))

# voice.py's pronunciation map, applied to the held paragraph text
# (clean_for_speech).
REPLACE_MAP = {
    "...": "; ",
    " - ": ", ",
    "~": ", ",
    "*": ", ",
    "Hmm": "Well",
    "Hmmm": "Well",
    "hmm": "Well",
    "hmmm": "Well",
    "Mmm": "Yum",
    "Mmmm": "Yum",
}


# The think-tag literals, assembled from pieces so this file never embeds
# the raw tag sequences (edit tooling treats them as reserved tokens and
# strips them from file content).
_THINK_OPEN = '<' + 'think' + '>'
_THINK_CLOSE = '<' + '/' + 'think' + '>'
_THINK_RE = re.compile(re.escape(_THINK_OPEN) + '.*?' + re.escape(_THINK_CLOSE), re.DOTALL)


def clean_for_speech(text: str) -> str:
    """Make held LLM text speakable: the Python mirror of the viewer's
    textForSpeech (viewer.js -- keep the two in step) applied to the raw
    sentinel-bearing stream text, plus voice.py's pronunciation map.
    In order: drop think blocks (defensive -- lim routes think content
    to the SEG_THINK stream); strip fenced code, keep inline-code
    content; drop the math $ delimiters and keep the content (so $N$
    and $$...$$ are spoken as written); strip the stream's escape
    sentinels; reduce links to their label; unescape &amp;; strip the
    markdown markers; apply REPLACE_MAP; collapse whitespace.  Returns
    '' when the text is all code/sentinels (not speakable)."""
    text = _THINK_RE.sub('', text)
    text = re.sub(r'```[\s\S]*?(?:```|$)', ' ', text)            # fenced code
    text = re.sub(r'`([^`\n]*)`', r'\1', text)                   # inline code: keep content
    text = re.sub(r'\$\$([\s\S]*?)(?:\$\$|$)', r'\1', text)      # display math: drop the $ delimiters, keep the content
    text = re.sub(r'\$([^$\n]+)\$', r'\1', text)                 # inline math: drop the $ delimiters, keep the content
    text = re.sub(r'%\\?(?:lt|gt|mth_\d+|codeB?_\d+)%', ' ', text)  # stream sentinels
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)         # links -> label
    text = text.replace('&amp;', '&')
    text = re.sub(r'[*_#>|~]+', ' ', text)                       # emphasis, headers, lists
    for old, new in REPLACE_MAP.items():
        text = text.replace(old, new)
    return re.sub(r'\s+', ' ', text).strip()


# --- TTS engine state ---
# The consumer is the single event-loop task that reads the FIFO, holds
# the segments, and releases + synthesizes them, so everything here is
# serialized by the loop (at most one Kokoro run in flight at a moment).
_tts = None             # Kokoro instance (lazy-loaded on first /audio on)
_tts_load = None        # the load task, shared by every caller: a second one
                        # awaits it rather than reading the in-flight state
                        # as a failure
_tts_error_shown = False  # the "Audio unavailable" notice, once per run
_audio_epoch = 0        # the latest audio request.  An open still awaiting
                        # the model load abandons itself when this moves, so
                        # the newest request always wins (_new_audio_request)
_audio_on = False       # /audio on received and the TTS model loaded
_paused = False         # temporary mute (lim's interrupted turn): the
                        # unspoken hold is KEPT for a 'resume'
                        # (/continue); the browser's queue holds its side

# The hold: every parsed segment, in arrival order, until released
# (see the TTS design note above).  LLM-text runs are merged on append,
# so a run is one item no matter how many FIFO chunks it arrived in.
_hold = []               # ordered [seg_type, payload] pairs
# Set while the release loop drains the remainder of a preempted turn
# verbatim, unspoken (a new turn -- LLM text after a SEG_TURN_END -- or a
# reload arrived while the speech was in flight); cleared on the
# SEG_TURN_END / SEG_RELOAD pair that opens the new turn.
_preempt = False

# The number of HELD turn ends (SEG_TURN_END items in the hold, not yet
# broadcast) that the active /continue continuation must cross: while > 0
# the 'turn' preemption is suppressed -- the LLM text after a held turn
# end is the same turn continuing, not a new prompt (a misfire would flush
# the browser's held queue to text and release the rest of the turn
# unspoken).  A count, not a flag: a double interrupt can hold TWO ends
# (the drain of the first resume never reached the first end before the
# second pause), and the continuation crosses both -- a flag cleared at
# the first end would misfire on the second.  Armed from the hold at the
# 'resume' handling (or by a drain scan that sees the resume in the queue
# before the consumer does), decremented as the drain broadcasts the held
# ends, and zeroed on off/on/flush state changes (a new cycle).  A pause
# leaves it untouched: the count still describes the held ends (which
# keeps suppressing a misfire on the continuation's own text while the
# gate is paused), and the next resume re-arms from the hold anyway.
_cont_ends = 0

# Consumer state: the segment type carried across queue items, since a FIFO
# read can split a prefix+content write (see _split_segments).
_pending_type = None


def _chunks(text):
    """Word-boundary pieces of at most TTS_MAX_CHARS -- voice.py's
    max_chars chunking raised to the paragraph level (a typical
    paragraph is a single piece; the cut bounds one synthesis's latency
    for monster paragraphs)."""
    pieces = []
    start = 0
    while start < len(text):
        end = start + TTS_MAX_CHARS
        if end >= len(text):
            pieces.append(text[start:])
            break
        pos = text.rfind(' ', start, end)
        if pos == -1:
            pos = end
        pieces.append(text[start:pos])
        start = pos + 1
    return pieces


def _broadcast(seg_type, payload=''):
    """Send one segment (prefix + payload) to all connected browsers,
    keeping the wire format the viewer expects.  Called from the consumer
    (event-loop thread); the send is scheduled, not awaited (mirrors the
    reader's old ensure_future pattern)."""
    if not clients:
        return
    data = seg_type + payload
    for client in list(clients):
        try:
            asyncio.ensure_future(client.send_str(data))
        except Exception as e:
            print(f"[WARNING] Send failed for a client: {e}")


def _state_payload(on, turn_count, replay=False):
    """A SEG_AUDIO_STATE payload: "on"/"off" plus a SEG_TURN_END count,
    and a leading space (a marker only the connect replay carries) when
    `replay`.  The marker, not the message's position, makes the count
    authoritative: a browser re-syncs its uplink counter only from the
    marked replay, so a toggle broadcast that races the replay to the
    wire cannot set the wrong base (a tab that outlived a server
    restart or joined late starts at zero and its "D<n>" would never
    match the server's pending wait, wedging the prompt).  Toggle
    states carry the count too, but unmarked: the browser ignores it
    (it has already seen every broadcast turn end)."""
    return ((' ' if replay else '')
            + ('on ' if on else 'off ') + str(turn_count))


def _broadcast_audio_state():
    """The browser's speaker icon (status bar): shown while the speech
    gate is on (SEG_AUDIO_STATE)."""
    _broadcast(SEG_AUDIO_STATE, _state_payload(_audio_on, _turn_count))


async def _ensure_tts(loop):
    """Lazily load Kokoro on the first /audio on (model load takes a couple
    of seconds; not paid at server startup, and the TTS dependency is not
    required at all when audio is never used).  Returns True when speaking
    is possible.  One load is shared by every caller: a click and the lim
    relay that follows it (or two tabs turning audio on together) must not
    have the second report the first's in-flight load as a failure."""
    global _tts_load
    if _tts_load is None:
        _tts_load = asyncio.ensure_future(_load_tts(loop))
    # Shielded: cancelling one waiter would otherwise cancel the shared
    # load itself, leaving a cancelled future for every later caller.
    return await asyncio.shield(_tts_load)


async def _load_tts(loop):
    """The one Kokoro load behind _ensure_tts."""
    global _tts, _tts_load

    def _load():
        from kokoro_onnx import Kokoro
        return Kokoro(TTS_MODEL_PATH, TTS_VOICES_PATH)

    try:
        _tts = await loop.run_in_executor(None, _load)
        return True
    except Exception as e:
        print(f"[TTS] Could not load the TTS model: {e}")
        _tts = None
        # Drop the task instead of caching the failure: the dependency may
        # be installed after this point (which is what the notice tells the
        # user to do), so the next /audio on must be able to try again.
        # _tts_error_shown still keeps the notice to one per run.
        _tts_load = None
        return False


def _send_audio_pcm(sr, data):
    """One PCM frame (a WebSocket BINARY message) to every connected
    browser: byte 0x01 (PCM v1), a uint32-LE sample rate, a reserved
    zero byte (keeps the payload on an even offset -- an Int16Array
    view), int16-LE mono samples.  It precedes the SEG_AUDIO_PARA
    segment it pairs with on the wire (WebSocket order is the pairing's
    contract; a SEG_AUDIO_PARA without a preceding frame is a paragraph
    with no speech).  Scheduled, not awaited (mirrors _broadcast's
    reader pattern)."""
    if not clients:
        return
    frame = b'\x01' + int(sr).to_bytes(4, 'little') + b'\x00' + data
    for client in list(clients):
        try:
            asyncio.ensure_future(client.send_bytes(frame))
        except Exception as e:
            print(f"[WARNING] PCM send failed for a client: {e}")


def _pcm16(samples):
    """Kokoro's float32 output ([-1, 1]) to int16-LE bytes."""
    import numpy as np
    a = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0,
                -32768, 32767)
    return a.astype('<i2').tobytes()


async def _send_paragraph(para, loop):
    """Send one released paragraph to the browser (the server-side half
    of the client-side pacing): clean it (clean_for_speech), cut it into
    word-boundary pieces of at most TTS_MAX_CHARS (a typical paragraph
    is a single piece; the cut bounds one synthesis's latency for
    monster paragraphs), synthesize the pieces (each in the executor --
    the prefetch, now for free: the drain no longer paces, so the
    browser plays the previous paragraphs while the next ones are
    synthesized), concatenate them into one PCM frame, and send frame +
    SEG_AUDIO_PARA (the browser displays the text when its audio
    starts).  Fail open: a paragraph that synthesizes nothing (not
    speakable, or every piece failed) goes out as SEG_AUDIO_PARA
    without a frame -- the browser displays it, without audio, and
    never withholds it.  One bad piece's synthesis failure is skipped,
    not fatal; non-alphanumeric pieces (a lone ellipsis or dash)
    phonemize to nothing and crash kokoro_onnx's empty concatenate, so
    they are skipped."""
    text = clean_for_speech(para)
    pcm = None
    sr = 0
    if text:
        parts = []
        for piece in _chunks(text):
            if not any(c.isalnum() for c in piece):
                continue
            try:
                samples, sr = await loop.run_in_executor(
                    None, _tts.create, piece, TTS_VOICE, TTS_SPEED, TTS_LANG)
            except Exception as e:
                # One bad piece must not kill the rest of the paragraph.
                print(f"[TTS] Synthesis failed, piece skipped: {e}")
                continue
            if samples is None or len(samples) == 0:
                continue        # nothing to play for this piece
            parts.append(_pcm16(samples))
        if parts:
            pcm = b''.join(parts)
    if pcm is not None:
        _send_audio_pcm(sr, pcm)
        _broadcast(SEG_AUDIO_PARA, para)


def _hold_append(seg_type, payload):
    """Append a parsed segment to the hold, merging a SEG_LLM_TEXT
    continuation into the open run (a FIFO read can split one run across
    queue items; _split_segments re-issues the continuation as LLM text
    via the pending type)."""
    if (seg_type == SEG_LLM_TEXT and _hold
            and _hold[-1][0] == SEG_LLM_TEXT):
        _hold[-1][1] += payload
    else:
        _hold.append([seg_type, payload])


def _flush_hold():
    """Fail-open release: broadcast everything held, verbatim, in order,
    unspoken, and empty the hold.  Used on /audio off and lim exit.
    The browser's queue (the already-sent, earlier paragraphs) must be
    flushed BEFORE this runs -- the queue content precedes the hold's.
    A queued display-sync request is not a segment: it is answered here
    (nothing is held back by speech any more) instead of broadcast."""
    global _turn_broadcast
    for seg_type, payload in _hold:
        if seg_type == HOLD_SYNC:
            # The drain never reached this request, so no wait is armed for
            # it -- but lim blocks on its reply either way.  Answer it here
            # rather than dropping it (a byte with nobody waiting is drained
            # by lim's next wait, the cancelled-wait rule).
            _write_displayed(sync_reply=True)
            continue
        _broadcast(seg_type, payload)
        if seg_type == SEG_TURN_END:
            _turn_broadcast += 1
    _hold.clear()


def _pending_signal(queue):
    """The first pending control in the FIFO queue that should take
    effect at the next paragraph boundary, in queue order: 'off' (a
    /audio off write -- lim's clean exit sends the same), 'pause' (a
    temporary mute -- lim's interrupted-turn write), 'flush' (a /clear
    write -- the drain that leaves the gate open), 'reload' (a
    SEG_RELOAD write -- the /load rebuild), 'turn' (an LLM-text prefix
    after a SEG_TURN_END -- the user typed a new prompt; the turn end
    may already be in the hold rather than the queue -- dequeued but
    not broadcast, behind the unspoken remainder; a /continue resume's
    continuation text is NOT a new prompt: a 'resume' earlier in the
    queue, or already handled, suppresses the 'turn' candidate, as does
    the paused gate -- a continuation that outran the pause, its resume
    consumed before the pause landed, is the only such text without a
    fresh prompt's '\x08on' ahead of it in the queue), or
    'end' (a queued
    SEG_NOTIFY -- a completed turn's end + display request): 'end'
    applies no state -- it just stops the drain so the consumer
    dequeues the pair promptly (the turn end is broadcast and the
    display wait armed as soon as they are dequeued, not after the
    remainder's synthesis -- the prompt's 120 s backstop must not ride
    on the speech).  The LLM outruns the speech, so a control sits in
    the queue behind generated text; applying it at the boundary
    (instead of after the whole backlog) is what keeps the
    conversation in sync.  Items are drained and re-queued in order (no
    await in between, so nothing can interleave on the single-threaded
    loop).  A spurious control byte in LLM text would have to form a
    literal off/pause/flush/reload/on/turn-end+text/turn-end sequence to
    trip this -- the same trust the segment protocol itself rests on."""
    global _cont_ends
    # A turn end the consumer already dequeued but the hold has not
    # broadcast (it sits behind the unspoken remainder): LLM text queued
    # after it starts a new turn ('turn') with no turn end in the queue.
    # That test excludes a /continue resume: a 'resume' earlier in the
    # queue (or already handled -- _cont_ends) means the text is the SAME
    # turn continuing after its held turn end, not a new prompt, and the
    # preemption must not fire on it.
    hold_ends = sum(1 for seg_type, _ in _hold
                    if seg_type == SEG_TURN_END)
    seen_end = hold_ends > 0
    # True peek: re-queue in order.  A per-item get/put would rotate each
    # scanned item to the tail and reorder the controls (a stale pause
    # would then re-fire after the resume it belonged to).
    items = [queue.get_nowait() for _ in range(queue.qsize())]
    on_seen = False  # a '\x08on' in an earlier scanned item: a fresh
    # prompt is queued (its text follows it, in order)
    for item in items:
        i_off = item.find('\x08off')
        i_pause = item.find('\x08pause')
        i_flush = item.find('\x08flush')
        i_on = item.find('\x08on')
        i_resume = item.find('\x08resume')
        i_reload = item.find('\x01')
        i_end = item.find('\x09')
        i_turn = -1
        i_te = item.rfind('\x07')
        if i_te >= 0:
            seen_end = True
            tail = item[i_te + 1:]
            if '\x02' in tail:
                i_turn = i_te + 1 + tail.index('\x02')
        elif seen_end and '\x02' in item:
            i_turn = item.index('\x02')
        if i_turn >= 0 and (_cont_ends or
                            (i_resume >= 0 and i_resume < i_turn) or
                            (_paused and not (on_seen or
                                              (i_on >= 0 and i_on < i_turn)))):
            # Not a new turn: a /continue continuation (a resume in
            # the queue, or already handled -- _cont_ends), or --
            # the gate being paused -- a /continue continuation
            # that outran the pause: its resume was consumed before
            # the pause landed, so no resume sits in the queue, and
            # its text (still queued behind a held turn end the
            # drain has not crossed) must not flush the browser's
            # held queue.  A fresh prompt is still recognized: lim
            # writes its '\x08on' ahead of its text.
            i_turn = -1
        if i_on >= 0:
            on_seen = True
        if i_resume >= 0 and _cont_ends == 0:
            # The resume is in the queue, not yet handled: arm the
            # continuation for every end visible now (hold + queue --
            # in order, all of them precede the resume, so the
            # continuation crosses each one).  The consumer's resume
            # handling re-arms the same count (the queue's ends have
            # moved into the hold by then).
            _cont_ends = hold_ends + sum(it.count('\x07') for it in items)
        best, best_sig = -1, None
        for name, pos in (('off', i_off), ('pause', i_pause),
                          ('flush', i_flush), ('reload', i_reload),
                          ('end', i_end), ('turn', i_turn)):
            if pos >= 0 and (best_sig is None or pos < best):
                best, best_sig = pos, name
        if best_sig is not None:
            for queued in items:
                queue.put_nowait(queued)
            return best_sig
    for queued in items:
        queue.put_nowait(queued)
    return None


async def _release(queue):
    """Drain the hold in order: non-LLM segments verbatim when reached;
    a SEG_LLM_TEXT run paragraph-by-paragraph -- each paragraph is
    synthesized and sent to the browser as a (PCM frame, SEG_AUDIO_PARA)
    pair, which the browser displays in step with its own playback
    (client-side pacing; the drain itself runs at synthesis speed).
    The gate (_audio on, model loaded) is re-checked at every LLM
    segment: while it is closed the whole run is released verbatim,
    unspoken (fail open -- /audio off or a TTS that will not load must
    never wedge the display).  At every paragraph boundary the FIFO
    queue is scanned for a pending control (_pending_signal): an off
    applies at the boundary (the browser's queue is flushed BEFORE the
    hold's verbatim release -- the queue content precedes the hold's);
    a pause applies at the boundary and stops the browser's queue (the
    hold keeps the unsent remainder for the resume); a new turn or a
    reload preempts the speech (the browser's queue is flushed to plain
    text, the hold remainder goes out verbatim, and the new turn is
    sent as soon as it arrives -- a prompt never waits for the previous
    turn's audio).  An LLM run with no blank line holds an open
    paragraph: while the run is still streaming (nothing held behind it)
    the release waits for more text; once the run closes (a later
    segment -- turn end, a tool call, a display-sync request -- follows)
    its remainder is the final paragraph, sent like any other."""
    global _preempt, _turn_broadcast, _paused, _cont_ends
    loop = asyncio.get_running_loop()
    while _hold:
        seg_type, payload = _hold[0]
        if seg_type == HOLD_SYNC:
            # lim's mid-turn display-sync request: everything ahead of it
            # has gone out (the open paragraph was flushed as a final
            # paragraph -- this item is what closed the run), so ask the
            # browser for the caught-up reply before lim runs its tool.
            _hold.pop(0)
            _sync_request()
            continue
        if seg_type != SEG_LLM_TEXT:
            _broadcast(seg_type, payload)
            if seg_type == SEG_TURN_END:
                _turn_broadcast += 1
                if _cont_ends > 0:
                    _cont_ends -= 1  # the continuation crosses this held
                    # end; the last one it crosses re-arms the
                    # preemption for the following new turn.
            _hold.pop(0)
            continue
        # A pending control takes effect at this paragraph boundary --
        # scanned BEFORE the pause/gate checks so a new turn or a reload
        # queued behind a held (paused) remainder still reaches the
        # browser: the pause must never wedge the drain against the next
        # turn (lim's own 'on' for a fresh prompt after an interrupted
        # turn unpauses earlier, in the consumer; this is the
        # drain-side safety net, and it also covers a SEG_RELOAD queued
        # behind the held remainder).
        sig = _pending_signal(queue)
        if sig == 'off':
            _audio_off()
            return
        if sig == 'pause':
            _apply_pause()
            return
        if sig == 'flush':
            _audio_flush()
            return
        if sig in ('turn', 'reload'):
            # A new turn (or a /load rebuild) is queued: the browser
            # still holds this turn's audio -- flush it to plain text
            # NOW (before the verbatim tail below), then the old turn's
            # remainder goes out unspoken and the new turn is sent as
            # soon as it arrives.  A pause in flight is abandoned with
            # it (the user moved on -- a new prompt never waits for the
            # previous turn's audio).
            _preempt = True
            _paused = False
            _broadcast(SEG_AUDIO, 'flush')
            # Consume this paragraph verbatim now (the _preempt branch's
            # job): a bare `continue` would re-scan the same queue with
            # the same hold and re-trigger this very signal forever --
            # the signal was only peeked, nothing was consumed -- a tight
            # loop with no await that freezes the event loop (the server
            # then listens but never serves).
            _hold.pop(0)
            _broadcast(SEG_LLM_TEXT, payload)
            continue
        if sig == 'end':
            # A turn end + display request is queued: stop so the
            # consumer can dequeue them (their processing -- the
            # broadcast and the display wait's arming -- must not ride
            # on the remainder's synthesis).  The consumer resumes this
            # drain once they are processed.
            return
        if _paused:
            return          # paused: keep the unspoken remainder
        if not (_audio_on and _tts is not None):
            # Gate closed: release the whole run, verbatim, unspoken.
            _hold.pop(0)
            _broadcast(SEG_LLM_TEXT, payload)
            continue
        if _preempt:
            # Preempted turn: the remainder goes out verbatim, unspoken;
            # the new turn (after the turn end / reload) is sent as usual.
            _hold.pop(0)
            _broadcast(SEG_LLM_TEXT, payload)
            continue
        br = payload.find('\n\n')
        if br < 0 and len(_hold) == 1:
            return          # open paragraph, run still streaming: wait
        para = payload if br < 0 else payload[:br + 2]
        rest = payload[br + 2:] if br >= 0 else ''
        if rest:
            _hold[0][1] = rest
        else:
            _hold.pop(0)
        await _send_paragraph(para, loop)


def _new_audio_request():
    """Claim the audio-request slot and return its number.  Every audio
    request is a new one -- a no-op included (an off that finds the gate
    closed still supersedes an 'on' awaiting the model load, which must
    not then open the gate behind it) -- so an open caller abandons itself
    when the number moves (see _apply_audio_on), and the newest request
    wins instead of whichever one happens to load last."""
    global _audio_epoch
    _audio_epoch += 1
    return _audio_epoch


def _apply_pause():
    """The temporary mute (lim's interrupted audio turn): close the
    gate and KEEP the unspoken hold (a later 'resume' -- a /continue --
    reopens it and sends that remainder before the new text); tell the
    browser to stop and hold its queue (it re-speaks the held audio from
    its paragraph on the resume).  The deferred-prompt wait (if armed)
    is left untouched -- pause/resume only hold the audio, and the
    re-spoken tail's last paragraph still answers the original
    turn-notify (lim's /continue re-wait).  Idempotent."""
    global _audio_on, _paused, _displayed_pending
    _new_audio_request()
    if not _audio_on or _paused:
        return
    _paused = True
    _audio_on = False
    # The deferred-prompt wait (if armed) is left untouched: pause/resume
    # only hold the audio, and the re-spoken tail's last paragraph still
    # answers the original turn-notify (lim's /continue re-wait).
    _broadcast(SEG_AUDIO, 'pause')
    _broadcast_audio_state()  # gate closed: the icon hides


def _audio_flush():
    """The /clear drain: the browser's queue is flushed to plain text
    (the old turn's remainder is shown, not spoken) and the unspoken
    hold is released verbatim -- but the gate STAYS open (audio must
    continue for the new conversation).  An open gate needs no state
    broadcast (the icon already shows); a PAUSED gate reopens, and
    the pause's state broadcast had hidden the icon (and closed the
    browser's playback gate), so the state must go again -- without
    it the new conversation's paragraphs would queue as audio the
    browser never plays.  A repeat of the drain (the queued item
    after a paragraph-boundary pre-apply) only re-drains the
    now-empty queue and hold."""
    global _audio_on, _paused, _displayed_pending, _cont_ends
    _new_audio_request()
    _cont_ends = 0  # a new conversation cycle
    if _paused:
        _paused = False
        _audio_on = True
        _broadcast_audio_state()
    if _displayed_pending >= 0:
        _displayed_pending = -1
        _write_displayed()
    _resolve_sync()  # a held tool call is released with the queue
    _broadcast(SEG_AUDIO, 'flush')
    _flush_hold()


def _audio_off():
    """The single /audio off path (fail-open): close the gate, tell the
    browser to flush its queue (the queued audio is released as plain
    text, no audio -- sent BEFORE the hold's verbatim release, the
    queue content preceding the hold's), and release everything held
    verbatim, unspoken (a paused remainder included).  An off is also a
    session boundary (lim asserts one at session start and on clean
    exit): a display wait left pending by a lim that is gone cannot be
    answered (its browser's queue is flushed, its uplink will not
    come), so it is resolved now (the byte is EPIPE-swallowed, or a
    stale drain at the next wait).  Idempotent: a repeated off (e.g. the
    queued command item after a paragraph-boundary pre-apply) is a
    no-op."""
    global _audio_on, _paused, _displayed_pending, _cont_ends
    _new_audio_request()
    _cont_ends = 0
    if not _audio_on and not _paused:
        return
    _paused = False
    _audio_on = False
    if _displayed_pending >= 0:
        _displayed_pending = -1
        _write_displayed()
    _resolve_sync()  # a held tool call is released with the queue
    _broadcast(SEG_AUDIO, 'off')
    _flush_hold()
    _broadcast_audio_state()  # gate closed: the icon hides


async def _apply_audio_on():
    """Open the speech gate -- the /audio on path.  Shared by lim's SEG_AUDIO
    'on' and a viewer's icon click, so both take the same route: re-sync out of
    a pause, load the current session's voice, and broadcast the state that
    moves every viewer's icon.  Idempotent: a repeat while the gate is open
    does nothing.  Returns False when a newer request landed while the model
    was loading -- the caller then drops its relay to lim, so lim converges
    on the newest request and not this superseded one."""
    global _audio_on, TTS_VOICE, _paused, _cont_ends, _tts_error_shown
    epoch = _new_audio_request()  # this request is the newest so far
    _cont_ends = 0  # an explicit toggle, not a continuation
    if _paused:
        # Explicit toggle: re-sync to the fresh turn -- the paused
        # remainder is released unspoken (the display catches up),
        # not re-spoken.  The browser's queue holds its side: the
        # off flushes it to plain text BEFORE the hold's verbatim
        # release (the queue content precedes the hold's).
        _paused = False
        _audio_on = False
        _broadcast(SEG_AUDIO, 'off')
        _flush_hold()
    if not _audio_on:
        # The current session's voice: a new lim may have picked a
        # different one, and the model may still be loaded from an
        # earlier session.
        TTS_VOICE = _tts_voice()
        loaded = await _ensure_tts(asyncio.get_running_loop())
        if _audio_epoch != epoch:
            # Superseded while the model loaded (an off, a pause, or a
            # newer on): the newer request owns the gate, and this one
            # must not reach lim either.  The current state still goes
            # out: a superseding off that found the gate closed
            # broadcasts nothing, and this click's own optimistic glyph
            # would otherwise stay until the next broadcast.
            _broadcast_audio_state()
            return False
        if loaded:
            _audio_on = True
            _broadcast_audio_state()  # the icon appears
            return True
        # Unavailable.  One notice per run: lim's relay of this same click
        # comes back around through here, and a second identical box adds
        # nothing.  The state still goes out, so a viewer showing the loud
        # glyph for this click rolls back to the muted one.
        if not _tts_error_shown:
            _tts_error_shown = True
            _broadcast(SEG_HTML,
                       '<div style="margin:12px 0;padding:10px 15px;'
                       'background-color:#3a1e1e;border-left:4px solid #f48771;'
                       'border-radius:6px;color:#f48771;">'
                       'Audio unavailable: the TTS model or its Python '
                       'dependency (kokoro-onnx) could not be loaded by '
                       'limServer. Check the server output for details.'
                       '</div>')
        _broadcast_audio_state()
        return True
    return True


async def _on_audio_toggle(payload, queue):
    """SEG_AUDIO handler: the audio-state commands from lim (/audio
    on|off, plus the interrupted-turn pause and the /continue resume).
    Audio is
    per-session: lim asserts off at session start and on clean exit
    (which sends this same off), and /audio on is the in-session
    opt-in; a server restart (reboot, /reset) starts fresh with audio
    off.  'pause' is lim's temporary mute on an interrupted turn: the
    unspoken remainder stays held (the hold and the browser's queue
    both keep their sides).  'resume' (a /continue) reopens the gate
    without releasing it, so that remainder is sent before the new text
    (the browser re-speaks its held audio first, then plays the new
    pairs); an explicit 'on' instead re-syncs (the paused remainder is
    released unspoken, the browser's queue flushed to plain text).
    'flush' (a /clear) drains the browser's queue and the unspoken
    hold to plain text but leaves the gate open -- see _audio_flush."""
    global _audio_on, TTS_VOICE, _paused, _cont_ends
    loop = asyncio.get_running_loop()
    if payload == 'on':
        await _apply_audio_on()
    elif payload == 'resume':
        # A /continue after an interrupted turn: reopen the gate and
        # KEEP the held remainder -- the next _release sends it before
        # the new text, and the browser re-speaks its held audio first.
        # No-op when the gate is already open (a /continue on a normal
        # turn has nothing to resume).
        if _audio_on and not _paused:
            return
        # A state change like any other: a click landing during the load
        # below (an off above all) claims the request and this resume must
        # yield to it, or the gate reopens behind that click and the server
        # speaks with lim's audio off.
        epoch = _new_audio_request()
        TTS_VOICE = _tts_voice()
        if await _ensure_tts(loop):
            if _audio_epoch != epoch:
                # Superseded while the model loaded; the newer request
                # owns the gate.  Nothing held is released here: the
                # superseding request has already flushed it (an off) or
                # leaves it for the drain (an on).
                return
            _paused = False
            _audio_on = True
            # The following LLM text is this turn's continuation, not a
            # new prompt: it crosses every end the hold still keeps
            # (the interrupted turn's end among them -- a double
            # interrupt can hold two, and the continuation crosses
            # both).  Ends appended later (this continuation's own end)
            # are not counted: the drain decrements down to zero before
            # it can reach them.
            _cont_ends = sum(1 for seg_type, _ in _hold
                             if seg_type == SEG_TURN_END)
            _broadcast(SEG_AUDIO, 'resume')
            _broadcast_audio_state()  # the icon appears
            # No re-arm: the deferred-prompt wait, if armed, persists
            # across the pause; the re-spoken tail's last paragraph
            # answers it (a notify that arrived while paused armed it).
            # Reopen the drain: the held remainder (and the interrupted
            # turn's held end) is released before the new text, so its
            # synthesis starts at once rather than with the first new
            # token.
            await _release(queue)
    elif payload == 'pause':
        _apply_pause()
    elif payload == 'flush':
        _audio_flush()
    elif payload == 'off':
        _audio_off()


def _split_segments(text, pending):
    """Split one FIFO chunk into (type, payload) pairs.  `pending` is the
    segment type carried over from the previous chunk: a FIFO read can
    split a prefix+content write, so an untagged head belongs to it (the
    same fallback the viewer applies at a message start).  Bare control
    signals (reload, turn end) emit an empty payload and end the pending
    type; SEG_AUDIO keeps it (the toggle's three-byte payload write is
    atomic, so a real toggle always parses in one chunk; a spurious
    \x08 inside LLM text yields a non-on/off payload the consumer
    ignores).  Returns (pairs, new_pending)."""
    pairs = []
    i, n = 0, len(text)
    last_idx = 0
    while i < n:
        ch = text[i]
        if ch in SEG_PREFIXES:
            if i > last_idx and pending is not None:
                pairs.append((pending, text[last_idx:i]))
            if ch == SEG_TURN_END or ch == SEG_RELOAD or ch == SEG_NOTIFY:
                pairs.append((ch, ''))
                pending = None
            else:
                pending = ch
            last_idx = i + 1
        i += 1
    if last_idx < n and pending is not None:
        pairs.append((pending, text[last_idx:n]))
    return pairs, pending


# The server -> lim event FIFO fd (lim.events): one byte per
# turn-displayed reply (see _turn_displayed_notify).
_events_fd = None

# The turn-displayed handshake (the lim.events reply).  With client-side
# playback "the whole turn has reached the page" is a browser-side fact:
# the viewer sends "D<n>" (n = the SEG_TURN_ENDs it has seen) when the
# n-th turn's last paragraph is displayed, and the server writes the
# reply byte on that uplink.  _turn_count is the server's own SEG_TURN_END
# count: each turn end is broadcast (in the hold drain) BEFORE its
# SEG_NOTIFY is processed (in-order consumer, the notify rides the FIFO
# behind the turn end), so the browser's n equals _turn_count by the
# time the notify is processed -- the counts pair without any exchange.
# Fail-opens keep the prompt live: a reply that lands before its notify
# is saved and consumed by it (a hair's-race on the uplink), and a
# closed gate or a missing browser needs no uplink at all (every
# paragraph went out plain and is already on the page).
_turn_count = 0          # SEG_TURN_END pairs processed (the n in "D<n>")
_turn_broadcast = 0      # SEG_TURN_ENDs actually sent to a browser (lags
                         # _turn_count by a turn end still held in the
                         # hold -- an interrupted turn; the connect
                         # replay's re-sync base, see websocket_handler)
_displayed_pending = -1  # the turn whose last paragraph the browser is due
                         # to report, or -1
_displayed_early = -1    # a "D<n>" that arrived before its SEG_NOTIFY
# The mid-turn display-sync wait (LIM_TTS_SYNC): armed when lim holds a tool
# call for the speech, answered by the browser's "S" uplink once everything
# released so far has reached its page.  Never armed at the same time as a
# turn's wait (lim waits on one or the other), but kept as its own flag so
# neither can resolve the other's reply.
_sync_pending = False
# Connected tabs that announced they answer the sync request ("Scap" on
# open).  A wait is armed only while at least one can answer it: a tab loaded
# before display-sync existed can never send "S", and arming for it would
# stall every tool call until the backstop.
_sync_clients = 0
# Backstop for a browser that is connected but frozen (a background tab
# the OS has stopped running): it can never report, so a one-shot timer
# resolves the wait on its own (no polling -- the timer IS the trigger).
# Seconds before the backstop fires (LIM_DISPLAYED_TIMEOUT lets a test
# exercise it at seconds instead of minutes).
DISPLAYED_TIMEOUT = int(os.environ.get('LIM_DISPLAYED_TIMEOUT', '120'))
_displayed_timer = None  # the in-flight backstop task (cancelled on resolve)
_sync_timer = None       # the display-sync backstop (same bound, same rule)


def _write_displayed(sync_reply=False):
    """One byte on lim.events: wake lim's blocking read (which defers the
    >>> prompt, or a tool call waiting for the speech).  A byte with no
    reader (lim gone) is EPIPE, swallowed; a stale byte (a cancelled wait)
    is drained by lim's next wait.  Every resolution of either wait
    funnels through here; `sync_reply` marks a tool call's reply, so it is
    that wait's backstop -- not the prompt's -- that is cancelled: one
    wait's resolution must never disarm the other's bound."""
    global _displayed_timer, _sync_timer
    if sync_reply:
        timer, _sync_timer = _sync_timer, None
    else:
        timer, _displayed_timer = _displayed_timer, None
    if timer is not None:
        timer.cancel()
    if _events_fd is None:
        return
    try:
        os.write(_events_fd, b'D')
    except OSError:
        pass


# The browser -> lim command FIFO fd (lim.cmds): the viewer's audio
# requests.  Opened O_RDWR for the same reason as _events_fd (the server
# always holds a write end, so the open succeeds before any lim exists).
_cmds_fd = None


def _write_audio_request(on):
    """One byte on lim.cmds: the viewer's audio request, relayed verbatim.

    The server has already applied the change itself (the gate paces the
    text, so the click cannot wait on a round trip); this only brings
    lim's audio_on_ and its log into step, by the route /audio on|off
    takes.  A write with no reader (lim gone) is EPIPE, swallowed: the
    relay is lost and lim keeps its previous state until the next /audio
    -- the icon still shows the server's state, which is the one the
    browser is actually hearing."""
    if _cmds_fd is None:
        return
    try:
        os.write(_cmds_fd,
                 (CMD_AUDIO_ON if on else CMD_AUDIO_OFF).encode('ascii'))
    except OSError:
        pass


async def _displayed_timeout(turn):
    """The backstop fires: the browser never reported, so resolve the wait
    (fail open to the prompt) if this turn's is still the pending one."""
    global _displayed_pending
    await asyncio.sleep(DISPLAYED_TIMEOUT)
    if _displayed_pending == turn:
        _displayed_pending = -1
        _write_displayed()


def _turn_displayed_notify():
    """SEG_NOTIFY (from lim) dequeued: the request rides the main FIFO
    behind the turn's last segment.  The turn is not displayed until the
    browser's queue drains (its playback pace), so the reply waits for
    the browser's "D<n>" uplink -- unless a fail-open applies: the
    uplink already outran this notify (the in-order processing makes the
    pair unambiguous), or no browser is connected, or the gate is closed
    for good (audio off -- every paragraph went out plain).  The wait is
    armed once and persists across a temporary mute: a notify that lands
    while a pause holds the tail still arms it (a byte now would be
    stale -- lim is at the prompt, back from the cancelled wait), and
    the pause and the /continue resume leave it alone; the re-spoken
    tail's last paragraph then resolves it (lim's /continue re-wait)."""
    global _displayed_pending, _displayed_early, _displayed_timer
    if _displayed_early == _turn_count:
        _displayed_early = -1
        _write_displayed()
    elif not clients:
        _write_displayed()
    elif not _audio_on and not _paused:
        _write_displayed()
    else:
        # Arm the wait (and keep it armed across a pause): pause/resume
        # only hold the audio, and the re-spoken tail's last paragraph
        # still answers this notify (lim's /continue re-wait).
        _displayed_pending = _turn_count
        # The browser may be connected but frozen (no uplink will ever
        # come): the one-shot backstop resolves the wait on its own.
        _displayed_timer = asyncio.ensure_future(
            _displayed_timeout(_turn_count))


async def _sync_timeout():
    """The display-sync backstop fires: the browser never reported, so
    resolve lim's wait (fail open to the tool call) if it is still armed."""
    global _sync_pending
    await asyncio.sleep(DISPLAYED_TIMEOUT)
    if _sync_pending:
        _resolve_sync()


def _resolve_sync():
    """End an armed display-sync wait.  Idempotent: a fail-open that lands
    after the reply already came writes nothing."""
    global _sync_pending
    if not _sync_pending:
        return
    _sync_pending = False
    _write_displayed(sync_reply=True)


def _sync_request():
    """lim's mid-turn display-sync request (LIM_TTS_SYNC) dequeued and every
    preceding paragraph sent: the tool call waits until the browser has
    displayed everything so far, at its own playback pace -- the same
    handshake as a turn's wait, minus the turn end.  Fail open when nothing
    can hold text back: no browser connected, or the gate closed (every
    paragraph went out plain and is already on the page) or held by an
    interrupt's pause (its remainder waits for a resume that cannot come
    while lim is blocked here), or no connected tab that can answer (a page
    loaded before display-sync existed).  Otherwise ask the browsers and
    arm the wait: the first "S" uplink resolves it (the server's backstop
    bounds a frozen tab)."""
    global _sync_pending, _sync_timer
    if not clients or not _sync_clients or not _audio_on or _paused:
        # Answer this request at once (an off that already answered it
        # leaves its extra byte for lim's next drain, which drops stale
        # replies before writing a request -- the cancelled-wait rule).
        _resolve_sync()
        _write_displayed(sync_reply=True)
        return
    _broadcast(SEG_AUDIO, 'sync')
    _sync_pending = True
    _sync_timer = asyncio.ensure_future(_sync_timeout())


def _on_browser_displayed(n):
    """The browser's "D<n>" uplink (websocket_handler): the n-th turn's
    last paragraph has reached its page.  Consume the matching pending
    reply; an early arrival (its notify not yet dequeued) is saved for
    it; a stale n (a lagging second tab, or a turn whose wait is gone)
    is dropped -- it can never match a pending (the in-order consumer
    processes each notify before the later turn's uplink can arrive)."""
    global _displayed_pending, _displayed_early
    if _displayed_pending == n:
        _displayed_pending = -1
        _write_displayed()
    elif _displayed_pending < 0 and n == _turn_count:
        _displayed_early = n


def _on_browser_sync():
    """The browser's "S" uplink: everything released so far has reached its
    page, so lim's held tool call may run.  The first reply wins -- one
    caught-up tab releases lim, a lagging second one is not waited for.  A
    reply with nothing armed is dropped (a lagging second tab, or a wait the
    backstop already ended)."""
    if _sync_pending:
        _resolve_sync()


async def _fifo_consumer(queue):
    """Single consumer of the FIFO stream: parses the SEG_* segments in
    order.  The SEG_AUDIO command is handled here (off fails open, see
    the TTS note); a SEG_NOTIFY arms the turn-displayed reply (the
    browser's "D<n>" uplink writes the byte -- or a fail-open does) and
    resumes the release, which the drain's 'end' signal (_pending_signal)
    stopped so this pair could be dequeued -- the arming must not ride
    on the unspoken remainder's synthesis; every other segment is
    appended to the hold, and the release then drains it in order --
    non-LLM segments verbatim, LLM text paragraph-by-paragraph, each
    paragraph synthesized and sent to the browser as a (PCM frame,
    SEG_AUDIO_PARA) pair the browser displays in step with its own
    playback.  A SEG_TURN_END or SEG_RELOAD ends a preempted turn (the
    old turn's remainder was released verbatim, unspoken; the new turn
    is sent as usual).  A failure in one item
    must not kill the loop: if the consumer dies the FIFO stops draining
    and lim's pipe_write back-pressures generation."""
    global _pending_type, _preempt, _turn_count
    while True:
        text = await queue.get()
        if not text:
            continue
        try:
            pairs, _pending_type = _split_segments(text, _pending_type)
            for seg_type, payload in pairs:
                if seg_type == SEG_AUDIO:
                    if payload == 'sync':
                        # lim's mid-turn display-sync request (LIM_TTS_SYNC):
                        # queued in the hold, not applied here, so the open
                        # paragraph ahead of it is released as a final
                        # paragraph first and the wait arms once every
                        # preceding paragraph has been sent.  Deliberately no
                        # _pending_signal control for it: the request must
                        # not ride on the remainder's synthesis, but neither
                        # may it arm before that synthesis has gone out.
                        _hold_append(HOLD_SYNC, '')
                        await _release(queue)
                    elif payload in ('on', 'off', 'pause', 'resume', 'flush'):
                        await _on_audio_toggle(payload, queue)
                    # else: a spurious \x08 inside LLM text (see the
                    # segment protocol) -- ignore it, keep the state.
                elif seg_type == SEG_NOTIFY:
                    _turn_displayed_notify()
                    # The drain stopped on this signal (the 'end' of
                    # _pending_signal) so this pair could be dequeued
                    # promptly: resume it (it re-scans the queue first,
                    # so a control queued meanwhile applies at the next
                    # paragraph boundary).
                    await _release(queue)
                elif seg_type in (SEG_TURN_END, SEG_RELOAD):
                    if seg_type == SEG_TURN_END:
                        _turn_count += 1  # the n in the browser's "D<n>"
                    _preempt = False     # the new turn (or rebuild) begins
                    _hold_append(seg_type, payload)
                    await _release(queue)
                else:
                    _hold_append(seg_type, payload)
                    await _release(queue)
        except Exception as e:
            print(f"[ERROR] FIFO consumer: {e}")


# Keep track of connected browsers
clients = set()

# Buffer the last SEG_SPEED payload for late-connecting browsers.
_last_speed = [""]

# Marker file for browser connection signaling.

BROWSER_READY_PATH = os.path.join(LIM_CONFIG_DIR, "lim.browser_ready")

def _update_browser_ready():
    """Write/remove the browser-ready marker file."""
    try:
        if clients:
            with open(BROWSER_READY_PATH, 'w') as f:
                f.write(str(len(clients)))
        else:
            os.unlink(BROWSER_READY_PATH)
    except FileNotFoundError:
        pass  # File already gone
    except Exception:
        pass  # Best effort; don't crash the server

async def broadcast_llm_stream(queue):
    """Reads from the FIFO and hands the text to the consumer queue.

    Uses loop.add_reader() (epoll on Linux) so we wake up only when
    data is actually available -- no polling, no wasted cycles.  This
    callback stays fast on purpose: it only drains the pipe and
    enqueues, so lim's generation is never back-pressured (the consumer
    holds and releases the stream; its speech pacing absorbs any
    backlog).
    """
    if not os.path.exists(FIFO_PATH):
        os.mkfifo(FIFO_PATH, 0o660)

    # Open non-blocking; add_reader will notify us when readable.
    # O_RDWR: the server itself always holds a write end, so the FIFO can never
    # reach EOF when lim exits -- an at-EOF FIFO is permanently readable and
    # would spin the reader.  Between lim sessions the fd is simply not
    # readable; the next lim's first write wakes it with real data.
    fd = os.open(FIFO_PATH, os.O_RDWR | os.O_NONBLOCK)
    # Best effort (EPERM once aishare has re-owned the node to the sharing
    # user): fix nodes created with a looser mode.  0660 = owner + group,
    # no others.
    try:
        os.fchmod(fd, 0o660)
    except PermissionError:
        pass
    loop = asyncio.get_running_loop()

    def _on_fifo_readable():
        """Called by the event loop whenever the FIFO has data."""
        # Drain everything currently buffered in the pipe; collect the
        # chunks in a list and join once (bytes += per chunk would copy
        # the whole buffer each read, O(total^2/chunk) per wakeup).  The
        # drain ends on EAGAIN, which is the NORMAL stop condition and can
        # follow successful reads -- so the exception handler must not
        # discard the chunks already collected.
        chunks = []
        try:
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except BlockingIOError:
            pass  # No more data right now

        buf = b"".join(chunks)

        if buf:
            text = buf.decode('utf-8', errors='ignore')
            # Always buffer the latest SEG_SPEED (\x05) payload so reconnecting
            # browsers receive the current context position.
            i = text.rfind('\x05')
            if i >= 0:
                e = len(text)
                for s in SEG_PREFIXES:
                    p = text.find(s, i + 1)
                    if 0 <= p < e:
                        e = p
                _last_speed[0] = text[i:e]
            queue.put_nowait(text)

        # Re-arm -- data wakes the reader again as long as any writer (lim, or
        # the server's own O_RDWR fd) holds the FIFO.
        loop.add_reader(fd, _on_fifo_readable)

    loop.add_reader(fd, _on_fifo_readable)

    # Block forever; the server lives as long as the FIFO is open.
    await asyncio.Event().wait()

async def websocket_handler(request):
    """Handles WebSocket connections for LLM streaming.

    Two layers of authentication:
    1. Origin check: a present Origin must be the viewer's own; a website
       the user has open presents a foreign one and is rejected (the browser
       sets Origin automatically, so a page cannot bypass this).  A missing
       Origin is accepted: it only happens off a normal web page (embedded
       browsers, raw clients), and the token below is the barrier there.
    2. Token check: the ?token= query parameter must match the server's
       random token.  The token reaches the browser only in the page URL's
       fragment (#token=...), which the browser never sends to the server,
       and in lim.viewer_url (mode 0640) for lim to print and the VS Code
       extension to open -- so other local users cannot obtain it and
       cannot connect (issue 8).
    """
    origin = request.headers.get('Origin')
    if origin is not None and origin not in allowed_ws_origins():
        print(f"[WARNING] Rejected WebSocket connection from disallowed origin: {origin}")
        return web.Response(status=403, text="Origin not allowed")

    # Require the token: only the viewer page (served with ?token=) knows it.
    token = request.query.get('token', '')
    if not token or token != WS_TOKEN:
        print(f"[WARNING] Rejected WebSocket connection with missing/invalid token from {request.remote}")
        return web.Response(status=403, text="Invalid or missing token")

    global _displayed_pending, _sync_clients
    # This connection's sync capability, announced by the page on open: a
    # tab loaded before display-sync existed can never answer "S", and a wait
    # armed for it would stall every tool call until the backstop.
    announced_sync = False
    ws = web.WebSocketResponse(heartbeat=10)  # Enable ping/pong every 10 seconds to prevent timeout
    await ws.prepare(request)
    clients.add(ws)
    _update_browser_ready()

    # A late-joining browser cannot hold an in-flight turn's earlier
    # paragraphs (they went out on the previous socket), so a display
    # wait in flight resolves now (fail open to the prompt).
    if _displayed_pending >= 0:
        _displayed_pending = -1
        _write_displayed()
    _resolve_sync()

    # Replay last speed message so late-connecting browsers see context info.
    if _last_speed[0]:
        try:
            await ws.send_str(_last_speed[0])
        except Exception:
            pass

    # Replay the speaker-icon state (the server is persistent; a reload
    # mid-session must restore the icon).  The payload is marked as the
    # connect replay (leading space): this tab's uplink re-sync starts at
    # _turn_broadcast, not _turn_count, because a turn end still HELD in
    # the hold (an interrupted turn) is broadcast after the connect and
    # the tab must count it once, not twice.  The marker -- not this
    # message's position -- is what makes the count authoritative: the
    # awaits here can yield to a toggle broadcast (the consumer runs in
    # its own task, and the socket is already in `clients`), so a toggle
    # state can reach the tab first.
    try:
        await ws.send_str(SEG_AUDIO_STATE
                          + _state_payload(_audio_on, _turn_broadcast,
                                           replay=True))
    except Exception:
        pass

    try:
        # The browser sends five message types: "D<n>" (the n-th turn's last
        # paragraph has reached its page -- the turn-displayed uplink,
        # _on_browser_displayed), "S" (everything released so far has
        # reached its page -- a tool call's display-sync reply,
        # _on_browser_sync), "Scap" (this page answers those requests, sent
        # once on open), and "Aon"/"Aoff" (the speaker icon was clicked:
        # applied here at once, and relayed to lim so its audio_on_ and log
        # converge -- see _write_audio_request).
        # Exact matches only, so a malformed or future uplink is
        # ignored.  The loop blocks until the connection closes, which
        # drives the finally below.
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            if msg.data.startswith('D'):
                try:
                    _on_browser_displayed(int(msg.data[1:]))
                except ValueError:
                    pass  # malformed uplink: ignore it
            elif msg.data == 'S':
                # The mid-turn display-sync reply (lim's tool call waits on
                # it -- see _sync_request).
                _on_browser_sync()
            elif msg.data == 'Scap':
                # This page answers display-sync requests: count it while it
                # is connected (see _sync_clients).
                if not announced_sync:
                    announced_sync = True
                    _sync_clients += 1
            elif msg.data == 'Aon':
                # Apply here as well as relaying to lim: the gate is what
                # paces the text (each paragraph is released only after its
                # synthesis), so waiting for lim would leave the stream slow
                # until the turn ended.  A click superseded while the model
                # loads is dropped rather than relayed, so lim converges on
                # the newest request -- from any tab, or from the terminal.
                if await _apply_audio_on():
                    _write_audio_request(True)
            elif msg.data == 'Aoff':
                _audio_off()
                _write_audio_request(False)
    except Exception as e:
        print(f"[ERROR] WebSocket handler exception: {e}")
        raise
    finally:
        clients.discard(ws)
        _update_browser_ready()
        if announced_sync:
            _sync_clients -= 1
        # The last browser left while a display wait is in flight: no
        # uplink will come (the fail-open resolves the prompt).
        if _displayed_pending >= 0 and not clients:
            _displayed_pending = -1
            _write_displayed()
        if not clients:
            # The last tab left while a display-sync request is in flight:
            # answer the armed wait, and one still queued in the hold (the
            # drain has not reached it) -- lim blocks on the byte either way.
            _resolve_sync()
            if any(seg_type == HOLD_SYNC for seg_type, _ in _hold):
                _write_displayed(sync_reply=True)

    return ws

async def status_handler(request):
    """HTTP endpoint to check if browser is connected (for main.cc to query).

    `sync_clients` is the number of connected pages that answer a display-sync
    request: lim reads it from this same check and holds a tool call for the
    speech only while at least one can answer (LIM_TTS_SYNC)."""
    connected = len(clients) > 0
    return web.json_response({"connected": connected, "clients": len(clients),
                              "sync_clients": _sync_clients})


async def audio_state_handler(request):
    """HTTP endpoint exposing the audio state for debugging."""
    return web.json_response({
        "audio_on": _audio_on,
        "tts_loaded": _tts is not None,
        "turn_count": _turn_count,
        "displayed_pending": _displayed_pending,
        "displayed_early": _displayed_early,
        "sync_pending": _sync_pending,
    })

async def serve_viewer(request):
    """Serve viewer.html from the script directory.

    The LIM_INLINE_LATEX flag now lives in viewer.js (see serve_viewer_js),
    but the auto-render <script> line still has to be removed here when LaTeX
    is disabled so it doesn't mangle $HOME etc.  The flag is read from
    lim.viewer_config (one source of truth, written by lim) so it tracks the
    current lim, not this server's stale startup env.
    """
    script_path = Path(__file__).resolve()
    viewer_html_path = script_path.parent / 'viewer.html'

    if not viewer_html_path.exists():
        return web.Response(status=404, text="viewer.html not found")

    with open(viewer_html_path, 'r') as f:
        content = f.read()

    # When LaTeX is disabled, remove auto-render so it doesn't mangle $HOME etc.
    if read_viewer_config()['LIM_INLINE_LATEX'] == '0':
        content = content.replace(
            '    <script defer src="libs/auto-render.min.js"></script>\n',
            '',
        )

    return web.Response(
        text=content,
        content_type='text/html',
        headers={'Cache-Control': 'no-store'},
    )

async def serve_viewer_js(request):
    """Serve viewer.js, injecting the viewer settings.

    The app script was moved out of viewer.html so the page's script-src can
    be 'self' (no 'unsafe-inline').  The LIM_INLINE_LATEX_ENABLED and
    LIM_THINK_EXPAND defaults in the file are overridden here from
    lim.viewer_config (the one source of truth, written by lim) -- read per
    request so a browser reload tracks the current lim, not this server's
    stale startup env.  The /ws token is deliberately not injected here: it
    rides in the page URL's fragment, so the served JS stays token-free
    (issue 8).
    """
    script_path = Path(__file__).resolve()
    viewer_js_path = script_path.parent / 'viewer.js'

    if not viewer_js_path.exists():
        return web.Response(status=404, text="viewer.js not found")

    with open(viewer_js_path, 'r') as f:
        content = f.read()

    # Override the defaults with the current values from lim.viewer_config.
    cfg = read_viewer_config()
    content = content.replace(
        "var LIM_INLINE_LATEX_ENABLED = 1;",
        "var LIM_INLINE_LATEX_ENABLED = " + cfg['LIM_INLINE_LATEX'] + ";",
    )
    content = content.replace(
        "var LIM_THINK_EXPAND = 1;",
        "var LIM_THINK_EXPAND = " + cfg['LIM_THINK_EXPAND'] + ";",
    )

    return web.Response(
        text=content,
        content_type='application/javascript',
        headers={'Cache-Control': 'no-store'},
    )

async def serve_icon(request):
    """Serve the favicon from the config dir.  Both /favicon.png (referenced
    by viewer.html's <link> tag) and /favicon.ico (the browser's default
    probe) return the same file; browsers accept a PNG at the .ico path."""
    icon_path = Path(__file__).resolve().parent / 'favicon.png'
    if not icon_path.exists():
        return web.Response(status=404, text="favicon.png not found")
    return web.FileResponse(str(icon_path), headers={'Cache-Control': 'no-store'})

async def main():
    # Single aiohttp server handling both HTTP and WebSocket
    app = web.Application()
    script_path = Path(__file__).resolve()
    app.router.add_get('/viewer.html', serve_viewer)
    app.router.add_get('/viewer.js', serve_viewer_js)
    app.router.add_get('/favicon.png', serve_icon)
    app.router.add_get('/favicon.ico', serve_icon)
    app.router.add_static('/libs/', str(script_path.parent / 'libs'))
    app.router.add_get('/status', status_handler)
    app.router.add_get('/audio_state', audio_state_handler)
    app.router.add_get('/ws', websocket_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    # Loopback only: the stream carries everything the viewer shows (file
    # contents, shell output, secrets in them).  Remote access goes through
    # an explicit SSH tunnel (ssh -L <port>:localhost:<port> ...), which
    # arrives here as a localhost connection; LAN hosts cannot reach it.
    site = web.TCPSite(runner, '127.0.0.1', LIM_PORT)
    await site.start()

    try:
        # The tokenized viewer URL, written before the ready marker so a
        # reader that waits for the marker (lim) always sees the finished
        # file.  Mode 0640 via chmod (umask-independent): owner + group read,
        # no others -- lim (the ai user) and the sharing user can read it,
        # other local users cannot (issue 8).
        base = os.environ.get('LIM_VIEWER_URL', '')
        if not base:
            base = 'http://localhost:%d/viewer.html' % LIM_PORT
        url_tmp = VIEWER_URL_PATH + '.tmp'
        # Create the temp file at 0640 from the start so it is never
        # world-readable, even for the instant before the chmod below
        # (umask here is 0002, so O_CREAT already yields 0640; the explicit
        # chmod keeps the final mode umask-independent either way).
        fd = os.open(url_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
        with os.fdopen(fd, 'w') as f:
            f.write(base + '#token=' + WS_TOKEN + '\n')
        os.chmod(url_tmp, 0o640)
        os.replace(url_tmp, VIEWER_URL_PATH)
        with open(os.path.join(LIM_CONFIG_DIR, "lim.server_ready"), 'w') as f:
            f.write(str(LIM_PORT))
        with open(os.path.join(LIM_CONFIG_DIR, "lim.server.pid"), 'w') as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

    # The event FIFO (lim.events, server -> lim): the turn-displayed
    # reply (see _turn_displayed_notify).  O_RDWR (as with lim.fifo):
    # the server always holds a write end, so the open succeeds at
    # startup even with no reader yet (on Linux an O_WRONLY open of a
    # readerless FIFO fails with ENXIO), and lim's read end only sees
    # EOF when the server dies (fail open to the prompt).  A write with
    # no reader (lim gone) raises EPIPE, which the notify swallows.
    # The fchmod is best effort and kept OUT of the open's try: aishare
    # re-owns the node to the sharing user, and an EPERM there must not
    # discard a working fd (a dead _events_fd swallows every reply and
    # lim's turn-end wait hangs until Ctrl+C).
    global _events_fd
    try:
        if not os.path.exists(EVENTS_PATH):
            os.mkfifo(EVENTS_PATH, 0o660)
        _events_fd = os.open(EVENTS_PATH, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        _events_fd = None
    else:
        try:
            os.fchmod(_events_fd, 0o660)
        except OSError:
            pass

    # The command FIFO (lim.cmds, browser -> lim): the viewer's audio
    # requests, relayed by _write_audio_request.  Same open contract.
    global _cmds_fd
    try:
        if not os.path.exists(CMDS_PATH):
            os.mkfifo(CMDS_PATH, 0o660)
        _cmds_fd = os.open(CMDS_PATH, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        _cmds_fd = None
    else:
        try:
            os.fchmod(_cmds_fd, 0o660)
        except OSError:
            pass

    # The FIFO -> consumer handoff (see _fifo_consumer), started before the
    # reader so nothing can be enqueued before a consumer exists.
    queue = asyncio.Queue()
    asyncio.ensure_future(_fifo_consumer(queue))

    # Run the pipe reader concurrently
    await broadcast_llm_stream(queue)

if __name__ == "__main__":
    asyncio.run(main())
