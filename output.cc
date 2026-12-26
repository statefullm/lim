#include "output.h"
#include "parsers.h"
#include "tokens.h"
#include "network.h"
#include "server.h"
#include "signals.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>

using namespace std;

// --- Segment Constants ---
const char SEG_LLM_TEXT   = '\x02';  // LLM-generated text (rendered through marked)
const char SEG_HTML       = '\x04';  // Any other raw HTML (tool results, user input, dividers)
const char SEG_SPEED      = '\x05';  // Speed/context diagnostic for status bar
const char SEG_THINK      = '\x06';  // Think/reasoning block content
const char SEG_TURN_END   = '\x07';  // Generation complete signal for viewer
const char SEG_AUDIO      = '\x08';  // Audio output toggle (payload "on"/"off"/"pause"/"resume")
const char SEG_TURN_NOTIFY = '\x09'; // Turn-displayed request: the server
                                     // replies on lim.events once the turn's
                                     // last segment has reached the browser

// --- Browser Command Constants ---
// One byte per request on lim.cmds, the state absolute (never a flip): a
// repeat click or a second tab cannot leave lim and the viewer disagreeing
// about what was asked for.
const char SEG_AUDIO_CMD_ON  = '\x15';
const char SEG_AUDIO_CMD_OFF = '\x16';

// --- FIFO / Pipe Management ---
int pipe_fd = -1;
static string g_fifo_path;
const char* FIFO_PATH = nullptr;  // set in init_output_stream()

// The server -> lim event FIFO: the server writes one byte the moment a
// turn's last segment has been released to the browser (the request rides
// the main FIFO behind the turn's text, so its reply means the display
// caught up).  lim only reads (O_RDONLY); a stale node (server restart)
// reads as EOF, which fails open to the prompt.
int events_fd = -1;
static string g_events_path;

// The browser -> lim command FIFO: the server relays a viewer's audio
// request here (the viewer's only channel to lim).  Kept separate from
// lim.events, whose bytes are unambiguously the turn-displayed reply and
// are drained as stale on open -- a request mixed in there would either
// wake a wait early or be silently dropped.
int cmds_fd = -1;
static string g_cmds_path;

// --- Output Mode Control ---
bool g_browser_warning_suppressed = false;
bool g_stdout_ended_with_newline = true;  // Start assuming clean state (at prompt)

int get_output_mode() {
  if (g_browser_warning_suppressed) return 1;
  const char* env = getenv("LIM_OUTPUT");
  if (env == nullptr) return 2;  // Default: browser
  char* endp = nullptr;
  long val = strtol(env, &endp, 10);
  if (*endp != '\0') return 3;
  int mode = static_cast<int>(val);
  if (mode < 0 || mode > 3) return 3;
  return mode;
}

bool should_output_to_stdout() {
  int mode = get_output_mode();
  return mode == 1 || mode == 3;
}

bool should_output_to_browser() {
  int mode = get_output_mode();
  return mode == 2 || mode == 3;
}

bool should_output_think_blocks() {
  int mode = get_output_mode();
  return mode == 1 || mode == 2 || mode == 3;
}

// Clean-exit signal: the SEG_AUDIO "off" command -- the same command the
// in-session /audio off sends, so the server's single off path handles the
// exit (fail-open: release the held text unspoken, stop playback).  Audio
// is per-session: the next session starts off (lim asserts it at startup),
// so the exit just closes this session's gate.  atexit covers every clean
// exit path (/quit, /exit, SIGTERM graceful quit, EOF).
static void session_exit_signal() {
  if (pipe_fd >= 0 && should_output_to_browser()) {
    static const char exit_seg[] = "\x08off";
    pipe_write(exit_seg, sizeof(exit_seg) - 1);
  }
}

void init_output_stream() {
  // The FIFO and inter-process marker files live in LIM_CONFIG_DIR
  // (user-owned, under the user's home) so other local users cannot
  // pre-create them (issue 8).
  g_fifo_path = LIM_CONFIG_DIR + "/lim.fifo";
  FIFO_PATH = g_fifo_path.c_str();

  // The FIFO persists across sessions: it is owned by the persistent limServer
  // (which keeps its own fd open on this inode), so lim must never unlink it.
  // mkfifo is idempotent -- it only bootstraps the node on the first run after
  // a machine reboot, when nothing holds the inode yet.
  // Mode 0660 (owner + group ai, no others): both lim and limServer.py run
  // as LIM_AI_USER, and when LIM_CONFIG_DIR sits in an aishare-shared tree
  // the node is re-owned to the sharing user by aishare's chown -R, so
  // group rw is the access path in that case; other local users are
  // excluded by the missing others bits.
  mkfifo(FIFO_PATH, 0660);
  pipe_fd = open(FIFO_PATH, O_RDWR | O_NONBLOCK);
  if (pipe_fd >= 0) {
    // Best effort (EPERM once aishare has re-owned the node): fix existing
    // nodes created with a looser mode.
    fchmod(pipe_fd, 0660);
  }

  // The event FIFO (lim.events): opened non-blocking so startup never
  // waits for the server; leftover bytes (a previous lim's request, if
  // any survived) are dropped so a stale event can never satisfy a wait.
  // The read end opens ENXIO while no writer holds the node, so a lim
  // that starts before the server (the fresh-boot case: lim starts it on
  // demand) fails here and retries lazily in wait_prompt_ready.
  g_events_path = LIM_CONFIG_DIR + "/lim.events";
  mkfifo(g_events_path.c_str(), 0660);
  ensure_events_fd();

  // The command FIFO (lim.cmds): the viewer's audio requests.  Same
  // bootstrap; opened O_RDWR (see ensure_cmds_fd), so its reads never
  // depend on the server's lifecycle.
  g_cmds_path = LIM_CONFIG_DIR + "/lim.cmds";
  mkfifo(g_cmds_path.c_str(), 0660);
  ensure_cmds_fd();

  atexit(session_exit_signal);
}

// (Re)open the event FIFO read end.  A FIFO read end opens ENXIO while
// no writer holds the node, so this fails while the server is down and
// is retried on every wait: a lim that started before the server (the
// fresh-boot case: lim starts the server on demand, after this ran once
// at init) arms the prompt-deferral wait as soon as the server exists.
// Leftover bytes are dropped (as at init) so a stale event can never
// satisfy a wait; a byte written after the open but before the drop
// would be a reply to a wait that cannot yet be pending (no notify has
// been written), so the drop is safe.
int ensure_events_fd() {
  if (events_fd >= 0) return events_fd;
  events_fd = open(g_events_path.c_str(), O_RDONLY | O_NONBLOCK);
  if (events_fd >= 0) {
    fchmod(events_fd, 0660);
    char stale;
    while (read(events_fd, &stale, 1) > 0) { }
  }
  return events_fd;
}

// (Re)open the command FIFO (see the declaration).  The stale drain is what
// keeps a request left by a previous session -- or one the viewer sent while
// no lim was reading -- from firing in this one.
// O_RDWR, as for lim.fifo: lim never writes here, but holding a write end
// keeps the fd off EOF.  A FIFO read end whose writer has gone away is
// reported readable by poll (the read returns EOF), so an O_RDONLY fd
// outliving the server's exit would spin the prompt's pselect on it; with
// the write end held, a read reports only a request byte or EAGAIN whether
// or not the server is up.
int ensure_cmds_fd() {
  if (cmds_fd >= 0) return cmds_fd;
  cmds_fd = open(g_cmds_path.c_str(), O_RDWR | O_NONBLOCK);
  if (cmds_fd >= 0) {
    fchmod(cmds_fd, 0660);
    char stale;
    while (read(cmds_fd, &stale, 1) > 0) { }
  }
  return cmds_fd;
}

std::string poll_audio_request() {
  if (ensure_cmds_fd() < 0) return "";
  char c;
  string want;
  while (read(cmds_fd, &c, 1) > 0) {
    if (c == SEG_AUDIO_CMD_ON) want = "on";
    else if (c == SEG_AUDIO_CMD_OFF) want = "off";
  }
  return want;
}

static void ensure_pipe_open() {
  if (pipe_fd < 0) {
    pipe_fd = open(FIFO_PATH, O_RDWR | O_NONBLOCK);
  }
}

void pipe_write(const char* data, size_t len) {
  ensure_pipe_open();
  if (pipe_fd < 0) return;

  const size_t max_retries = 50;
  size_t offset = 0;
  unsigned int retry_count = 0;

  while (offset < len) {
    ssize_t res = write(pipe_fd, data + offset, len - offset);
    if (res > 0) {
      offset += static_cast<size_t>(res);
      retry_count = 0;  // Reset retry counter on successful write
    } else if (res < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        // FIFO buffer is full - wait for the reader to drain it.
        // Use poll() with a 5-second timeout instead of sleeping blindly.
        retry_count++;
        if (retry_count > max_retries) {
          // Give up after too many retries to avoid hanging forever.
          return;
        }

        struct pollfd pfd;
        pfd.fd = pipe_fd;
        pfd.events = POLLOUT;
        int poll_res = poll(&pfd, 1, 5000);  // 5-second timeout
        if (poll_res <= 0) {
          // Timeout or error - pipe reader may have disconnected.
          close(pipe_fd);
          pipe_fd = -1;
          return;
        }
      } else {
        // Real error (e.g., EPIPE, EBADF) - give up.
        close(pipe_fd);
        pipe_fd = -1;
        return;
      }
    }
  }
}

// --- HTML Escape Contract (sentinel tokens the viewer un-escapes) ---
// Sentinel-based escape: unlike the plain html_escape in session_utils.cc,
// this converts < > & into the sentinel tokens the viewer un-escapes.
// Note: backtick is NOT escaped -- only special in markdown (handled by
// marked), not HTML.
static string html_sentinel(const char* body) {
  return string(1, Tokens::HTML_SENTINEL_CHAR) + body + string(1, Tokens::HTML_SENTINEL_CHAR);
}

// One left-to-right pass building a reserved output, O(n) no matter how many
// specials the text has.  The recursive pre-existing-sentinel escape (the two
// escape_tag passes over the %lt% / %gt% tokens) is folded into the pass: at
// each '%' the sentinel body is checked after the HTML_ESCAPE_CHAR run and a
// match emits one more escape char.  Each escape pass is a fresh left-to-right
// scan that skips only the trailing '%' of its own matches (its resume point
// is past the token), so a sentinel's trailing '%' -- shared with the next
// occurrence's opening -- is still a candidate for the other pass, and the
// walk continues past it with that pass's verdict pending until some '%' no
// longer matches.  With 'remove_div_close', literal </div> is dropped first
// in its own pass (the reference's find+erase loop cost O(n) per removal):
// the drop happens before the sentinel checks because it joins the text
// across the removed span.
static string html_escape_sentinel(const string& input, bool remove_div_close) {
  const string sentinel_lt = html_sentinel("lt");
  const string sentinel_gt = html_sentinel("gt");
  const char sent = Tokens::HTML_SENTINEL_CHAR;
  const char esc = Tokens::HTML_ESCAPE_CHAR;

  string cleaned;
  const string* src = &input;
  if (remove_div_close) {
    cleaned.reserve(input.size());
    size_t i = 0;
    while (i < input.size()) {
      if (input.compare(i, 6, "</div>") == 0) { i += 6; continue; }
      cleaned += input[i++];
    }
    src = &cleaned;
  }
  const string& text = *src;
  const size_t n = text.size();

  auto lt_at = [&](size_t k) {
    return k + 3 <= n && text[k] == 'l' && text[k + 1] == 't' && text[k + 2] == sent;
  };
  auto gt_at = [&](size_t k) {
    return k + 3 <= n && text[k] == 'g' && text[k + 1] == 't' && text[k + 2] == sent;
  };
  auto esc_run = [&](size_t k) {
    size_t e = 0;
    while (k + e < n && text[k + e] == esc) e++;
    return e;
  };

  string out;
  out.reserve(n * 2 + 32);
  size_t i = 0;
  while (i < n) {
    const char c = text[i];
    if (c != sent && c != '&' && c != '<' && c != '>') { out += c; i++; continue; }
    if (c == '&') { out += "&amp;"; i++; continue; }
    if (c == '<') { out += sentinel_lt; i++; continue; }
    if (c == '>') { out += sentinel_gt; i++; continue; }
    // c == sent, reached by the main scan: a candidate for both passes.
    out += c;
    size_t e = esc_run(i + 1);
    size_t j = i + 1 + e;
    bool skip_lt_pass = false, skip_gt_pass = false;
    while (true) {
      const bool lt_match = !skip_lt_pass && lt_at(j);
      const bool gt_match = !skip_gt_pass && gt_at(j);
      if (lt_match || gt_match) {
        out.append(e + 1, esc);
        out += lt_match ? "lt" : "gt";
        out += sent;  // the sentinel's trailing '%'
        // A match consumes its trailing '%' for its own pass, but the other
        // escape pass is a fresh scan over every '%' and still sees it (each
        // pass only skips the trailing of its own matches), so the walk
        // continues with the other pass's verdict pending.
        skip_lt_pass = lt_match;
        skip_gt_pass = gt_match;
        i = j + 2;
        e = esc_run(i + 1);
        j = i + 1 + e;
      } else {
        i++;  // this '%' stays unescaped; the main scan resumes
        break;
      }
    }
  }
  return out;
}

void stream(const string& raw_token) {
  if (!should_output_to_browser()) return;

  // HTML-escape <, >, & so they render as text in the browser (the
  // sentinel-based recursive escape contract, mirroring parsers.cc),
  // dropping any literal closing div tag so model text cannot close the
  // output box.  fifo_safe first: model text carrying a wire prefix byte
  // (\x01-\x09, a tab in particular) would split the server's stream.
  string escaped = html_escape_sentinel(fifo_safe(raw_token), true);

  // Combine prefix + content into a single pipe_write to prevent the
  // Python FIFO reader from splitting them across separate WebSocket
  // messages (which would cause untagged content to leak as LLM text).
  string payload(1, SEG_LLM_TEXT);
  payload += escaped;
  pipe_write(payload.c_str(), payload.length());
}
void stream_html(const string& html) {
  if (!should_output_to_browser()) return;
  string payload(1, SEG_HTML);
  payload += fifo_safe(html);  // tool results / user text may carry tabs
  pipe_write(payload.c_str(), payload.length());
}

void stream_speed(const string& speed_text) {
  if (!should_output_to_browser()) return;
  string payload(1, SEG_SPEED);
  payload += speed_text;
  pipe_write(payload.c_str(), payload.length());
}

void stream_think(const string& text) {
  if (!should_output_to_browser() || text.empty()) return;
  // fifo_safe first: think content is where models emit tabs.
  string escaped = html_escape_sentinel(fifo_safe(text), false);
  string payload(1, SEG_THINK);
  payload += escaped;
  pipe_write(payload.c_str(), payload.length());
}

void stream_audio(const string& state) {
  if (!should_output_to_browser()) return;
  string payload(1, SEG_AUDIO);
  payload += state;
  pipe_write(payload.c_str(), payload.length());
}

// The shared wait body of the prompt-deferral waits: drop interrupts that
// arrived before the wait (their effects were already handled upstream --
// e.g. the generation-stop path -- or reset by the next turn), then poll
// the event FIFO and the interrupt pipe until a reply byte, an interrupt,
// EOF, or the local budget, and resolve: true when the interrupt pipe woke
// us (the wait was cancelled before the display caught up), false on a
// reply (it caught up), EOF/hangup (the server is gone), or budget expiry
// (fail open to the prompt).  The wait is woken only by a real event --
// the server's reply byte (the turn is displayed), a byte on the interrupt
// pipe (Ctrl+C / SIGTERM: the handler wrote it, possibly on a worker
// thread), or EOF/hangup (the server is gone -- fail open to the prompt).
// It is locally bounded (LIM_DISPLAYED_TIMEOUT, the same 120 s as the
// server's backstop -- the server may run with a different value, so read
// lim's own environment): a wedged server or browser path must never hold
// the prompt for good, so poll in cycles with the remaining budget as the
// timeout and fail open on expiry.  EINTR from an unrelated signal (e.g.
// SIGCHLD) is not an event: re-block with the remaining budget, unless its
// handler already asked for the prompt.
static bool poll_prompt_ready() {
  char c;

  // Drop interrupts that arrived before the wait (their effects were
  // already handled upstream -- e.g. the generation-stop path -- or
  // reset by the next turn).
  while (read(g_interrupt_pipe[0], &c, 1) > 0) { }

  static const int displayed_timeout_sec = [] {
    const char* env = getenv("LIM_DISPLAYED_TIMEOUT");
    if (env == nullptr || *env == '\0') return 120;
    const int v = atoi(env);
    return (v >= 1) ? v : 120;
  }();
  using clock = std::chrono::steady_clock;
  const auto deadline =
      clock::now() + std::chrono::seconds(displayed_timeout_sec);
  pollfd pfds[2];
  pfds[0].fd = events_fd;
  pfds[0].events = POLLIN;
  pfds[1].fd = g_interrupt_pipe[0];
  pfds[1].events = POLLIN;
  const int nfds = (g_interrupt_pipe[0] >= 0) ? 2 : 1;
  int r;
  while (true) {
    const auto now = clock::now();
    if (now >= deadline) return false;  // budget expired: fail open
    const int ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - now).count();
    r = poll(pfds, nfds, ms);
    if (r < 0) {
      if (errno != EINTR) return false;  // real error: fail open to the prompt
      // EINTR with a latched interrupt: the wait was cancelled by it.
      if (stop_generation != 0 || g_quit_requested != 0) return true;
      continue;  // an unrelated signal: re-block, budget intact
    }
    if (r > 0) break;  // an event; r == 0 is the budget -- expiry above
  }
  // True when the interrupt pipe woke us (Ctrl+C / SIGTERM during the
  // wait): the server's reply, had it come, would have landed first in
  // the same poll, so an interrupt wake means the wait was cancelled
  // before the turn was fully released.
  const bool interrupted =
      (nfds == 2) && (pfds[1].revents & POLLIN);
  if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
    ssize_t n = read(events_fd, &c, 1);
    if (n <= 0) return interrupted;  // EOF (or error): the server is gone
  }
  // Interrupt pipe: drain so a stale byte cannot satisfy a later wait.
  while (read(g_interrupt_pipe[0], &c, 1) > 0) { }
  return interrupted;
}

// The shared body of the display waits (wait_prompt_ready /
// wait_display_synced): drop a stale reply left by a cancelled wait -- a
// Ctrl+C that ends one leaves its request in flight, and the server's
// later reply would otherwise satisfy this wait's poll before its own can
// -- drained BEFORE the request is written, so this wait's own reply can
// never be among the dropped bytes (the server cannot have answered a
// request not yet written).  The request then rides the main FIFO behind
// the item that triggers it: when the server's in-order consumer dequeues
// it, that item has already been processed, and the consumer answers with
// one byte on lim.events, which wakes the poll.
static bool write_request_and_poll(const string& request) {
  if (!should_output_to_browser() || ensure_events_fd() < 0) return false;

  char c;
  while (read(events_fd, &c, 1) > 0) { }
  pipe_write(request.data(), request.size());

  return poll_prompt_ready();
}

bool wait_prompt_ready() {
  return write_request_and_poll(string(1, SEG_TURN_NOTIFY));
}

// The mid-turn display sync (LIM_TTS_SYNC).  The request is an audio
// control rather than a segment type of its own: nothing along the wire
// renders it, and \x08 sits inside the range fifo_safe sanitizes, so model
// text cannot forge one.  The server queues it behind whatever it still
// holds -- the open paragraph ahead of it goes out as a final paragraph --
// and answers once the browser has displayed everything released so far.
bool wait_display_synced() {
  // Fail open when no page can answer (g_sync_clients, read from the /status
  // check that runs each turn): a request then sits unanswered until the
  // bound expires, stalling every call for the length of a narration nobody
  // is going to hear.
  if (g_sync_clients <= 0) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      diag("LIM_TTS_SYNC: no browser page can answer a display-sync request "
           "(restart the browser server and reload the viewer); tool calls "
           "will not wait for the audio.", "\033[33m");
    }
    return false;
  }
  return write_request_and_poll(string(1, SEG_AUDIO) + "sync");
}

bool wait_prompt_inflight() {
  if (!should_output_to_browser() || ensure_events_fd() < 0) return false;

  char c;

  // The request is already in flight: the wait cancelled by Ctrl+C left
  // its SEG_TURN_NOTIFY in the main FIFO behind the held remainder, and
  // the server answers it when the re-spoken remainder reaches the
  // browser.  A second request would re-arm the server's turn pairing
  // after it has resolved (the browser reports a turn once), leaving a
  // stale backstop reply that could wake a later wait early -- the same
  // desync, deferred.  The drain is NOT a resolution check: after a
  // muted turn the only byte that can be here is the pause's own stale
  // resolution (a genuine display reply cannot be in flight -- the gate
  // was closed, so the browser could not have displayed the held
  // remainder); it is dropped so it cannot satisfy the poll below,
  // which then waits for the server's re-armed reply (the resume
  // re-arms the turn's display wait, written when the re-spoken
  // remainder's last paragraph reaches the browser -- the server's
  // backstop bounds it).
  while (read(events_fd, &c, 1) > 0) { }

  return poll_prompt_ready();
}
