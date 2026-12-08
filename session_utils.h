#ifndef SESSION_UTILS_H
#define SESSION_UTILS_H

#include "llama.h"
#include "common.h"
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>

// Default context window size (KV-cache token capacity).
// Override at runtime with LIM_CTX.
static constexpr int LIM_DEFAULT_CTX = 262144;

// HTML escape special characters
std::string html_escape(const std::string& s);

// HTML-escape text for browser display, converting literal newlines to <br>
std::string html_escape_for_browser(const std::string& s);

// Log a batch of tokens with a label (no-op if debug disabled or token_log not open)
void log_tokens(const std::string& label, const std::vector<llama_token>& toks, llama_context* ctx);

// Advance a session number past existing log files in LIM_LOG_DIR (the
// first-free rule of the startup scan): returns the first N >= from for
// which <LIM_LOG_DIR>/<N> does not exist.  Used at startup and whenever
// the process cwd (and thus the relative log directory) changes, so a
// number assigned in one directory never reuses a historical session
// number of another.
int next_free_log_index(int from);

// Open the chat/token/TPS log files for the given session index.
// Returns false if the chat log could not be opened.
bool open_session_logs(int idx);

// Canonical home directory of $LIM_AI_USER, set once at startup (main.cc)
// from the account's passwd entry (getpwuid(getuid())->pw_dir). This is the
// root lim's working directory must stay within: enforced at startup and on
// every /cd and /load chdir.
extern std::string g_home_dir;

// Returns true iff 'path' canonicalizes (via realpath, so symlinks and
// relative forms resolve) to g_home_dir or a subdirectory of it. Both sides
// are canonicalized so a symlinked home, or a symlink under the home that
// points outside it, cannot fool the check. Fails closed: a path that cannot
// be canonicalized (missing dir, broken symlink), or an unset g_home_dir, is
// rejected.
bool path_within_home(const std::string& path);

// Strip all occurrences of given tags from a string
void strip_tags(std::string& str, const std::vector<std::string>& tags);

extern bool honest_speed;

// Pick the speed-diagnostic denominator, shared by the turn-end diagnostic
// (diag_speed) and the mid-generation status bar update: the sample window
// (first to last token, matching llama-cli's "Generation: X t/s") in
// benchmark mode, or the full wall-clock span when honest_speed.
inline double speed_denominator(double wall, double window) {
  return (!honest_speed && window > 0.0) ? window : wall;
}

// Format the context-position string: "45678 (51%)". Shared by the status-bar
// speed string and the first-turn / clear / restore / undo diagnostics.
inline std::string context_pos(size_t n_tokens, int n_ctx) {
  int pct = (n_ctx > 0) ? (int)((n_tokens / (double)n_ctx) * 100.0) : 0;
  return std::to_string(n_tokens) + " (" + std::to_string(pct) + "%)";
}

// Format the compact speed + context string shown in the browser status bar:
// "123 t/s | 45678 (51%)". Shared by the turn-end diagnostic and the
// mid-generation status update.
inline std::string format_speed_ctx(int speed_tps, int n_past, int n_ctx) {
  return std::to_string(speed_tps) + " t/s | " + context_pos(n_past, n_ctx);
}

// Speed/context diagnostic. Always writes the TPS log line and (when browser
// output is on) updates the browser status bar. With to_stdout, also prints
// the bracketed line to stdout and the chat log -- used for the once-per-turn
// diagnostic at the >>> prompt; mid-chain / mid-generation updates pass false.
// The denominator is the sample+sync window (matching llama-cli's
// "Generation: X t/s") unless honest_speed, in which case it is the full
// wall-clock elapsed time.
void diag_speed(int n_past, int n_ctx, int t_count, double elapsed, double decode_time = 0.0, bool to_stdout = false);

// Print a restore diagnostic message
void diag_restore(const std::string& path, int token_count);

// Strip an optional trailing " --checkpoints" flag from a /load-style
// argument (shared by CLI restore validation in main.cc and /load parsing
// in session.cc so the two can never drift apart).
// Returns true if the flag was present and removed.
bool strip_checkpoints_flag(std::string& arg);

// Announce a session to the terminal and chat log.
// is_launch=true (startup): terminal shows only the /help tip (the session
// number is not final yet -- a /load may re-base it).
// is_launch=false (deferred, /reincarnate): terminal shows "Session #N started".
// The chat log always records the session number.
void announce_new_session(int session_num, bool is_launch = false);

// Get the current git HEAD SHA (40 hex chars), or "" if not in a repo / git missing.
std::string get_git_head_sha();

// Check git HEAD against saved SHA; inject warning if mismatched.
// The note is decoded into the KV cache and appended to restored_tokens so
// both stay consistent (skipped if it does not fit in the remaining context).
// n_batch bounds the decode chunks. Returns true if there was a mismatch.
bool check_git_head_on_restore(const std::string& saved_sha,
                               llama_context* ctx, common_batch& batch, int& n_past,
                               std::vector<llama_token>& restored_tokens, int n_batch);

// Print a session-restored diagnostic (with optional git SHA)
void diag_session_restored(int session_num, size_t n_tokens, int n_ctx, const std::string& git_short = "");

// Format the context percentage string: "(49%)"
inline std::string context_pct(size_t n_tokens, int n_ctx) {
  if (n_ctx <= 0) return "";
  int pct = (int)((n_tokens * 100) / n_ctx);
  return "(" + std::to_string(pct) + "%)";
}

inline int round_int(double d) { return (int)(d + 0.5); }

#endif // SESSION_UTILS_H

