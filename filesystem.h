#ifndef FILESYSTEM_H
#define FILESYSTEM_H

#include "llama.h"
#include "output.h"
#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <functional>

// Fast file fingerprint (mtime:size) for cache validation without reading content.
std::string file_fingerprint(const std::string& path);

// --- Compact token-based save/restore ---
// Save format: LIM_SAVE_V3 git_sha=<40-hex> n_tokens=<N> n_checkpoints=<M> [session=<S>] [cwd=<dir>]\n<token_ids_as_int32_le><checkpoint_entries>
// The cwd field (absolute path, runs to end of line so spaces are
// handled) records the working directory the session was in; a restore
// chdirs back to it.  Absent in older save files, which restore without
// a chdir.
// Each checkpoint entry: <n_past as int32_le><prompt_len as uint16_le><prompt_bytes>
bool read_token_save(const std::string& save_path, std::vector<llama_token>& tokens);

struct PromptCheckpoint {
  int n_past;
  std::string prompt;
};

// V3 variant: includes prompt-return checkpoints for partial restore.
bool write_token_save_v3(const std::string& save_path, const std::vector<llama_token>& tokens,
                         const std::vector<PromptCheckpoint>& checkpoints,
                         int session_num = -1);
// Full contents of a V3 save file, read with a single open (the file is
// small -- 4 bytes per token plus prompt labels): the header fields
// (session number, cwd, git sha), the token sequence, and the prompt-
// return checkpoints.  The caller takes the data by move; nothing else
// needs the file afterwards.
struct SaveFile {
  std::vector<llama_token> tokens;
  std::vector<PromptCheckpoint> checkpoints;
  int session = -1;
  std::string cwd;
  std::string git_sha;
};
// Why read_save_file() returned false.  Oversized means the header named more
// tokens than the context can hold: the save is valid, it just cannot be
// restored here, so the caller reports it as such rather than as a corrupt
// file (tokens is the count the header named).
struct SaveReadFailure {
  enum Reason { Format, Oversized } reason = Format;
  std::size_t tokens = 0;
};

// failure: optional, filled in when the read is rejected (defaults to Format).
bool read_save_file(const std::string& save_path, SaveFile& sf,
                    SaveReadFailure* failure = nullptr);

// V1 cache: after a slow restore, auto-save the rebuilt KV cache for instant
// future restores.  Cache lives in $LIM_CACHE_DIR/<name>-<hash> (a relative
// value follows the working directory, as with a relaunch).
// The hash is content-based (SHA-256 of token data + model filename), so it
// survives save file renames and moves.  The name suffix is purely informational.
// File format: a "LIM_CACHE_V1 main_size=<N> mtp_size=<M>\n" header line (same
// key=value convention as the LIM_SAVE_V3 save file) followed by the raw
// llama_state_get_data() dumps -- main KV state (N bytes) and, when M > 0, the
// MTP mirror KV state (M bytes) so a fast restore can bring MTP back with it.
// Header-less files are rejected: the cache is disposable (it rebuilds on the
// next /save or slow restore) and a header-less entry carries no mirror state,
// so falling back to a slow re-decode (which rebuilds the mirror) beats a fast
// restore that silently drops MTP.
static constexpr const char* SAVE_EXT = ".save";

// ctx_mtp: when non-null, a mirror KV state in the cache (if present) is
// restored into this draft context; *mtp_loaded reports whether that happened
// (the caller keeps the mirror invalidated when it did not).
bool try_load_v1_cache(const std::string& save_path, const std::vector<llama_token>& tokens,
                       const std::string& model_path, struct llama_context* ctx,
                       struct llama_context* ctx_mtp = nullptr, bool* mtp_loaded = nullptr);
// Compute the content-based cache hash for a token sequence and model.
std::string cache_hash_for_save(const std::vector<llama_token>& tokens,
                                const std::string& model_path);
// After a successful restore or named save, persist the current KV cache.
// old_hash: if non-empty, the cache entry matching this hash is deleted first
// (it corresponds to the previous content of the save file).
// ctx_mtp: when non-null (MTP active and the mirror consistent), the MTP mirror
// KV state is persisted alongside the main KV in the same cache file, so a
// future fast restore can bring MTP back with it.
// Returns true on success (or if an equivalent cache entry already exists).
bool write_v1_cache(const std::string& save_path, const std::vector<llama_token>& tokens,
                    const std::string& model_path, struct llama_context* ctx,
                    const std::string& old_hash = "", struct llama_context* ctx_mtp = nullptr);
// Delete a save file and its associated fast restore cache entry (if any).
// Returns true if the save file was deleted.  Also returns the number of
// cache files removed via *cache_deleted (optional).
bool delete_save_and_cache(const std::string& save_path,
                           const std::string& model_path,
                           int* cache_deleted = nullptr);

// Append the .save extension if not already present.
std::string append_save_ext(std::string path);
// Prepend LIM_SAVE_DIR to relative paths (those not starting with '/').
// Absolute paths are returned unchanged.
std::string apply_save_dir(const std::string& path);

// --- aishare coordination ---
// While aishare re-shares a directory it suspends lim's exec_shell command
// trees so they cannot race its ownership and permission changes: over the
// Unix socket below it sends LOCK (new exec_shell calls wait on the in-
// memory gate, lim SIGSTOPs the recorded exec_shell process groups) and
// UNLOCK (the reverse), and stops the marker-carrying processes itself.
// The socket is authenticated server-side with the kernel-attested
// SO_PEERCRED uid of the peer, compared with the sharing user's uid
// (owner_uid, the owner of /home/$LIM_AI_USER -- (uid_t)-1 disables the
// protocol).  The record of live process groups lives in lim's memory (any
// file lim writes is writable by the LLM's own commands, so a file-based
// record could be emptied by an in-flight command to hide its own tree).
// See filesystem.cc.
void start_query_listener(uid_t owner_uid);
// At exit: stop the listener thread (it removes the socket if it bound
// one) and SIGTERM any exec_shell command trees still alive (orphaned
// background jobs do not outlive the session).
void cleanup_exec_shell_pgroups();

class FileSystemTools {
public:
  FileSystemTools();

  // Execute a shell command. Callbacks fire as output arrives, allowing
  // real-time streaming. on_open is called once before any output, on_chunk
  // per read(), and on_close after the command finishes (with the full result).
  std::string exec_shell(const std::string& command,
                         std::function<void()> on_open = nullptr,
                         std::function<void(const std::string&)> on_chunk = nullptr,
                         std::function<void(const std::string&)> on_close = nullptr);

  std::vector<std::map<std::string, std::string>> read_files(const std::vector<std::string>& paths);

  std::map<std::string, std::string> write_file(const std::string& path, const std::string& content);

  std::map<std::string, std::string> edit_file(const std::string& path, const std::string& old_str, const std::string& new_str);

  // Search for text with optional line range.
  // Returns map with keys: "content" (LLM-facing result), "match_count",
  // "actual_start", "actual_end" (for line-range mode), "error" (non-empty on failure).
  std::map<std::string, std::string> search_file(const std::string& path, const std::string& text, const std::string& begin_str = "", const std::string& end_str = "");

public:
  std::string _get_fullpath(const std::string& path);
};

// --- Consolidated Diagnostic Logging Function ---
// This function handles all diagnostic output to both session and log file
// Parameters:
//   - message: The diagnostic message to output
//   - logOnly: If true, only write to log file (not to session)
//   - debugOnly: If true, only output when LIM_DEBUG=1 environment variable is set
//   - tag: Optional tag to prepend to the message (e.g., "[Edit]")
void log_diagnostic(const std::string& message, bool logOnly = false, bool debugOnly = false,
                    const std::string& tag = "");

// Styled wrapper: outputs tool call diagnostics with .tool-label colors in the browser.
// Writes to chat_log, styled HTML to browser pipe, and plain text to stdout.
void log_tool_diagnostic(const std::string& message, bool debugOnly = false,
                         const std::string& tag = "");



// Global debug flag - declared in main.cc and used by other modules
extern bool is_debug;

// exec_shell truncation limit (in bytes) - declared in main.cc, configurable via LIM_EXEC_TRUNCATION
extern size_t exec_truncation_limit;

// Chat log file stream - declared in main.cc and used for all tool diagnostics.
// ChatLog (output.h) filters control characters so session logs stay plain text.
extern ChatLog chat_log;

#endif // FILESYSTEM_H
