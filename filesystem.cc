#include "filesystem.h"
#include "session.h"
#include "output.h"
#include "parsers.h"
#include "session_utils.h"  // For html_escape
#include "tokens.h"
#include "network.h"  // For process_pdf_with_docling and base64_encode
#include "signals.h"
#include <iostream>
#include <sstream>
#include <iomanip>
#include <fstream>
#include <sys/stat.h>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/inotify.h>
#include <poll.h>
#include <pwd.h>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits.h>
#include <climits>
#include <csignal>
#include <openssl/evp.h>

using namespace std;
using namespace Tokens;

// Forward declarations for globals in main.cc
extern std::ofstream tps_log;

// Return "mtime:size" fingerprint for a file, or empty string on error.
// Uses _get_fullpath to resolve relative paths consistently with how files
// are actually read.
string file_fingerprint(const string& path) {
  FileSystemTools fs;
  struct stat st;
  if (stat(fs._get_fullpath(path).c_str(), &st) != 0) return "";
  ostringstream oss;
  oss << st.st_mtime << ":" << st.st_size;
  return oss.str();
}

// --- Save file header keys ---
// Each string appears once; len is derived at compile time via STR.
#define STR(name, ...) { name, (int)(sizeof(name) - 1), __VA_ARGS__ }
static const struct HeaderKey {
  const char* name;
  int len;
} header_keys[] = {
  STR("LIM_SAVE_V3 "),       // 0
  STR("n_tokens="),          // 1
  STR("n_checkpoints="),     // 2
  STR("session="),           // 3
  STR("cwd="),               // 4
};
#undef STR

static constexpr int HDR_MAGIC         = 0;
static constexpr int HDR_N_TOKENS      = 1;
static constexpr int HDR_N_CHECKPOINTS = 2;
static constexpr int HDR_SESSION       = 3;
static constexpr int HDR_CWD           = 4;

// --- Compact token-based save/restore ---
// Save format: LIM_SAVE_V3 git_sha=<40-hex> n_tokens=<N> n_checkpoints=<M> [session=<S>] [cwd=<dir>]\n<token_ids_as_int32_le><checkpoint_offsets_as_int32_le>
// cwd is last and its value runs to the end of the line (absolute paths may
// contain spaces); it is absent in save files written before it existed.

// The largest token count a save file may name: the context window (the
// KV-cache capacity a restore decodes the saved tokens into). A save naming
// more tokens than the context can hold can never be restored, so reject it --
// this also bounds the token/checkpoint allocation on load so a crafted header
// cannot force a multi-terabyte resize/reserve (bad_alloc).  Reads LIM_CTX
// like main.cc, falling back to the default.
static size_t max_save_tokens() {
  long n_ctx = LIM_DEFAULT_CTX;
  if (const char* env = getenv("LIM_CTX")) {
    long v = atol(env);
    if (v > 0) n_ctx = v;
  }
  return static_cast<size_t>(n_ctx);
}

// Parse a V3 header line. Returns false if format is invalid.
// On success, fills *out_n_tokens and optionally *out_n_checkpoints,
// *out_session, and *out_cwd.
static bool parse_v3_header(const string& header_str, size_t* out_n_tokens,
                            size_t* out_n_checkpoints = nullptr,
                            int* out_session = nullptr,
                            string* out_cwd = nullptr) {
  // Validate magic prefix
  if (header_str.substr(0, header_keys[0].len) != header_keys[0].name) return false;

  // Parse n_tokens= (required)
  size_t pos = header_str.find(header_keys[1].name);
  if (pos == string::npos) return false;
  string val = header_str.substr(pos + header_keys[1].len);
  { size_t sp = val.find(' '); if (sp != string::npos) val.resize(sp); }
  *out_n_tokens = std::stoull(val);

  // Parse n_checkpoints= (optional)
  if (out_n_checkpoints) {
    pos = header_str.find(header_keys[2].name);
    if (pos == string::npos) return false;
    val = header_str.substr(pos + header_keys[2].len);
    { size_t sp = val.find(' '); if (sp != string::npos) val.resize(sp); }
    *out_n_checkpoints = std::stoull(val);
  }

  // Parse session= (optional; absent in older save files)
  if (out_session) {
    pos = header_str.find(header_keys[3].name);
    if (pos != string::npos) {
      val = header_str.substr(pos + header_keys[3].len);
      { size_t sp = val.find(' '); if (sp != string::npos) val.resize(sp); }
      *out_session = std::stoi(val);
    } else {
      *out_session = -1; // No session number in this save file
    }
  }

  // Parse cwd= (optional; last field, value runs to end of line)
  if (out_cwd) {
    pos = header_str.find(header_keys[HDR_CWD].name);
    if (pos != string::npos) {
      *out_cwd = header_str.substr(pos + header_keys[HDR_CWD].len);
    } else {
      *out_cwd = ""; // Save predates the cwd field
    }
  }

  return true;
}

// Read the newline-terminated header line of an open save file (from the
// current position) into 'header'.  Returns false when the line is not
// complete (EOF or the cap hit before the newline).
static bool read_header_line(FILE* fp, string& header) {
  // The line length is data-dependent (the cwd field can be up to PATH_MAX),
  // so read dynamically. The cap guards against a corrupt file with no
  // newline (without it we'd slurp the entire token payload).
  header.clear();
  constexpr size_t max_len = PATH_MAX + 256;
  int c;
  while (header.size() < max_len && (c = fgetc(fp)) != EOF && c != '\n') {
    header += static_cast<char>(c);
  }
  return c == '\n';
}

bool read_token_save(const string& save_path, vector<llama_token>& tokens) {
  FILE* fp = fopen(save_path.c_str(), "rb");
  if (!fp) return false;

  string header_str;
  if (!read_header_line(fp, header_str)) { fclose(fp); return false; }

  size_t num_tokens = 0;
  bool parsed;
  try {
    parsed = parse_v3_header(header_str, &num_tokens);
  } catch (...) {
    parsed = false;  // Malformed numeric field -- treat as invalid format.
  }
  // A save naming more tokens than the context can hold is corrupt/crafted:
  // reject it (it could never restore) before the resize below.
  if (!parsed || num_tokens > max_save_tokens()) { fclose(fp); return false; }

  try {
    tokens.resize(num_tokens);
  } catch (...) { tokens.clear(); fclose(fp); return false; }
  if (num_tokens > 0) {
    // The cursor sits right after the header line: the tokens follow it.
    size_t n_read = fread(tokens.data(), sizeof(llama_token), num_tokens, fp);
    fclose(fp);
    if (n_read != num_tokens) {
      tokens.clear();
      return false;
    }
  } else {
    fclose(fp);
  }
  return true;
}

// --- V3 save: includes prompt-return checkpoints for partial restore ---

bool write_token_save_v3(const string& save_path, const vector<llama_token>& tokens,
                         const vector<PromptCheckpoint>& checkpoints,
                         int session_num) {
  string sha = get_git_head_sha();

  // Header: "LIM_SAVE_V3 git_sha=<sha> n_tokens=<N> n_checkpoints=<M> session=<S> cwd=<dir>\n"
  string header = string(header_keys[0].name) + "git_sha=" + sha +
    " " + header_keys[1].name + std::to_string(tokens.size()) +
    " " + header_keys[2].name + std::to_string(checkpoints.size());
  if (session_num >= 0) {
    header += string(" ") + header_keys[3].name + std::to_string(session_num);
  }
  // Record the working directory so a restore can return to it (the
  // system prompt baked into the saved tokens claims it).  cwd is the
  // last header field; omitted if it can't be determined (e.g., the
  // launch directory was deleted), which restores as a pre-cwd save.
  {
    char cwd_buf[PATH_MAX];
    if (getcwd(cwd_buf, sizeof(cwd_buf)) != nullptr) {
      header += string(" ") + header_keys[HDR_CWD].name + cwd_buf;
    }
  }
  header += "\n";

  FILE* fp = fopen(save_path.c_str(), "wb");
  if (!fp) return false;

  if (fwrite(header.data(), 1, header.size(), fp) != header.size()) { fclose(fp); return false; }
  if (!tokens.empty()) {
    size_t written = fwrite(tokens.data(), sizeof(llama_token), tokens.size(), fp);
    if (written != tokens.size()) { fclose(fp); return false; }
  }
  // Append checkpoint entries: <n_past as int32><prompt_len as uint16><prompt_bytes>
  static const string PROMPT_TRUNC_MARKER = "...[truncated]";
  for (const auto& cp : checkpoints) {
    int32_t pos = static_cast<int32_t>(cp.n_past);
    if (fwrite(&pos, sizeof(int32_t), 1, fp) != 1) { fclose(fp); return false; }
    // The uint16 length field caps labels at 65,535 bytes: truncate beyond
    // that with a visible marker rather than silently cutting.  Labels are
    // display-only (the /undo list caps at 120 chars, so only the full-text
    // readline history shows the marker).
    string prompt = cp.prompt;
    if (prompt.size() > UINT16_MAX) {
      prompt.replace(UINT16_MAX - PROMPT_TRUNC_MARKER.size(), string::npos, PROMPT_TRUNC_MARKER);
    }
    uint16_t plen = static_cast<uint16_t>(prompt.size());
    if (fwrite(&plen, sizeof(uint16_t), 1, fp) != 1) { fclose(fp); return false; }
    if (plen > 0) {
      size_t written = fwrite(prompt.data(), 1, plen, fp);
      if (written != plen) { fclose(fp); return false; }
    }
  }
  // Flush TPS log so it's consistent with the save point
  tps_log.flush();

  bool ok = fflush(fp) == 0 && fclose(fp) == 0;
  return ok;
}

bool read_save_file(const string& save_path, SaveFile& sf, SaveReadFailure* failure) {
  if (failure) *failure = SaveReadFailure();  // default: Format
  FILE* fp = fopen(save_path.c_str(), "rb");
  if (!fp) return false;

  string header;
  if (!read_header_line(fp, header)) { fclose(fp); return false; }

  size_t num_tokens = 0, num_checkpoints = 0;
  int session = -1;
  string cwd;
  bool parsed;
  try {
    parsed = parse_v3_header(header, &num_tokens, &num_checkpoints, &session, &cwd);
  } catch (...) {
    parsed = false;  // Malformed numeric field -- treat as invalid format.
  }
  if (!parsed) { fclose(fp); return false; }
  // A save naming more tokens than the context can hold is not a corrupt file
  // but an oversized session, which the caller reports as such; reject it here
  // all the same, before the resize/reserve below (which would otherwise throw
  // bad_alloc on a crafted count).
  if (num_tokens > max_save_tokens()) {
    if (failure) { failure->reason = SaveReadFailure::Oversized; failure->tokens = num_tokens; }
    fclose(fp);
    return false;
  }
  if (num_checkpoints > max_save_tokens()) { fclose(fp); return false; }

  // git_sha is the first header field (parse_v3_header only validates the
  // magic); absent or empty for saves written without it.
  const char* k = "git_sha=";
  size_t pos = header.find(k);
  if (pos != string::npos) {
    pos += std::strlen(k);
    while (pos < header.size() && header[pos] != ' ') sf.git_sha += header[pos++];
  }
  sf.session = session;
  sf.cwd = std::move(cwd);

  // The cursor sits right after the header line: the token block follows.
  try {
    sf.tokens.resize(num_tokens);
  } catch (...) { fclose(fp); sf.tokens.clear(); return false; }
  if (num_tokens > 0 &&
      fread(sf.tokens.data(), sizeof(llama_token), num_tokens, fp) != num_tokens) {
    fclose(fp);
    sf.tokens.clear();
    return false;
  }

  // Checkpoint entries: <n_past as int32_le><prompt_len as uint16_le><prompt_bytes>
  try {
    sf.checkpoints.reserve(num_checkpoints);
  } catch (...) { fclose(fp); sf.checkpoints.clear(); return false; }
  for (size_t i = 0; i < num_checkpoints; i++) {
    int32_t pos32;
    uint16_t plen;
    if (fread(&pos32, sizeof(int32_t), 1, fp) != 1) { fclose(fp); return false; }
    if (fread(&plen, sizeof(uint16_t), 1, fp) != 1) { fclose(fp); return false; }
    string prompt;
    if (plen > 0) {
      prompt.resize(plen);
      if (fread(prompt.data(), 1, plen, fp) != plen) { fclose(fp); return false; }
    }
    sf.checkpoints.push_back({static_cast<int>(pos32), std::move(prompt)});
  }
  fclose(fp);
  return true;
}

// --- V1 Cache: auto-cached KV cache for instant restores ---

#include <array>
#include <ctime>
#include <dirent.h>

static std::string sha256_hex(const std::string& data) {
  std::array<uint8_t, EVP_MAX_MD_SIZE> hash;
  unsigned int hash_len = 0;

  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  if (!ctx) return "";

  if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
      EVP_DigestUpdate(ctx, data.data(), data.size()) == 1 &&
      EVP_DigestFinal_ex(ctx, hash.data(), &hash_len) == 1) {
    EVP_MD_CTX_free(ctx);
  } else {
    EVP_MD_CTX_free(ctx);
    return "";
  }

  std::ostringstream oss;
  for (unsigned int i = 0; i < hash_len; i++)
    oss << std::hex << std::setfill('0') << std::setw(2) << (int)hash[i];
  return oss.str();
}

static std::string get_cache_dir_internal() {
  // LIM_CACHE_DIR relative to the current cwd (a relative value follows the
  // working directory, as with a relaunch); ensure it exists.
  std::string dir = LIM_CACHE_DIR;
  mkdir(dir.c_str(), 0755);
  return dir;
}

// Resolve LIM_CACHE_DIR against the save file's directory rather than the
// process cwd.  A relative cache dir was written relative to the save's
// location, so a restore must look there even if the process cwd differs
// (e.g., a /load from another directory before the chdir takes effect).
// An absolute LIM_CACHE_DIR is returned as-is.
static std::string get_cache_dir_for_save(const std::string& save_path) {
  if (!LIM_CACHE_DIR.empty() && LIM_CACHE_DIR[0] == '/') return LIM_CACHE_DIR;
  // Extract the directory component of save_path (e.g., "/a/b/c.save" -> "/a/b").
  size_t slash = save_path.rfind('/');
  std::string base_dir = (slash == std::string::npos) ? "." : save_path.substr(0, slash);
  std::string dir = base_dir + "/" + LIM_CACHE_DIR;
  mkdir(dir.c_str(), 0755);
  return dir;
}

std::string append_save_ext(std::string path) {
  if (path.size() < std::strlen(SAVE_EXT) ||
      path.compare(path.size() - std::strlen(SAVE_EXT), std::strlen(SAVE_EXT), SAVE_EXT) != 0) {
    path += SAVE_EXT;
  }
  return path;
}

std::string apply_save_dir(const std::string& path) {
  if (!path.empty() && path[0] == '/') return path;
  return LIM_SAVE_DIR + "/" + path;
}

static std::string model_identifier(const std::string& model_path) {
  // Use just the filename. Qwen3.6-27B-UD-Q5_K_XL.gguf is already a unique
  // enough identifier -- encodes model, size, and quantization.
  size_t slash = model_path.rfind('/');
  return slash != std::string::npos ? model_path.substr(slash + 1) : model_path;
}

// Compute content-based cache key: SHA-256 of (raw token bytes + model filename),
// truncated to 12 hex characters.  This survives save file renames and moves.
static std::string cache_hash(const std::vector<llama_token>& tokens,
                              const std::string& model_path) {
  std::string combined;
  combined.reserve(tokens.size() * sizeof(llama_token) + model_identifier(model_path).size() + 1);
  combined.append(reinterpret_cast<const char*>(tokens.data()),
                  tokens.size() * sizeof(llama_token));
  combined += '|';
  combined += model_identifier(model_path);
  return sha256_hex(combined).substr(0, 12);
}

std::string cache_hash_for_save(const std::vector<llama_token>& tokens,
                                const std::string& model_path) {
  return cache_hash(tokens, model_path);
}

// Extract the save file basename without directory path or .save extension.
// Used as the human-readable prefix in cache filenames: $LIM_CACHE_DIR/<name>-<hash>
static std::string save_file_name(const std::string& save_path) {
  size_t slash = save_path.rfind('/');
  std::string base = slash != std::string::npos ? save_path.substr(slash + 1) : save_path;
  if (base.size() >= std::strlen(SAVE_EXT) && base.compare(base.size() - std::strlen(SAVE_EXT), std::strlen(SAVE_EXT), SAVE_EXT) == 0) {
    base.resize(base.size() - std::strlen(SAVE_EXT));
  }
  return base;
}

// Build the cache filename: <name>-<hash>.  The name is purely informational;
// the hash suffix encodes content + model for correctness.
static std::string cache_filename(const std::string& save_path,
                                  const std::vector<llama_token>& tokens,
                                  const std::string& model_path) {
  return save_file_name(save_path) + "-" + cache_hash(tokens, model_path);
}

// Scan $LIM_CACHE_DIR/ and return the full paths of all entries whose names
// end with 'suffix' (e.g., "-<hash>").  Empty if the directory can't be opened.
static std::vector<std::string> find_cache_files(const std::string& suffix,
                                                  const std::string& dir = "") {
  std::vector<std::string> matches;
  std::string cache_dir = dir.empty() ? get_cache_dir_internal() : dir;

  DIR* d = opendir(cache_dir.c_str());
  if (!d) return matches;

  struct dirent* entry;
  while ((entry = readdir(d)) != nullptr) {
    std::string fname = entry->d_name;
    if (fname.size() > suffix.size() &&
        fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
      matches.push_back(cache_dir + "/" + fname);
    }
  }
  closedir(d);
  return matches;
}

// Scan a cache directory and return the full paths of all entries whose names
// start with 'prefix' (e.g., "<save-name>-").  Empty if the directory can't
// be opened.
static std::vector<std::string> find_cache_files_by_prefix(const std::string& prefix,
                                                           const std::string& dir = "") {
  std::vector<std::string> matches;
  std::string cache_dir = dir.empty() ? get_cache_dir_internal() : dir;

  DIR* d = opendir(cache_dir.c_str());
  if (!d) return matches;

  struct dirent* entry;
  while ((entry = readdir(d)) != nullptr) {
    std::string fname = entry->d_name;
    if (fname.compare(0, prefix.size(), prefix) == 0) {
      matches.push_back(cache_dir + "/" + fname);
    }
  }
  closedir(d);
  return matches;
}

// V1 cache file format (current): a newline-terminated key=value header line
// followed by two raw llama_state_get_data() blobs (main KV, then MTP mirror
// KV):
//   LIM_CACHE_V1 main_size=<N> mtp_size=<M>\n
//   <main KV state, N bytes><mtp mirror KV state, M bytes>
// The main KV is always present; the mirror is present only when the session
// had MTP enabled and its mirror was consistent at save time (mtp_size == 0
// otherwise, e.g. a non-MTP save).  Files without the magic are old format
// (pre-header raw blobs): this binary can never load them, so they are
// deleted on encounter.  The cache is disposable and header-less entries
// carry no mirror state -- a header-less hit would silently drop MTP, so the
// restore falls back to a slow re-decode that rebuilds the mirror.
static constexpr const char* CACHE_MAGIC = "LIM_CACHE_V1 ";

// Parse the cache header line; false when the magic or a size field is absent.
static bool parse_cache_header(const std::string& header,
                               uint64_t* out_main_size, uint64_t* out_mtp_size) {
  if (header.size() < strlen(CACHE_MAGIC) ||
      header.compare(0, strlen(CACHE_MAGIC), CACHE_MAGIC) != 0) return false;
  auto parse_field = [&header](const char* key, uint64_t* out) -> bool {
    size_t pos = header.find(key);
    if (pos == std::string::npos) return false;
    std::string val = header.substr(pos + strlen(key));
    size_t sp = val.find(' ');
    if (sp != std::string::npos) val.resize(sp);
    try { *out = std::stoull(val); } catch (...) { return false; }
    return true;
  };
  return parse_field("main_size=", out_main_size) && parse_field("mtp_size=", out_mtp_size);
}

// Read the header line (up to the first newline) of a cache file without
// loading the multi-GB payload.
static bool read_cache_header_line(const std::string& path, std::string& header) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) return false;
  char head[512];
  size_t n = fread(head, 1, sizeof(head), fp);
  fclose(fp);
  size_t nl = std::string::npos;
  for (size_t i = 0; i < n; i++) {
    if (head[i] == '\n') { nl = i; break; }
  }
  if (nl == std::string::npos) return false;
  header.assign(head, nl);
  return true;
}

// Read a whole file into buf.  NOTE: ftell leaves the cursor at EOF, so rewind
// before fread -- omitting the rewind reads zero bytes and silently rejects
// every cache entry (which used to skip the fast path entirely).
static bool read_file_buf(const std::string& path, std::vector<uint8_t>& buf) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) return false;
  fseek(fp, 0, SEEK_END);
  long fsize = ftell(fp);
  if (fsize <= 0) { fclose(fp); return false; }
  buf.resize(static_cast<size_t>(fsize));
  rewind(fp);
  bool ok = fread(buf.data(), 1, buf.size(), fp) == buf.size();
  fclose(fp);
  return ok;
}

bool try_load_v1_cache(const std::string& save_path, const std::vector<llama_token>& tokens,
                       const std::string& model_path, struct llama_context* ctx,
                       struct llama_context* ctx_mtp, bool* mtp_loaded) {
  if (mtp_loaded) *mtp_loaded = false;
  std::string hash = cache_hash(tokens, model_path);
  std::string cache_dir = get_cache_dir_for_save(save_path);

  // Look for any file ending with -<hash>. All matches share the same
  // content+model hash, so the first one that loads is valid.
  for (const auto& cache_path : find_cache_files("-" + hash, cache_dir)) {
    std::vector<uint8_t> file;
    if (!read_file_buf(cache_path, file)) {
      diag("V1 cache: cannot read " + cache_path + " -- skipping entry", "\033[33m");
      continue;
    }

    // Split off the header line (short; only the file head is scanned for the
    // terminating newline) from the binary state payload that follows.  Files
    // without the magic are rejected (see the format note above).
    size_t nl = std::string::npos;
    const size_t scan = std::min(file.size(), (size_t)512);
    for (size_t i = 0; i < scan; i++) {
      if (file[i] == '\n') { nl = i; break; }
    }
    if (nl == std::string::npos) {
      diag("V1 cache: " + cache_path + " has no header line -- deleting old-format entry", "\033[33m");
      unlink(cache_path.c_str());
      continue;
    }
    std::string header((const char*)file.data(), nl);
    uint64_t main_size = 0, mtp_size = 0;
    if (!parse_cache_header(header, &main_size, &mtp_size)) {
      diag("V1 cache: " + cache_path + " has an invalid cache header -- deleting and skipping entry", "\033[33m");
      unlink(cache_path.c_str());
      continue;
    }

    // The writer emits exactly header + main_size + mtp_size bytes, so any
    // other payload size is a corrupt entry (a write killed mid-fwrite, a
    // power loss).  An in-flight write can't exist -- one lim at a time -- so
    // the entry is unloadable garbage: delete it instead of re-reading and
    // skipping it on every restore.  Each field is bounded against the
    // payload before the sum: the sizes come from an untrusted header, and
    // a value near 2^64 would wrap main_size + mtp_size into a value that
    // could coincidentally equal the payload size.
    const size_t payload_size = file.size() - (nl + 1);
    if (main_size > payload_size ||
        mtp_size > payload_size - (size_t)main_size ||
        payload_size != (size_t)(main_size + mtp_size)) {
      diag("V1 cache: " + cache_path + " payload is " + std::to_string(payload_size) +
           " bytes but the header claims " + std::to_string(main_size + mtp_size) +
           " -- deleting corrupt entry", "\033[33m");
      unlink(cache_path.c_str());
      continue;
    }
    const uint8_t* payload = file.data() + nl + 1;

    if (llama_state_set_data(ctx, payload, (size_t)main_size) != (size_t)main_size) {
      diag("V1 cache: failed to load the main KV from " + cache_path +
           " (state set failed -- possible device memory pressure; entry kept)", "\033[33m");
      continue;
    }

    // Verify the loaded main KV covers exactly the token count. A mismatch
    // means a corrupt entry (e.g., a truncated KV cache written by an older
    // version while a restore was still decoding) -- discard it and fall back
    // to the next candidate or a slow restore.
    llama_pos max_pos = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    if (max_pos + 1 != (llama_pos)tokens.size()) {
      diag("V1 cache: " + cache_path + " main KV covers " + std::to_string(max_pos + 1) +
           " tokens but the save has " + std::to_string(tokens.size()) +
           " -- deleting corrupt entry, falling back to re-decode", "\033[33m");
      llama_memory_clear(llama_get_memory(ctx), true);
      unlink(cache_path.c_str());
      continue;
    }

    // Restore the MTP mirror KV when the cache holds one and a draft context
    // was supplied.  A failed set (e.g. the mirror KV type changed since the
    // save) leaves the mirror empty; *mtp_loaded stays false and the caller
    // keeps the mirror invalidated, rebuilding it on the next /clear or
    // re-decode.  A main-restore success is still a fast hit either way.
    if (ctx_mtp && mtp_size > 0) {
      bool mtp_ok = llama_state_set_data(ctx_mtp, payload + main_size, (size_t)mtp_size) == (size_t)mtp_size;
      if (mtp_ok) {
        // Validate the mirror against the just-validated main KV (the same
        // consistency check the main blob got above).  In every well-formed
        // save the mirror covers at least the main's rows: the mirror hook
        // mirrors every main batch, plus possibly a few stale draft rows.
        // A blob that falls short (corrupt or truncated write, or a save
        // taken while the mirror was invalidated and behind) would leave the
        // mirror gapped: the first feed then decodes at a position past the
        // mirror's max and fails, or drafts silently from stale rows.  Reject
        // it: the main restore stays a fast hit, and MTP rebuilds the mirror
        // from scratch like a mirror-less cache hit.
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_mtp), 0) < max_pos) {
          diag("V1 cache: " + cache_path + " mirror KV covers fewer rows than the main KV -- restoring main only; MTP will rebuild its mirror", "\033[33m");
          mtp_ok = false;
        }
      }
      if (mtp_ok) {
        if (mtp_loaded) *mtp_loaded = true;
      } else {
        diag("V1 cache: " + cache_path + " mirror KV failed to load -- restoring main only; MTP will rebuild its mirror", "\033[33m");
        llama_memory_clear(llama_get_memory(ctx_mtp), true);
      }
    }
    return true;
  }
  return false;
}

bool write_v1_cache(const std::string& save_path, const std::vector<llama_token>& tokens,
                    const std::string& model_path, struct llama_context* ctx,
                    const std::string& old_hash, struct llama_context* ctx_mtp) {
  std::string dir = get_cache_dir_for_save(save_path);
  std::string hash = cache_hash(tokens, model_path);

  // Remove orphaned entries for this save file: same name prefix, different
  // content hash. These can't be matched by hash alone -- e.g., a previous
  // slow restore of older content at this path (the slow-restore auto-write
  // passes an empty old_hash, so no hash record exists for it). Without this
  // they accumulate forever. Note: two save files in different directories
  // with the same basename share a prefix; deleting the other one's entry
  // only costs one slow restore later, never correctness (lookups are
  // hash-based).
  {
    std::string name = save_file_name(save_path);
    if (!name.empty()) {
      std::string prefix = name + "-";
      for (const auto& cache_path : find_cache_files_by_prefix(prefix, dir)) {
        size_t slash = cache_path.rfind('/');
        std::string base = (slash == std::string::npos) ? cache_path : cache_path.substr(slash + 1);
        if (base != prefix + hash) unlink(cache_path.c_str());
      }
    }
  }

  // Delete the stale cache entry from the previous save (if we know its hash).
  // When old_hash == hash (a re-save with unchanged content) this also clears
  // the current entry, so the save rewrites the cache in this session's form:
  // a manual non-MTP save deliberately replaces a mirror-bearing entry with a
  // mirror-less one (the user asked to cache the current state); the
  // slow-restore auto-write passes an empty old_hash and never does this.
  if (!old_hash.empty()) {
    for (const auto& cache_path : find_cache_files("-" + old_hash, dir)) {
      unlink(cache_path.c_str());
    }
  }

  // Sweep same-hash entries: any without a valid current-format header (old
  // format, pre-header raw blob) or whose file size doesn't match the header
  // (a corrupt/truncated write -- the writer emits exactly header + main +
  // mtp bytes, and one lim at a time rules out an in-flight write) is
  // unloadable: delete it so it can't block the write or set the mirror flag
  // (a kept dead entry would force every restore of this save onto the slow
  // re-decode path until manual deletion).
  // Over the surviving (loadable) entries: never downgrade -- a
  // mirror-bearing entry is always kept; without our own mirror, a
  // mirror-less entry is kept too (identical content, no rewrite); a
  // first-time non-MTP save still writes a mirror-less entry (mtp_size=0),
  // matching pre-MTP behavior.  With our own valid mirror, a surviving
  // mirror-less entry is deleted below and replaced, so future fast restores
  // bring MTP back with the KV.
  {
    bool existing_has_mirror = false;
    bool existing_valid = false;
    for (const auto& cache_path : find_cache_files("-" + hash, dir)) {
      std::string header;
      uint64_t ms = 0, ts = 0;
      struct stat st;
      // ms/ts are bounded against the file size before the sum (same
      // untrusted-header wraparound hazard as the loader's check).
      if (!read_cache_header_line(cache_path, header) ||
          !parse_cache_header(header, &ms, &ts) ||
          stat(cache_path.c_str(), &st) != 0 ||
          ms > (uint64_t)st.st_size ||
          ts > (uint64_t)st.st_size - ms ||
          (uint64_t)st.st_size != header.size() + 1 + ms + ts) {
        diag("V1 cache: " + cache_path + " has no valid header or wrong size -- deleting corrupt entry", "\033[33m");
        unlink(cache_path.c_str());
        continue;
      }
      existing_valid = true;
      if (ts > 0) existing_has_mirror = true;
    }
    if (existing_has_mirror || (!ctx_mtp && existing_valid)) return true;
    for (const auto& cache_path : find_cache_files("-" + hash, dir)) unlink(cache_path.c_str());
  }

  // Refuse to cache a KV that doesn't match the save's tokens exactly: a
  // mismatch (the live KV ahead of or behind the token tracker, e.g. a feed
  // interrupted mid-decode by a future regression) would poison every fast
  // restore of this save -- the loader rejects the entry, but only after
  // loading a multi-GB blob.  feed_tokens_impl maintains the
  // tracker == KV == n_past_ invariant; this keeps a violation from being
  // persisted into a cache file.  The save file itself is unaffected (the
  // caller treats a cache write as best-effort); the next restore simply
  // re-decodes.
  llama_pos kv_max = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
  if ((size_t)(kv_max + 1) != tokens.size()) {
    diag("V1 cache: live KV covers " + std::to_string((long)(kv_max + 1)) +
         " tokens but the save has " + std::to_string(tokens.size()) +
         " -- skipping cache write (tracker/KV desync); restore will re-decode", "\033[33m");
    return false;
  }

  // Write the cache as $LIM_CACHE_DIR/<name>-<hash>: header + main KV state
  // + optional MTP mirror KV state (single file, current format).
  std::string cache_path = dir + "/" + cache_filename(save_path, tokens, model_path);

  size_t state_size = llama_state_get_size(ctx);
  if (state_size == 0) return false;

  std::vector<uint8_t> state_buf(state_size);
  size_t n_written = llama_state_get_data(ctx, state_buf.data(), state_size);
  if (n_written == 0) return false;

  // Optional MTP mirror KV blob (only when a draft context is provided and it
  // serializes).  Recorded verbatim (actual bytes written) so the loader can
  // split the payload at exactly main_size.
  std::vector<uint8_t> mtp_buf;
  if (ctx_mtp) {
    size_t mtp_cap = llama_state_get_size(ctx_mtp);
    if (mtp_cap > 0) {
      std::vector<uint8_t> mtp_tmp(mtp_cap);
      size_t mtp_written = llama_state_get_data(ctx_mtp, mtp_tmp.data(), mtp_cap);
      if (mtp_written > 0) { mtp_tmp.resize(mtp_written); mtp_buf = std::move(mtp_tmp); }
    }
  }

  std::string header = std::string(CACHE_MAGIC) + "main_size=" + std::to_string(n_written) +
    " mtp_size=" + std::to_string(mtp_buf.size()) + "\n";
  std::vector<uint8_t> file;
  file.reserve(header.size() + n_written + mtp_buf.size());
  file.insert(file.end(), header.begin(), header.end());
  file.insert(file.end(), state_buf.begin(), state_buf.begin() + n_written);
  file.insert(file.end(), mtp_buf.begin(), mtp_buf.end());

  FILE* fp = fopen(cache_path.c_str(), "wb");
  if (!fp) return false;
  if (fwrite(file.data(), 1, file.size(), fp) != file.size()) { fclose(fp); return false; }

  bool ok = fflush(fp) == 0 && fclose(fp) == 0;
  return ok;
}

bool delete_save_and_cache(const std::string& save_path,
                           const std::string& model_path,
                           int* cache_deleted) {
  if (cache_deleted) *cache_deleted = 0;

  // Read tokens from the save file to compute the cache hash.
  std::vector<llama_token> tokens;
  bool has_hash = read_token_save(save_path, tokens);
  std::string hash;
  if (has_hash) {
    hash = cache_hash(tokens, model_path);
  }

  // Delete the save file.
  int rc = unlink(save_path.c_str());
  if (rc != 0) return false;

  // If we have a hash, scan the save's cache directory for matching entries.
  if (!hash.empty()) {
    std::string cache_dir = get_cache_dir_for_save(save_path);
    for (const auto& cache_path : find_cache_files("-" + hash, cache_dir)) {
      unlink(cache_path.c_str());
      if (cache_deleted) (*cache_deleted)++;
    }
  }

  return true;
}

// Wrapper: outputs tool diagnostics with .tool-label styling in the browser.
// Writes to chat_log, styled HTML to browser pipe, and plain text to stdout.
void log_tool_diagnostic(const string& message, bool debugOnly /* = false */,
                         const string& tag /* = "" */) {
  if (!chat_log.is_open()) return;

  string final_message = tag.empty() ? message : tag + " " + message;
  const bool show = !debugOnly || is_debug;
  if (show) {
    // The log records the message as it arrived -- ChatLog escapes control bytes,
    // so a diagnostic keeps them visible -- while the display paths below get the
    // sanitized copy.
    chat_log << final_message << "\n";
    chat_log.flush();
  }
  final_message = terminal_safe(final_message);  // issue 9: strip terminal control chars
  final_message = fifo_safe(final_message);  // tabs survive terminal_safe but
  // would split the server's stream (this path writes SEG_HTML directly)

  if (show) {
    // Styled HTML to browser pipe (uses .tool-label colors from viewer.html);
    // pipe_write reopens the FIFO itself and no-ops when it can't open it.
    if (should_output_to_browser()) {
      string html = "<div class='tool-label'>" + html_escape(final_message) + "</div>";
      pipe_write(&SEG_HTML, 1);
      pipe_write(html.c_str(), html.length());
    }

    // Plain text to stdout
    if (should_output_to_stdout()) {
      cout << "\033[0m" << final_message << endl;
      consoleMarkNewline(true);
      fflush(stdout);
    }
  }
}

// --- Consolidated Diagnostic Logging Function ---
void log_diagnostic(const string& message, bool logOnly /* = false */, bool debugOnly /* = false */,
                    const string& tag /* = "" */) {
  if (!chat_log.is_open()) {
    cerr << "[ERROR] log file is not open; cannot write diagnostic message\n";
    return;
  }

  // Prepend tag if provided
  string final_message = tag.empty() ? message : tag + " " + message;
  // The log records the message as it arrived -- ChatLog escapes control bytes, so
  // a diagnostic keeps them visible -- while the display paths below get the
  // sanitized copy.
  chat_log << final_message << "\n";
  chat_log.flush();
  final_message = terminal_safe(final_message);  // issue 9: strip terminal control chars
  // (the browser path below goes through stream_html, which applies
  // fifo_safe to the content)

  if (!logOnly) {
    if (!debugOnly || is_debug) {
      // Stream as a tagged HTML segment (stream_html checks
      // should_output_to_browser() itself and goes through pipe_write);
      // raw untagged text would render in the browser as LLM output.
      stream_html(html_escape(final_message) + "\n");
      if (should_output_to_stdout()) {
        // Output to stdout (when browser mode is off, or in combined mode 3)
        cout << final_message << endl;
        consoleMarkNewline(true);
        fflush(stdout);
      }
    }
  }
}



// Helper: extract the file extension (lowercased) from a path, or empty string.
static string _file_ext(const string& path) {
  size_t dot = path.rfind('.');
  if (dot == string::npos) return "";
  string ext = path.substr(dot);
  transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c){ return std::tolower(c); });
  return ext;}

FileSystemTools::FileSystemTools() {}

string FileSystemTools::_get_fullpath(const string& path) {
  if (path.empty()) return path;
  char result[PATH_MAX];
  // Existing paths: realpath canonicalizes (resolves "..", symlinks, cwd).
  if (realpath(path.c_str(), result) != nullptr) {
    return string(result);
  }
  // Non-existing relative paths (e.g. write_file target): resolve the base
  // ("." = process cwd, which is the launch dir and never changes) so the
  // result is consistently absolute.
  if (path[0] != '/') {
    char base[PATH_MAX];
    if (realpath(".", base) != nullptr) {
      return string(base) + "/" + path;
    }
  }
  return path;
}

// SIGCHLD wake for exec_shell: the data pipe only EOFs when every writer
// has closed it, but a backgrounded grandchild (a bare `&` job, or the
// subshell that waits on a redirected/setsid daemon) may hold the
// inherited write end long after the direct child has exited.  SIGCHLD is
// the event that says the direct child is gone; this handler queues one
// byte in the self-pipe so poll() returns and the waitpid(WNOHANG) path
// can reap, drain, and finish.  Tool calls dispatch one at a time, so a
// single static slot for the wake fd suffices.
static volatile sig_atomic_t g_exec_shell_chld_fd = -1;
static void exec_shell_sigchld_handler(int) {
  sig_atomic_t fd = g_exec_shell_chld_fd;
  if (fd < 0) return;
  char b = 1;
  ssize_t r;
  do { r = write(fd, &b, 1); } while (r < 0 && errno == EINTR);
  // A full buffer (EAGAIN) is fine: a wake byte is already queued.
}

// --- aishare coordination: LOCK/UNLOCK over a Unix socket -----------------
//
// aishare (running as the sharing user) suspends the LLM's exec_shell
// command trees while it re-shares a directory, so they cannot race its
// ownership and permission changes.  Two mechanisms cooperate:
//
//  - the gate: while aishare holds the lock (LOCK below), new exec_shell
//    calls wait on g_aishare_locked (see exec_shell);
//  - the suspension: LOCK makes lim SIGSTOP the exec_shell process groups
//    it records in memory (idempotent), and aishare itself stops every
//    process carrying the exec_shell marker fd (aishare-helper sweep-stop;
//    see the marker note in exec_shell).
//
// The record of live exec_shell process groups lives in lim's memory, not
// in a file: every file lim writes is writable by the LLM's own commands
// (same uid), so a file-based record could be emptied by an in-flight
// command to hide its own tree from the suspension.  lim's memory is only
// reachable by ptrace, which kernel.yama.ptrace_scope >= 1 forbids the LLM
// (lim is its ancestor, not a descendant); main() warns when the scope is
// 0 and aishare refuses to run while lim is active unless it is 1-3.
//
// Protocol (one line each way): aishare connects to kAishareQueryPath and
// sends "LOCK\n" or "UNLOCK\n"; lim replies "OK\n" or "ERROR <reason>\n".
// No pids travel over the wire; the record is lim-internal.  Client auth
// is kernel-attested: lim compares the SO_PEERCRED uid of every
// connection with the sharing user's uid -- the owner of
// /home/$LIM_AI_USER (the LLM is the ai user and cannot chown it, so the
// uid is unforgeable).  The LLM can open the socket (it owns the path),
// but every command of its is rejected, so it cannot release a suspension
// it cannot create.  The socket's open mode is not an auth boundary.
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/epoll.h>
#include <sys/syscall.h>
#include <mutex>
#include <set>
#include <thread>
#include <condition_variable>
#include <chrono>

static const char* const kAishareQueryPath = "/var/tmp/lim.query";

static std::set<pid_t> g_exec_shell_pgroups;
static std::mutex g_exec_shell_pgroups_mu;

// The exec_shell gate: set by LOCK, cleared by UNLOCK; exec_shell waits
// on it while it is set (bounded by a deadline, woken by UNLOCK).
static bool g_aishare_locked = false;
static std::mutex g_aishare_mu;
static std::condition_variable g_aishare_cv;

// The listener thread and its stop pipe (write end kept by main).
static std::thread g_query_thread;
static int g_query_stop_w = -1;

static void record_exec_shell_pgroup(pid_t pgrp) {
  std::lock_guard<std::mutex> lk(g_exec_shell_pgroups_mu);
  g_exec_shell_pgroups.insert(pgrp);
}

static void forget_exec_shell_pgroup(pid_t pgrp) {
  std::lock_guard<std::mutex> lk(g_exec_shell_pgroups_mu);
  g_exec_shell_pgroups.erase(pgrp);
}

// SIGSTOP/SIGCONT/SIGTERM every recorded exec_shell process group (a
// no-op for groups that have died; the groups are the LLM user's own, so
// no privilege is needed).
static void signal_recorded_groups(int sig) {
  vector<pid_t> pg;
  {
    std::lock_guard<std::mutex> lk(g_exec_shell_pgroups_mu);
    pg.assign(g_exec_shell_pgroups.begin(), g_exec_shell_pgroups.end());
  }
  for (pid_t pgrp : pg) kill(-pgrp, sig);
}

// Bind the listener, or report the outcome: the fd, -1 = failed,
// -2 = another running lim already owns the path.  Tries bind first
// (never unlinks before binding): on EADDRINUSE a connect probe
// distinguishes a live listener (another lim: this process gets no
// listener) from a stale socket of a dead lim (unlink and bind).  A live
// lim's socket is therefore never deleted.  On success, records the
// socket's path ino/dev in *ino/*dev (a unix socket's fd reports the
// kernel sock object, not the path's inode, so the ownership test below
// compares the path against this record).
static int open_query_listener(uint64_t* ino, uint64_t* dev) {
  for (int attempt = 0; attempt < 3; ++attempt) {
    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", kAishareQueryPath);
    if (bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      if (listen(lfd, 4) < 0) { close(lfd); return -1; }
      // CLOEXEC: forked children inherit this fd table.  limServer.py is
      // persistent and execs without closing fds; without CLOEXEC it would
      // keep this listener alive after lim's death, and the next lim's
      // probe would see it as a live lim (connect succeeds) instead of a
      // stale socket (ECONNREFUSED).  exec_shell scripts and the
      // searxng/docling services exec too and are covered the same way.
      fcntl(lfd, F_SETFD, FD_CLOEXEC);

      // The sharing user (a member of the LLM user's group) must connect;
      // the LLM owns the path and can open it too, but is rejected by the
      // uid check below, so the mode is not an auth boundary.
      chmod(kAishareQueryPath, 0660);
      struct stat st;
      *ino = *dev = 0;
      if (stat(kAishareQueryPath, &st) == 0) {
        *ino = st.st_ino;
        *dev = (uint64_t)st.st_dev;
      }
      return lfd;
    }
    if (errno != EADDRINUSE) { close(lfd); return -1; }
    int pfd = socket(AF_UNIX, SOCK_STREAM, 0);
    int cr = -1, ce = 0;
    if (pfd >= 0) {
      cr = connect(pfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
      ce = errno;
      close(pfd);
    }
    if (cr == 0) { close(lfd); return -2; }   // a live lim owns the path
    if (pfd < 0 || ce != ECONNREFUSED) { close(lfd); return -1; }
    unlink(kAishareQueryPath);                 // stale socket of a dead lim
  }
  return -1;
}

// One aishare exchange: authenticate, read one line, dispatch, reply,
// close.  Short-lived by design: aishare makes a fresh connection for
// LOCK and for UNLOCK (its single-instance lock keeps them unambiguous).
static void handle_aishare_connection(int cfd, uid_t owner_uid) {
  auto reply = [&](const char* line) {
    size_t off = 0, len = strlen(line);
    while (off < len) {
      ssize_t n = write(cfd, line + off, len - off);
      if (n <= 0) return;  // EPIPE/EINTR (SIGPIPE is ignored): peer gone
      off += (size_t)n;
    }
  };
  if (owner_uid == (uid_t)-1) {
    reply("ERROR not-configured\n");  // sharing user undetermined at startup
    close(cfd);
    return;
  }
  ucred cr{};
  socklen_t crlen = sizeof(cr);
  if (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cr, &crlen) < 0 || cr.uid != owner_uid) {
    reply("ERROR forbidden\n");  // the LLM (or anyone but the sharing user)
    close(cfd);
    return;
  }
  // One line, bounded wait (the client is the sharing user's aishare).
  timeval tv{5, 0};
  setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  char buf[256];
  size_t off = 0;
  for (;;) {
    ssize_t n = read(cfd, buf + off, sizeof(buf) - 1 - off);
    if (n <= 0) { close(cfd); return; }  // EOF, timeout, or error
    off += (size_t)n;
    buf[off] = '\0';
    if (memchr(buf, '\n', off)) { buf[strcspn(buf, "\r\n")] = '\0'; break; }
    if (off == sizeof(buf) - 1) { reply("ERROR unknown\n"); close(cfd); return; }
  }
  if (strcmp(buf, "LOCK") == 0) {
    {
      std::lock_guard<std::mutex> lk(g_aishare_mu);
      g_aishare_locked = true;
    }
    g_aishare_cv.notify_all();
    signal_recorded_groups(SIGSTOP);
    reply("OK\n");
  } else if (strcmp(buf, "UNLOCK") == 0) {
    signal_recorded_groups(SIGCONT);
    {
      std::lock_guard<std::mutex> lk(g_aishare_mu);
      g_aishare_locked = false;
    }
    g_aishare_cv.notify_all();
    reply("OK\n");
  } else {
    reply("ERROR unknown\n");
  }
  close(cfd);
}

void start_query_listener(uid_t owner_uid) {
  int stop_pipe[2];
  if (pipe(stop_pipe) < 0) {
    fprintf(stderr, "WARNING: could not create the aishare listener's stop pipe; "
                    "the aishare protocol is disabled\n");
    return;
  }
  g_query_stop_w = stop_pipe[1];
  g_query_thread = std::thread([owner_uid, stop_r = stop_pipe[0]]() {
    uint64_t my_ino = 0, my_dev = 0;
    int lfd = open_query_listener(&my_ino, &my_dev);
    if (lfd == -2) {
      fprintf(stderr, "WARNING: the aishare query socket %s is owned by another "
                      "running lim; this process runs no listener (aishare "
                      "refuses to run with two live lims)\n", kAishareQueryPath);
      close(stop_r);
      return;
    }
    if (lfd < 0) {
      fprintf(stderr, "WARNING: could not create the aishare query socket %s; "
                      "aishare will refuse to run while lim is active\n",
              kAishareQueryPath);
      close(stop_r);
      return;
    }
    // epoll_create1: the legacy epoll_create(0) is rejected with EINVAL
    // on current kernels (>= 6.13 removed the old epoll_create syscall).
    int ep = (int)syscall(SYS_epoll_create1, 0);
    if (ep < 0) {
      fprintf(stderr, "WARNING: could not create the aishare listener's "
                      "epoll instance; the aishare protocol is disabled\n");
      close(lfd);
      close(stop_r);
      return;
    }
    auto add_fd = [&](int fd) {
      epoll_event e{};
      e.events = EPOLLIN;
      e.data.fd = fd;
      epoll_ctl(ep, EPOLL_CTL_ADD, fd, &e);
    };
    add_fd(lfd);
    add_fd(stop_r);
    // Self-heal is event-driven: watch /var/tmp (the LLM user owns the
    // socket inode and can remove or rename it) and rebind when the path
    // stops naming our inode -- a rebind takes the path back from any
    // replacement.  While lim listens, the LLM cannot bind the path
    // itself (EADDRINUSE), and a fake server of its is useless to
    // aishare, which verifies the peer's pid against lim's (see aishare).
    int infd = -1, iwd = -1;
    if ((infd = inotify_init()) >= 0 &&
        (iwd = inotify_add_watch(infd, "/var/tmp", IN_DELETE | IN_MOVED_FROM)) >= 0)
      add_fd(infd);
    char ibuf[4096] __attribute__((aligned(__alignof__(struct inotify_event))));
    // The path is ours while it names the inode we bound (recorded at
    // bind time: a unix socket's fd does not report the path's inode).
    // Unrelated /var/tmp churn (other users' temp files) then never
    // triggers a rebind, and our own rebind's unlink event does not
    // trigger another one.
    auto path_is_ours = [&]() {
      struct stat st;
      return my_ino != 0 && stat(kAishareQueryPath, &st) == 0 &&
             (uint64_t)st.st_ino == my_ino && (uint64_t)st.st_dev == my_dev;
    };
    bool running = true;
    while (running) {
      epoll_event evs[8];
      int n = epoll_wait(ep, evs, 8, -1);
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      for (int i = 0; i < n; ++i) {
        int fd = evs[i].data.fd;
        if (fd == stop_r) {
          char b;
          while (read(stop_r, &b, 1) > 0) {}  // drain
          running = false;
          break;
        } else if (fd == lfd) {
          int cfd = accept(lfd, nullptr, nullptr);
          if (cfd >= 0) handle_aishare_connection(cfd, owner_uid);
        } else if (fd == infd) {
          // Consume pending events; the path check below decides what to do.
          // A spurious wakeup (EAGAIN/EINTR) is harmless: path_is_ours()
          // re-evaluates the state anyway.  A real error means inotify is
          // dead: stop watching the dir but keep serving connections.
          if (read(infd, ibuf, sizeof(ibuf)) < 0 && errno != EAGAIN && errno != EINTR) {
            epoll_ctl(ep, EPOLL_CTL_DEL, infd, nullptr);
            if (iwd >= 0) inotify_rm_watch(infd, iwd);
            close(infd);
            infd = -1;
            iwd = -1;
          }
          if (!path_is_ours()) {
            unlink(kAishareQueryPath);
            int nfd = open_query_listener(&my_ino, &my_dev);
            if (nfd >= 0) {
              epoll_ctl(ep, EPOLL_CTL_DEL, lfd, nullptr);
              close(lfd);
              lfd = nfd;
              add_fd(lfd);
            }
          }
        }
      }
    }
    // Remove the socket only if the path still names it, so a socket
    // someone else rebound in the meantime is never deleted.
    if (path_is_ours()) unlink(kAishareQueryPath);
    if (iwd >= 0) inotify_rm_watch(infd, iwd);
    if (infd >= 0) close(infd);
    close(lfd);
    close(ep);
    close(stop_r);
  });
}

// At exit (atexit): stop the listener thread (it removes its own socket
// if it bound one), then SIGTERM the recorded groups so orphaned
// background jobs do not outlive the session (limServer/searxng/docling
// are never recorded -- launched directly, not through exec_shell).
void cleanup_exec_shell_pgroups() {
  if (g_query_stop_w >= 0) {
    char b = 1;
    ssize_t r;
    do { r = write(g_query_stop_w, &b, 1); } while (r < 0 && errno == EINTR);
    close(g_query_stop_w);
    g_query_stop_w = -1;
  }
  // Bounded join: the listener thread should exit within milliseconds of
  // the stop-pipe write, but if it is stuck (e.g. in a long
  // handle_aishare_connection or an inotify storm) we must not hang the
  // process exit.  Detach after 2 s so the thread cleans up in the
  // background; the socket it leaves behind is handled by the next
  // lim startup (open_query_listener unlinks stale sockets).
  if (g_query_thread.joinable()) {
    // std::thread has no timed join; use a helper: signal the thread via
    // the stop pipe (already done above), then detach so exit proceeds.
    g_query_thread.detach();
  }
  signal_recorded_groups(SIGTERM);
}

string FileSystemTools::exec_shell(const string& command, function<void()> on_open,
                                   function<void(const string&)> on_chunk,
                                   function<void(const string&)> on_close) {
  // Output is now handled by log_tool_diagnostic in tools.cc at dispatch time.


  // aishare gate: while aishare is re-sharing a directory (it sent LOCK
  // over the query socket; see start_query_listener), wait for it to
  // finish (UNLOCK) before executing, so a new command cannot race the
  // ownership changes.  The wait is a single bounded kernel wait, woken
  // by the UNLOCK; the deadline bounds a stale lock (aishare killed
  // mid-run leaves lim locked until the next aishare run): the user
  // removes /var/tmp/lim.aishare.lock -- aishare's mutual-exclusion lock,
  // which lim does not read -- and re-runs aishare, which LOCKs
  // (idempotent) and UNLOCKs on exit.
  {
    std::unique_lock lk(g_aishare_mu);
    if (g_aishare_locked) {
      lk.unlock();
      log_diagnostic("aishare is re-sharing files -- exec_shell is suspended; waiting for it to finish before running this command");
      lk.lock();
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
    if (!g_aishare_cv.wait_until(lk, deadline, [] { return !g_aishare_locked; }))
      return "Error: aishare has been re-sharing files for 15 minutes without finishing -- it was probably interrupted. Ask the user to remove /var/tmp/lim.aishare.lock and re-run aishare (it will resume the suspended trees), then retry this command.";
  }

  // Capture exit code in a temp file to avoid collision with command output.
  // Mixing exit-code markers into stdout/stderr breaks when commands produce
  // text containing the marker (e.g., nested bash -c wrappers).
  string exit_code_file = "/tmp/lim.exitcode_XXXXXX";
  int fd = mkstemp(const_cast<char*>(exit_code_file.c_str()));
  if (fd >= 0) close(fd); // Close so bash can write to it

  // The exec_shell tree marker: the script opens this file on its first
  // line (fd 250), so every process of the command tree carries an open
  // fd to it -- background jobs, setsid'd and orphaned descendants
  // included (the fd survives exec; only a process that closes fd 250
  // itself, e.g. a daemon that closes all fds, escapes, and only once
  // orphaned: while lim runs, LOCK stops the recorded groups).  aishare's
  // sweep (aishare-helper sweep-stop) stops every process of the LLM
  // user's group carrying the marker; nothing outside an exec_shell tree
  // can carry it (lim's own services are launched without the script).
  string marker_path = "/tmp/lim_execfd_XXXXXX";
  int mfd = mkstemps(const_cast<char*>(marker_path.c_str()), 0);
  string marker_line;
  if (mfd >= 0) {
    close(mfd);  // the script's inner bash opens it (fd 250)
    marker_line = "exec 250>\"" + marker_path + "\"\n";
  } else {
    log_diagnostic("WARNING: could not create the exec_shell marker file; aishare's sweep cannot identify this command's processes", true /* logOnly */);
  }

  // Write the user command to a temp script (run as `bash <script>`) to
  // avoid shell-escaping issues with parentheses, dollar signs, backticks,
  // etc. that a quoted bash -c argument would require.
  string script_path = "/tmp/lim_cmd_XXXXXX";
  int sfd = mkstemps(const_cast<char*>(script_path.c_str()), 0);
  auto cleanup_exec_files = [&] {
    unlink(exit_code_file.c_str());
    if (mfd >= 0) unlink(marker_path.c_str());
    if (sfd >= 0) unlink(script_path.c_str());
  };
  if (sfd < 0) {
    cleanup_exec_files();
    return "Error: Failed to create temp script for shell execution.";
  }
  {
    // The child inherits lim's cwd (the launch directory); a cd inside the
    // command is local to that command and never changes it.
    string script_content = "#!/bin/bash\n" + marker_line + "source ~/.bashrc 2>/dev/null\n" + command + "\necho \"$?\" > \"" + exit_code_file + "\"\n";
    ssize_t written = write(sfd, script_content.c_str(), script_content.size());
    (void)written; // Best effort; if it fails, the script will just be empty
  }
  close(sfd);
  chmod(script_path.c_str(), 0700);

  string full_command = "stdbuf -oL -eL bash " + script_path + " 2>&1";

  // Use fork + pipe to stream output as it becomes available.
  int pipefd[2];
  if (pipe(pipefd) == -1) {
    cleanup_exec_files();
    return "Error: Failed to create pipe for shell execution.";
  }

  // Maximize the pipe buffer to prevent EPIPE.
  fcntl(pipefd[0], F_SETPIPE_SZ, 1048576);

  // Self-pipe woken by SIGCHLD (see exec_shell_sigchld_handler).  It must be
  // in place before fork: the child's exit is the very event that can arrive
  // while poll() is still blocked on the data pipe.
  int spipe[2];
  if (pipe(spipe) == -1) {
    close(pipefd[0]);
    close(pipefd[1]);
    cleanup_exec_files();
    return "Error: Failed to create wake pipe for shell execution.";
  }
  fcntl(spipe[0], F_SETFL, O_NONBLOCK);
  fcntl(spipe[1], F_SETFL, O_NONBLOCK);
  struct sigaction sa_chld, old_chld;
  sa_chld.sa_handler = exec_shell_sigchld_handler;
  sigemptyset(&sa_chld.sa_mask);
  // SA_RESTART: the wake travels as the self-pipe byte, not as EINTR churn
  // in unrelated syscalls (glibc stdio already retries those).
  sa_chld.sa_flags = SA_RESTART;
  g_exec_shell_chld_fd = spipe[1];
  sigaction(SIGCHLD, &sa_chld, &old_chld);

  pid_t pid = fork();
  if (pid < 0) {
    g_exec_shell_chld_fd = -1;
    sigaction(SIGCHLD, &old_chld, nullptr);
    close(pipefd[0]);
    close(pipefd[1]);
    close(spipe[0]);
    close(spipe[1]);
    cleanup_exec_files();
    return "Error: Failed to spawn shell process. The exec_shell tool may be temporarily unavailable.";
  }

  if (pid == 0) {
    // Own process group so lim's group holds only lim; lets relim reattach
    // mid tool-call (reptyr won't attach a target with other group members).
    setpgid(0, 0);

    // The SIGCHLD self-pipe belongs to the parent; drop both ends here.
    close(spipe[0]);
    close(spipe[1]);

    // Close the read end, detach stdin from lim's terminal, then exec.
    close(pipefd[0]);

    // stdin must not stay attached to lim's pty: the command tree is a
    // non-foreground pty group (setpgid above, no TCSETPGRP), so a command
    // that reads stdin -- git commit opening an editor, ssh, a pager,
    // read -- raises SIGTTIN and stops, then holds the output pipe open
    // forever and hangs the session.  /dev/null gives such commands EOF
    // instead.
    int nullfd = open("/dev/null", O_RDONLY);
    if (nullfd >= 0) {
      dup2(nullfd, STDIN_FILENO);
      close(nullfd);
    }

    // Reset SIGPIPE to default so pipelines like `find | head` behave as they
    // would in a normal terminal: the upstream process is silently killed by
    // SIGPIPE when the downstream exits, rather than getting EPIPE from write()
    // and printing a "write error" diagnostic.  (The parent LLM process ignores
    // SIGPIPE to protect its own FIFO writes; this reset scopes that to us only.)
    signal(SIGPIPE, SIG_DFL);

    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);

    execl("/bin/bash", "bash", "-c", full_command.c_str(), nullptr);
    // If execl fails, write error and exit
    fprintf(stderr, "Error: Failed to exec bash\n");
    _exit(127);
  }

  // Parent process: read from pipe incrementally.
  close(pipefd[1]); // Close write end

  // Record this exec_shell's process group so LOCK (aishare's suspension,
  // see start_query_listener) and the exit cleanup (SIGTERM) can reach the
  // whole command tree -- including background jobs that outlive this call
  // and get orphaned, which keep their group.  The child called
  // setpgid(0, 0), so its pgid is its own pid.  The record is in lim's
  // memory (a file would be writable by the LLM's own commands).
  record_exec_shell_pgroup(pid);

  // Make the read end non-blocking so we can detect EOF while streaming.
  int flags = fcntl(pipefd[0], F_GETFL, 0);
  fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

  string result;

  // Limit output to avoid overwhelming LLM context and browser display.
  // All three consumers (LLM result, browser stream, chat_log) see the same bounded output.
  size_t max_output = exec_truncation_limit;
  bool truncated = false;

  // Signal that streaming is about to begin.
  if (on_open) on_open();

  // Forward a chunk to the consumers (LLM result, browser stream, chat_log),
  // honoring the output limit: data past the limit is drained but not
  // forwarded, and the first over-limit chunk marks the output truncated.
  auto forward_chunk = [&](const char* buf, size_t n) {
    if (truncated) return;
    size_t remaining = max_output - result.size();
    if (n > remaining) {
      // This chunk would exceed the limit - clip it.
      result += std::string(buf, remaining);
      if (on_chunk) on_chunk(std::string(buf, remaining));
      if (chat_log.is_open()) { chat_log << std::string(buf, remaining); chat_log.flush(); }

      // Mark truncation; actual message will be appended after exit code is known.
      // Show visual ellipsis to browser and chat_log only (not to LLM result).
      if (on_chunk) on_chunk("\n...");
      if (chat_log.is_open()) { chat_log << "\n..."; chat_log.flush(); }
      truncated = true;
    } else {
      result += buf;
      if (on_chunk) on_chunk(buf);
      if (chat_log.is_open()) { chat_log << buf; chat_log.flush(); }
    }
  };

  struct pollfd pfds[2];
  pfds[0].fd = pipefd[0];
  pfds[0].events = POLLIN;
  pfds[1].fd = spipe[0];
  pfds[1].events = POLLIN;

  while (true) {
    // Block until the pipe has data, the child exits (SIGCHLD queues a byte
    // in the self-pipe), or a signal interrupts.
    int ready = poll(pfds, 2, -1);
    if (ready < 0) {
      // Interrupted by signal (e.g., Ctrl+C).
      if (errno == EINTR) {
        if (stop_generation) {
          // Ctrl+C: kill the whole tool tree (child is a group leader); fall
          // back to the direct child if the group is already gone.  SIGKILL,
          // not SIGTERM: a stopped member (SIGTTIN from a tty read) never
          // processes TERM until woken, so TERM alone leaves survivors
          // behind; KILL reaches them in place.
          if (kill(-pid, SIGKILL) != 0)
            kill(pid, SIGKILL);
          // Drain remaining pipe data to prevent zombie/EPIPE.
          char drain[65536];
          while (read(pipefd[0], drain, sizeof(drain)) > 0) {}
          break;
        }
        continue;  // Retry poll on non-interrupt EINTR.
      }
      break;  // Unexpected error, bail out.
    }

    // SIGCHLD byte: one of lim's children exited.  The direct child may be
    // done even though a backgrounded grandchild still holds the data pipe's
    // write end -- pipe EOF would never come; the waitpid(WNOHANG) check
    // below settles it.  A byte from some other lim child (e.g. the docling
    // service) just costs one extra waitpid that returns 0.
    if (pfds[1].revents & POLLIN) {
      char b;
      while (read(spipe[0], &b, 1) > 0) {}
    }

    if (pfds[0].revents & (POLLIN | POLLHUP)) {
      char buffer[65536];
      ssize_t n = read(pipefd[0], buffer, sizeof(buffer) - 1);

      if (n > 0) {
        buffer[n] = '\0';
        // Keep draining the child pipe to prevent EPIPE, but only
        // forward data to consumers until we hit the limit.
        forward_chunk(buffer, (size_t)n);
      } else if (n == 0) {
        // EOF: every writer in the tree closed the pipe.
        break;
      } else if (errno == EINTR || errno == EAGAIN) {
        // Not EOF: a signal landed between poll and read (EINTR), or poll
        // was spurious (EAGAIN).  Treating it as EOF would abandon a live
        // child and fall through to the blocking waitpid below.
        continue;
      } else {
        break;  // Unexpected read error, bail out.
      }
    }

    // Check if child has exited regardless of poll events.
    int wstatus = 0;
    pid_t waited = waitpid(pid, &wstatus, WNOHANG);
    if (waited > 0) {
      // Child exited: drain the rest of the pipe to EOF and forward it
      // through the same limit/truncation logic as the main read path
      // (a single read here would silently drop the tail of a bursty
      // output past the last forwarded chunk).  EINTR is retried, not
      // treated as end-of-data.
      char buffer[65536];
      while (true) {
        ssize_t n = read(pipefd[0], buffer, sizeof(buffer) - 1);
        if (n < 0) {
          if (errno != EINTR) break;  // EAGAIN: drained for now.
          continue;
        }
        if (n == 0) break;  // EOF.
        buffer[n] = '\0';
        forward_chunk(buffer, (size_t)n);
      }
      break;
    }
    if (waited == -1) break;  // Child gone.
  }

  close(pipefd[0]);

  // Signal that streaming is complete, passing the accumulated result.
  if (on_close) on_close(result);

  // Reap the child.  The streaming loop normally reaps it (WNOHANG) or
  // breaks on pipe EOF (all writers, including the child, have exited), so
  // this returns immediately; the retry loop covers the error-break paths,
  // where the child may still be running.  EINTR must not be mistaken for a
  // reap: if the interrupt arrived here, kill the tree like the in-loop
  // path does, then keep waiting; otherwise retry.
  int pipe_status = -1;
  while (waitpid(pid, &pipe_status, 0) < 0) {
    if (errno != EINTR) break;  // ECHILD (already reaped) or a real error.
    if (stop_generation) {
      if (kill(-pid, SIGKILL) != 0)
        kill(pid, SIGKILL);
    }
  }

  // Child is reaped: no SIGCHLD wake is needed any more.  Restore the
  // previous SIGCHLD disposition and drop the self-pipe.
  g_exec_shell_chld_fd = -1;
  sigaction(SIGCHLD, &old_chld, nullptr);
  close(spipe[0]);
  close(spipe[1]);

  // Read exit code from temp file -- guaranteed to be the actual command exit code.
  int exit_code = -1;
  {
    ifstream ec_in(exit_code_file.c_str());
    string ec_str;
    if (ec_in >> ec_str) {
      exit_code = atoi(ec_str.c_str());
    }
  }
  cleanup_exec_files();

  // Clean up the record if the process group is now empty (all members
  // exited, including any background jobs).  If background jobs remain
  // (they keep the group), the entry stays so LOCK and the exit cleanup
  // can reach them.  Prune only on ESRCH (the group is provably empty);
  // any other error, e.g. EPERM, means members we may not signal still
  // exist -- keep it.
  if (kill(-(pid_t)pid, 0) != 0 && errno == ESRCH) {
    forget_exec_shell_pgroup(pid);
  }

  // Fallback: if we couldn't read the temp file, try pipe status.  Guarded
  // by pipe_status >= 0: -1 means the child was never reaped (error path)
  // and there is no status to report -- never fabricate an exit 0.
  if (exit_code == -1 && pipe_status >= 0 && WIFEXITED(pipe_status)) {
    exit_code = WEXITSTATUS(pipe_status);
  }

  // Build the final result with exit code information for better LLM diagnostics
  if (result.empty()) {
    chat_log << "[Command executed with no output]\n\n";
    chat_log.flush();

    if (exit_code == 0) {
      result = "[Command exited with code 0 and produced no output]\n";
    } else if (exit_code > 0) {
      result = "[Command exited with code " + to_string(exit_code) + " and produced no output. The command may have failed silently -- check your syntax or try a different approach.]\n";
    } else {
      result = "[Command produced no output; exit code could not be determined]\n";
    }
  } else {
    chat_log << "\n\n";
    chat_log.flush();

    // If output was truncated, append truncation notice with exit code.
    if (truncated) {
      string trunc_msg = "\n[Output truncated at " + std::to_string(max_output) + " bytes; exit code " + to_string(exit_code) + "]\n";
      result += trunc_msg;
      if (on_chunk) on_chunk(trunc_msg);
      if (chat_log.is_open()) { chat_log << trunc_msg; chat_log.flush(); }
    } else {
      // Always include exit code so the LLM can distinguish success from failure
      if (exit_code > 0) {
        result = "[Exit code: " + to_string(exit_code) + "]\n" + result;
      }
    }
  }
  return result;
}

map<string, string> FileSystemTools::search_file(const string& path, const string& text, const string& begin_str, const string& end_str) {
  map<string, string> out;
  out["content"] = "";
  out["match_count"] = "0";
  out["actual_start"] = "0";
  out["actual_end"] = "0";
  out["error"] = "";

  // Parse and validate begin/end -- parse as integers first, then validate.
  int begin_line = 1, end_line = -1;
  if (!begin_str.empty()) {
    char* endptr = nullptr;
    long val = strtol(begin_str.c_str(), &endptr, 10);
    // Be forgiving like path: accept a leading positive-integer prefix so a
    // missing PARAM_END (bleeding the next tag) or trailing whitespace still
    // recovers the intended line number.
    if (endptr == begin_str.c_str() || val < 1) {
      out["error"] = "'begin' must be a positive integer.";
      out["display"] = "Search file: " + path + ": " + out["error"];
      return out;
    }
    begin_line = static_cast<int>(val);
  }
  if (!end_str.empty()) {
    char* endptr = nullptr;
    long val = strtol(end_str.c_str(), &endptr, 10);
    // Same forgiveness as begin: a leading non-negative integer prefix wins.
    if (endptr == end_str.c_str() || val < 0) {
      out["error"] = "'end' must be a positive integer.";
      out["display"] = "Search file: " + path + ": " + out["error"];
      return out;
    }
    end_line = static_cast<int>(val);
    if (end_line < 1) end_line = begin_line;
  }

  // A path-only call has neither a pattern nor a range: the defaults would
  // degenerate into "show line 1", a single misleading line.  Reject it
  // explicitly instead, nudging the model toward the two documented forms.
  if (text.empty() && begin_str.empty()) {
    out["error"] = "search_file needs a 'text' pattern or a 'begin'/'end' line range.";
    out["display"] = "Search file: " + path + ": " + out["error"];
    return out;
  }

  // If end was not provided, default it to begin (show that single line).
  if (end_line < 1) end_line = begin_line;

  // Validate range: begin must not exceed end.
  if (begin_line > end_line) {
    out["error"] = "Invalid range: 'begin' (" + to_string(begin_line) + ") is greater than 'end' (" + to_string(end_line) + ").";
    out["display"] = "Search file: " + path + ": " + out["error"];
    return out;
  }

  // If LIM_DEBUG=1, also output full text (truncated in stdout only)
  if (is_debug) {
    string text_str = "\"" + (text.length() > 80 ? text.substr(0, 77) + "..." : text) + "\"";
    log_diagnostic("TEXT: " + text_str);
  }

  // Always output full text to logfile (no truncation)
  log_diagnostic("TEXT: \"" + text + "\"", true /* logOnly */);

  // Unescape search text (LLM provides escaped content per prompt instructions)
  string unescaped_text = text;
  unescape_parameter_tags(unescaped_text);
  unescape_turn_tags(unescaped_text);

  string fullpath = _get_fullpath(path);
  ifstream in_file(fullpath);
  if (!in_file.is_open()) {
    out["error"] = "Failed to open file for reading: " + fullpath;
    out["display"] = "Search file: " + path + ": " + out["error"];
    return out;
  }

  stringstream buffer;
  buffer << in_file.rdbuf();
  string content = buffer.str();
  in_file.close();

  // (Range validation moved earlier, after begin/end parsing.)

  // Line range reading mode: if text is empty and both begin and end are provided, return those lines directly
  if (text.empty() && begin_line <= end_line) {
    vector<string> lines;
    string line;
    stringstream ss(content);
    while (getline(ss, line)) {
      lines.push_back(line);
    }

    // Adjust to 0-based indexing and clamp to valid range
    int start = max(0, begin_line - 1);
    int end = min((int)lines.size() - 1, end_line - 1);

    if (start >= (int)lines.size()) {
      out["error"] = "Line " + to_string(begin_line) + " is beyond the end of file (" + to_string(lines.size()) + " lines).";
      out["display"] = "Search file: " + path + ": " + out["error"];
      return out;
    }

    // Store actual range for display
    out["actual_start"] = to_string(start + 1);
    out["actual_end"] = to_string(end + 1);
    out["match_count"] = "1";

    string result = "Lines " + to_string(start + 1) + "-" + to_string(end + 1) + " of " + path + ":\n";
    for (int i = start; i <= end; i++) {
      result += lines[i] + "\n";
    }

    out["content"] = result;
  } else if (!text.empty()) {
    string result = "";
    int match_count = 0;
    int context = 5;

    size_t pos = 0;

    while ((pos = content.find(unescaped_text, pos)) != string::npos) {
      match_count++;
      if (match_count > 10) {
        result += "... (Truncated after 10 matches)\n";
        break;
      }

      size_t end_pos = pos + unescaped_text.length();

      result += "--- Match " + to_string(match_count) + " ---\n";

      size_t ctx_start = pos;
      size_t ctx_end = end_pos;

      int lines_before = 0;
      while (ctx_start > 0 && lines_before < context) {
        ctx_start--;
        if (content[ctx_start] == '\n') lines_before++;
      }
      // ctx_start sits on the newline ending the first context line (or at file
      // start); step back to that line's beginning so no partial/blank line is emitted.
      size_t line_begin = ctx_start;
      while (line_begin > 0 && content[line_begin - 1] != '\n') line_begin--;
      ctx_start = line_begin;

      int lines_after = 0;
      // Pass the newline terminating each context line. If the match ends mid-line,
      // we must also pass its own terminator first, hence context + 1.
      int after_limit = (end_pos > 0 && content[end_pos - 1] == '\n') ? context : context + 1;
      while (ctx_end < content.length() && lines_after < after_limit) {
        if (content[ctx_end] == '\n') lines_after++;
        ctx_end++;
      }

      result += content.substr(ctx_start, ctx_end - ctx_start);
      pos = end_pos;
    }

    out["match_count"] = to_string(match_count);

    if (match_count > 0) {
      out["content"] = result;
    }
  }

  // Build display string from the final state of out.
  if (out["error"].empty()) {
    int n = atoi(out["match_count"].c_str());
    out["display"] = "Search file: " + path + ": " + to_string(n) + (n == 1 ? " match" : " matches");
  } else {
    out["display"] = "Search file: " + path + ": " + out["error"];
  }
  return out;
}

vector<map<string, string>> FileSystemTools::read_files(const vector<string>& paths) {
  vector<map<string, string>> results;

  // Check if any file is a PDF to determine if we need Docling
  bool needs_pdf_processing = false;
  for (const auto& path : paths) {
    if (_file_ext(path) == ".pdf") {
      needs_pdf_processing = true;
      break;
    }
  }

  // Only start Docling if we have PDF files to process
  NetworkTools net;
  if (needs_pdf_processing) {
    net.start_docling_if_needed();
  }

  for (const auto& path : paths) {
    map<string, string> result;
    result["path"] = path;
    result["content"] = "";
    result["error"] = "";

    // Check if this is a PDF file
    bool is_pdf = (_file_ext(path) == ".pdf");

    if (is_pdf) {
      // Local PDF file - read directly and process with Docling
      cerr << "Processing PDF: " + path << endl;

      ifstream in_file(_get_fullpath(path));
      if (!in_file.is_open()) {
        result["error"] = "Failed to open local PDF file for reading: " + path;
        cerr << "Error: Failed to open local PDF file" << endl;
        results.push_back(result);
        continue;
      }

      stringstream buffer;
      buffer << in_file.rdbuf();
      string pdf_binary = buffer.str();
      in_file.close();

      // Process with Docling using existing NetworkTools member function
      NetworkTools net;
      string content = net.process_pdf_with_docling(pdf_binary);

      if (content.find("[Docling Error") != string::npos ||
          content.find("[Curl Init Failed]") != string::npos) {
        result["error"] = content;
        cerr << "PDF processing failed: " + path << endl;
      } else {
        result["content"] = NetworkTools::limit_context_size(content);
        cerr << "Successfully processed PDF: " + path + " (" + to_string(result["content"].length()) + " bytes)" << endl;
      }
    } else {
      // Regular local text file handling
      ifstream in_file(_get_fullpath(path));
      if (!in_file.is_open()) {
        result["error"] = "Failed to open file for reading: " + path;
        results.push_back(result);
        continue;
      }

      stringstream buffer;
      buffer << in_file.rdbuf();
      string content = buffer.str();

      // Log success without content - only file size, never the actual content
      // Use logOnly=true to ensure content is never shown on stdout or in logfile
      log_diagnostic("Successfully read: " + path + " (size=" + to_string(content.length()) + " bytes)", true /* logOnly */);

      result["status"] = "success";
      result["content"] = content;
    }

    results.push_back(result);
  }

  return results;
}

// Create every missing parent directory of `fullpath` (mkdir -p semantics).
// Fills `created` with the directories actually created (empty if the parent
// already existed) and returns true. On a hard failure -- a path component
// exists but is not a directory, or a mkdir is denied -- sets `error` and
// returns false.
static bool mkdir_p(const string& fullpath, string& created, string& error) {
  string dir = fullpath;
  size_t slash = dir.rfind('/');
  if (slash == string::npos || slash == 0) return true;  // no parent dir, or root
  dir = dir.substr(0, slash);

  for (size_t i = 0; i <= dir.size(); ++i) {
    if (i != dir.size() && dir[i] != '/') continue;  // act only at component ends
    string prefix = dir.substr(0, i);
    if (prefix.empty() || prefix == "/") continue;   // skip root

    struct stat st;
    if (stat(prefix.c_str(), &st) == 0) {
      if (!S_ISDIR(st.st_mode)) {
        error = "Cannot create directory for '" + prefix + "': a path component is not a directory";
        return false;
      }
      continue;  // already a directory
    }
    if (errno != ENOENT) {
      error = "Cannot access '" + prefix + "': " + strerror(errno);
      return false;
    }
    if (mkdir(prefix.c_str(), 0777) == 0) {
      if (!created.empty()) created += ", ";
      created += prefix;
    } else if (errno != EEXIST) {
      error = "Failed to create directory '" + prefix + "': " + strerror(errno);
      return false;
    }  // EEXIST: created concurrently between stat and mkdir; assume a dir
  }
  return true;
}

// Write content over a file in place.  No O_TRUNC and no rename: the inode
// survives, so owner, mode and group are untouched -- a shared repo file stays
// owned by its human user instead of becoming ai:ai, which a temp-plus-rename
// would silently change since chown to another user needs root -- and a kill
// mid-write damages the file (new bytes over an old tail) rather than destroying
// it.  The truncate at the end drops that tail when the new content is shorter;
// growth happens by writing.  fsync before the truncate makes a reported success
// mean the bytes reached disk and not only the page cache.
// Returns 0 on success, 1 when the open failed, 2 when the write, sync or
// truncate failed -- each caller words its own error for each step.
static int write_contents_in_place(const string& fullpath, const string& content) {
  // 0666 matches ofstream's default: umask decides the resulting mode.
  int fd = open(fullpath.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0666);
  if (fd < 0) return 1;
  size_t done = 0;
  bool ok = true;
  while (done < content.size()) {
    ssize_t n = write(fd, content.data() + done, content.size() - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    done += static_cast<size_t>(n);
  }
  // A short write leaves the untouched tail alone: truncating to what landed
  // would discard bytes that are still recoverable.
  if (ok && fsync(fd) != 0) ok = false;
  if (ok && ftruncate(fd, static_cast<off_t>(done)) != 0) ok = false;
  close(fd);
  return ok ? 0 : 2;
}

map<string, string> FileSystemTools::write_file(const string& path, const string& content) {
  string fullpath = _get_fullpath(path);

  // Ensure the parent directory exists (mkdir -p) so a new file in a new
  // directory doesn't fail and force the model to re-emit its content.
  string created_dirs, mkdir_error;
  if (!mkdir_p(fullpath, created_dirs, mkdir_error)) {
    map<string, string> result;
    result["status"] = "error";
    result["error"] = mkdir_error;
    log_diagnostic(mkdir_error, true /* logOnly */);
    return result;
  }

  // Unescape reserved tokens before writing to disk (LLM provides escaped content)
  string writable_content = content;
  unescape_parameter_tags(writable_content);
  unescape_turn_tags(writable_content);

  map<string, string> result;
  int rc = write_contents_in_place(fullpath, writable_content);
  if (rc != 0) {
    result["status"] = "error";
    result["error"] = rc == 1 ? "Failed to open file for writing: " + path
                              : "Write failed for file: " + path;
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }
  result["status"] = "success";
  if (!created_dirs.empty()) result["dirs_created"] = created_dirs;
  // Log success without content - use logOnly=true to ensure content is never shown
  log_diagnostic("Successfully written: " + path + " (size=" + to_string(writable_content.length()) + " bytes)", true /* logOnly */);
  return result;
}

map<string, string> FileSystemTools::edit_file(const string& path, const string& old_str, const string& new_str) {
  // If LIM_DEBUG=1, also output OLD and NEW text (truncated in stdout only)
  if (is_debug) {
    string old_str_trunc = "\"" + (old_str.length() > 80 ? old_str.substr(0, 77) + "..." : old_str) + "\"";
    string new_str_trunc = "\"" + (new_str.length() > 80 ? new_str.substr(0, 77) + "..." : new_str) + "\"";
    log_diagnostic("OLD_TEXT: " + old_str_trunc);
    log_diagnostic("NEW_TEXT: " + new_str_trunc);
  }

  // Always output full OLD and NEW text to logfile (no truncation)
  log_diagnostic("OLD_TEXT: \"" + old_str + "\"", true /* logOnly */);
  log_diagnostic("NEW_TEXT: \"" + new_str + "\"", true /* logOnly */);

  // Unescape reserved tokens (LLM provides escaped content per prompt instructions)
  string unescaped_old = old_str;
  string unescaped_new = new_str;
  unescape_parameter_tags(unescaped_old);
  unescape_parameter_tags(unescaped_new);
  unescape_turn_tags(unescaped_old);
  unescape_turn_tags(unescaped_new);

  string fullpath = _get_fullpath(path);
  ifstream in_file(fullpath);
  if (!in_file.is_open()) {
    map<string, string> result;
    result["status"] = "error";
    result["error"] = "Failed to open file for reading: " + path;
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }

  stringstream buffer;
  buffer << in_file.rdbuf();
  string content = buffer.str();
  in_file.close();

  int changes_count = 0;

  if (unescaped_old.empty()) {
    map<string, string> result;
    result["status"] = "error";
    result["error"] = "OLD_TEXT cannot be empty";
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }

  // Single forward pass: append each unmatched gap and the replacement text
  // to a reserved buffer as matches are found, so the file is copied once
  // instead of an O(n) memmove per occurrence.  The scan resumes in the
  // untouched suffix after each match -- the replacement text itself is
  // never rescanned -- the same boundary the replace loop's cursor landed
  // on, so the match set, order, and changes_count are unchanged.
  string replaced;
  replaced.reserve(content.size());
  size_t i = 0;
  while (i < content.size()) {
    size_t m = content.find(unescaped_old, i);
    if (m == string::npos) break;
    replaced.append(content, i, m - i);
    replaced += unescaped_new;
    changes_count++;
    i = m + unescaped_old.size();
  }
  if (changes_count > 0) {
    replaced.append(content, i, content.size() - i);
    content = std::move(replaced);
  }

  if (changes_count == 0) {
    map<string, string> result;
    result["status"] = "error";
    result["error"] = "String not found in file. Ensure the OLD_TEXT exactly matches the file contents, including all whitespace and newlines.";
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }

  if (content.empty()) {
    map<string, string> result;
    result["status"] = "error";
    result["error"] = "CRITICAL ERROR: Content is empty - refusing to write empty file";
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }

  int rc = write_contents_in_place(fullpath, content);
  map<string, string> result;
  if (rc != 0) {
    result["status"] = "error";
    // The stream state used to be checked after close(), which clears it -- a
    // failed edit write could report success.  The helper reports per step.
    result["error"] = rc == 1 ? "Failed to open file for writing after edit"
                              : "Write failed after edit for file: " + path;
    log_diagnostic(result["error"], true /* logOnly */);
    return result;
  }
  result["status"] = "updated";
  result["changes"] = to_string(changes_count);
  return result;
}
