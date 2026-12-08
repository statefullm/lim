#include "tools.h"
#include "filesystem.h"
#include "network.h"
#include "parsers.h"
#include "tokens.h"
#include "output.h"
#include "session_utils.h"
#include <map>
#include <cstring>
#include <signal.h>

using namespace std;
using namespace Tokens;

extern volatile sig_atomic_t stop_generation;
extern bool is_debug;


const string PATH_NEWLINE_ERROR = "System Error: Invalid tool format. The path parameter contains newlines or a parameter tag, likely because a " + string(PARAM_END) + " closing tag is missing.";
// Policy note attached when a spurious edge newline was losslessly trimmed
// (EdgeHandling::Trimmed): the trimming applies ONLY to path-style values,
// never to actual content (old/new/content/text), where a newline is a real
// character.  Stated in the note so the model does not generalize the
// trimming to content it emits.
static const string EDGE_TRIM_NOTE = "I remove spurious newlines ONLY in paths, never in actual content.";
const string PATHS_NEWLINE_ERROR = "System Error: Invalid tool format. The paths parameter contains newlines or a parameter tag, likely because a " + string(PARAM_END) + " closing tag is missing. List multiple paths comma-separated on a single line.";
bool param_has_newline(const string& s) {
  return s.find('\n') != string::npos || s.find('\r') != string::npos;
}
// A path/paths value containing a parameter tag means its closing PARAM_END
// was missing and the value bled into following parameter text (with or
// without newlines).  Paths never legitimately contain PARAM_START, so this
// is a safe structural signal.  Deliberately NOT applied to content-style
// values (old/new, content), which may legitimately contain raw parameter
// tags -- e.g., when editing files that contain XML-like text.
static bool path_value_malformed(const string& s) {
  return param_has_newline(s) || s.find(PARAM_START) != string::npos;
}

// Spurious edge newlines are the common 0-match / mismatch cause (Rule 2:
// the value must abut its tags). State the defect plainly, give the fix as
// the primary imperative, and show the edge anchored to the parameter tag
// (the closing tag denoted PARAM_END, which the system prompt defines) so
// the model can verify it against its own output. Returns the warning
// block, or an empty string if neither edge has a newline.
// handling selects the corrective sentence to match how the value was
// actually treated:
//   Retry   -- value used as-is and the call FAILED (content params:
//              old/new/text): imperative to fix the call and re-issue.
//   Trimmed -- spurious edge newline removed before use, call succeeded
//              (path/paths): EDGE_TRIM_NOTE + "Keep ...".
//   Passed  -- value used as-is, newline included, call succeeded
//              (command/query: the shell / search engine tolerates it):
//              warns to teach the model, without claiming any removal.
// allowed_trailing: number of trailing newlines the value may end with
// without a warning (default 0: any one warns).  write_file content
// passes 1: for full-file content a single trailing newline is the POSIX
// end-of-file terminator, not an artifact; two or more still means a
// stray newline before the closing tag (or a blank line at EOF).
enum class EdgeHandling { Retry, Trimmed, Passed };
// Leading / trailing newline counts, shared by the edge-newline note and by
// the edit_file caller, which compares old's and new's edge counts.
static size_t count_leading_newlines(const string& s) {
  size_t n = 0;
  while (n < s.size() && s[n] == '\n') ++n;
  return n;
}
static size_t count_trailing_newlines(const string& s) {
  size_t n = 0;
  while (n < s.size() && s[s.size() - 1 - n] == '\n') ++n;
  return n;
}
static string edge_newline_warning(const string& value, const char* param_name, EdgeHandling handling = EdgeHandling::Retry, size_t allowed_trailing = 0, size_t allowed_leading = 0) {
  auto remedy = [&](const string& core, bool plural = false) {
    switch (handling) {
      case EdgeHandling::Retry:   return "Put " + core + " and retry.\n";
      case EdgeHandling::Trimmed: return EDGE_TRIM_NOTE + " Keep " + core + ".\n";
      case EdgeHandling::Passed:  return "It was used as-is, newline" + string(plural ? "s" : "") + " included. Keep " + core + ".\n";
    }
    return string();
  };
  string warning;
  bool past = handling != EdgeHandling::Retry;
  size_t leading_nl = count_leading_newlines(value);
  size_t trailing_nl = count_trailing_newlines(value);
  // One note template for both edges; each block supplies only its own
  // truncation and the call snippet that shows the offending edge bytes.
  auto edge_note = [&](const char* pos_past, const char* pos_pres, const char* edge, size_t n, const string& tag, const string& core, const string& snippet) {
    bool plural = n > 1;
    string verb = past ? (plural ? "were" : "was") : (plural ? "are" : "is");
    if (!warning.empty()) warning += "\n";
    warning += "Your " + string(param_name) + " value " + (past ? pos_past : pos_pres) + " with "
               + (plural ? to_string(n) + " " + edge + " newlines" : string("a ") + edge + " newline")
               + ": " + tag + " " + (past ? "was" : "is") + " on a separate line, so the newline" + (plural ? "s " : " ") + verb + " part of the value.\n";
    warning += remedy(core, plural);
    warning += string("Your call ") + (past ? pos_past : pos_pres) + " with: \"" + snippet + "\"";
  };
  if (value.size() > 1 && leading_nl > allowed_leading) {
    string head = value.substr(leading_nl);
    if (head.size() > 10) head = head.substr(0, 10) + "...";
    string open_tag = string(PARAM_START) + param_name + TAG_CLOSE;
    edge_note("began", "begins", "leading", leading_nl, open_tag,
              "the value on the same line as " + open_tag,
              open_tag + string(leading_nl, '\n') + head);
  }
  if (value.size() > 1 && trailing_nl > allowed_trailing) {
    string tail = value.substr(0, value.size() - 1);
    if (tail.size() > 10) tail = "..." + tail.substr(tail.size() - 10);
    edge_note("ended", "ends", "trailing", trailing_nl, PARAM_END,
              string(PARAM_END) + " immediately after the last character of the value",
              tail + "\n" + PARAM_END);
  }
  return warning;
}

// Note-on-success for a param whose edge newline was trimmed (path/paths)
// or passed through as-is (command/query): the call already ran, so this is
// informational, not a retry imperative. Prepend it to 'result' (LLM-facing
// only, not the browser display, matching the text/old warnings). No-op if
// the emitted value had no edge newline.  'value' is the parameter value
// the branch already extracted (quote-stripped, untrimmed): passing it in
// keeps the note from re-parsing the call for every parameter.
static void prepend_edge_newline_note(string& result, const string& value, const char* param_name, EdgeHandling handling, size_t allowed_trailing = 0, size_t allowed_leading = 0) {
  string note = edge_newline_warning(value, param_name, handling, allowed_trailing, allowed_leading);
  if (!note.empty()) result = note + "\n\n" + result;
}

// Tool metadata: required parameters per tool.
struct ToolSpec { string name; vector<string> params; };
static const vector<ToolSpec> tool_specs = {
  {"read_files",  {"paths"}},
  {"search_file", {"path"}},
  {"write_file",  {"path", "content"}},
  {"edit_file",   {"path", "old", "new"}},
  {"exec_shell",  {"command"}},
  {"web_search",  {"query"}}
};

// Look up a tool's spec by name; nullptr if the tool is unknown.
static const ToolSpec* find_spec(const string& tool_name) {
  for (const auto& spec : tool_specs) {
    if (spec.name == tool_name) return &spec;
  }
  return nullptr;
}

static vector<string> find_missing_params(const string& tool_name, const string& tool_call) {
  vector<string> missing;
  const ToolSpec* spec = find_spec(tool_name);
  if (spec == nullptr) return missing;  // unknown tool returns empty
  for (const auto& param : spec->params) {
    // Same tag matching as the extractors (canonical or bare tag form),
    // so a call the parser would accept is not rejected here.
    if (!param_present(tool_call, param)) {
      missing.push_back(param);
    }
  }
  return missing;
}

static bool check_params(const string& tool_name, const string& tool_call) {
  return find_missing_params(tool_name, tool_call).empty();
}

// Comma-separated list of parameter names in exact tag form
// (e.g., "PARAM_START + path + TAG_CLOSE, PARAM_START + old + TAG_CLOSE").
// Showing the actual tags -- not bare quoted names -- pins the
// PARAM_START + name + TAG_CLOSE format the model must reproduce, so the
// missing-parameter error leaves no room for the model to invent a
// bare-tag-style alias.
static string format_param_list(const vector<string>& params) {
  string s;
  for (size_t i = 0; i < params.size(); i++) {
    if (i > 0) s += ", ";
    s += string(PARAM_START) + params[i] + TAG_CLOSE;
  }
  return s;
}

// A tool's required parameters in exact tag form; used in the
// missing-parameter error so the LLM sees the tool's full contract.
static string required_params_list(const string& tool_name) {
  const ToolSpec* spec = find_spec(tool_name);
  if (spec == nullptr) return "";
  return format_param_list(spec->params);
}

static string join_paths(const vector<string>& paths) {
  string s = "\"";
  for (size_t i = 0; i < paths.size(); i++) {
    if (i > 0) s += "\", \"";
    s += paths[i];
  }
  s += "\"";
  return s;
}

static bool is_known_tool(const string& name) {
  return find_spec(name) != nullptr;
}

// Build the standard error message for an unrecognized tool name.
static string unknown_tool_error(const string& name) {
  string avail;
  for (const auto& spec : tool_specs) {
    if (!avail.empty()) avail += ", ";
    avail += spec.name;
  }
  return "Error: Unknown tool '" + name + "'. Available tools: " + avail + ".";
}


// Value-level check shared by the correction gate: true when the tool's
// path/paths parameters are malformed: either they contain an INTERNAL
// newline (a non-protocol newline-separated list), or they contain a
// parameter tag (PARAM_START) because a missing PARAM_END closing tag
// bled the value into following parameter text, with or without
// newlines.  Leading/trailing newlines are trimmed first, since paths
// never contain newlines.  Mirrors the checks at execution time so a
// "corrected" call still carrying a malformed path is rejected at the
// gate rather than injected and striking again at execution
// (validate/execute asymmetry).
static bool path_params_malformed(const string& tool_name, const string& tool_call) {
  if (tool_name == "read_files") {
    return path_value_malformed(trim_chars(extract_raw_arg_bounded(tool_call, "paths"), " \t\r\n"));
  }
  if (tool_name == "search_file" || tool_name == "write_file" || tool_name == "edit_file") {
    return path_value_malformed(extract_path_arg(tool_call));
  }
  return false;
}

bool validate_tool_call(const string& tool_call) {
  size_t ns = tool_call.find(FUNC_START);
  if (ns == string::npos) return false;
  ns += string(FUNC_START).length();
  size_t ne = tool_call.find(TAG_CLOSE, ns);
  if (ne == string::npos) return false;

  string raw_name = tool_call.substr(ns, ne - ns);
  // Strip stray quotes from the name.
  string clean_name = strip_quotes_from_name(raw_name);

  if (!is_known_tool(clean_name)) return false;
  if (!check_params(clean_name, tool_call)) return false;
  if (path_params_malformed(clean_name, tool_call)) return false;
  return true;
}

ToolResult execute_tool_call(const string& tool_call_in, SessionState& state) {
  ToolResult out;
  string display_result = "";
  string result = "";
  string tool_name = "";
  // Mutable copy of the tool call, since we may need to inject params.
  string tool_call = tool_call_in;
  size_t ns = tool_call.find(FUNC_START);
  if (ns != string::npos) {
    ns += string(FUNC_START).length();
    size_t ne = tool_call.find(TAG_CLOSE, ns);
    if (ne != string::npos) {
      tool_name = tool_call.substr(ns, ne - ns);
    }
  }

  // Strip stray quotes from the tool name (e.g., "exec_shell" -> exec_shell).
  tool_name = strip_quotes_from_name(tool_name);

  // Check for interrupt before starting tool execution
  if (stop_generation) { out.content = "[Tool interrupted by user]"; return out; }

  // If this is an edit_file call missing a path (canonical or bare form)
  // but we just did a search_file, inject the inferred path into the call
  // before validation so check_params passes.
  bool path_inferred = false;
  if (tool_name == "edit_file" && !state.last_search_path.empty()) {
    if (!param_present(tool_call, "path")) {
      size_t inject_at = tool_call.find(TAG_CLOSE, ns);
      if (inject_at != string::npos) {
        string injection = string(PARAM_START) + "path" + TAG_CLOSE + state.last_search_path + PARAM_END;
        tool_call = tool_call.substr(0, inject_at + 1) + injection + tool_call.substr(inject_at + 1);
        path_inferred = true;
      }
    }
  }

  // Validate: is this a recognized tool with required parameters?
  out.recognized = is_known_tool(tool_name);
  out.params_valid = check_params(tool_name, tool_call);
  out.parsed_tool_name = tool_name;

  if (!out.recognized) {
    out.content = unknown_tool_error(tool_name);
    out.is_error = true;
    return out;
  }
  if (!out.params_valid) {
    vector<string> missing = find_missing_params(tool_name, tool_call);
    string missing_list = format_param_list(missing);
    // Targeted and fed back as an ordinary tool result: a recognized tool
    // whose required parameter is absent -- either simply not provided, or
    // made unparseable by a forgotten closing tag (PARAM_END).  This is the
    // model's one quick self-fix chance (tool_executor feeds the error
    // straight back and latches it); only a repeat minor error before any
    // non-minor tool call is routed through the correction cycle.  Naming
    // the tool, the missing parameter(s), and the tool's full required set
    // -- plus the PARAM_END hint -- covers both causes without inviting wild
    // theories (escaping, truncation, FS bugs).
    out.content = "Error: Missing required parameter(s) for " + tool_name + ": " + missing_list + ". Re-issue the call with all required parameters (" + required_params_list(tool_name) + "). Did you forget " + string(PARAM_END) + " in your tool call?";
    out.display = "Missing parameter(s) for " + tool_name + ": " + missing_list;
    out.is_error = true;
    return out;
  }

  if (tool_name == "read_files") {
    // Paths never contain newlines: leading/trailing newlines are just the
    // model placing the value on its own line, and are trimmed.  Any
    // REMAINING (internal) newline means a missing PARAM_END closing tag or
    // a newline-separated list (an LLM habit, not our protocol: multiple
    // paths are comma-separated on one line); a parameter tag in the
    // trimmed value likewise signals a missing closing tag.  Route it
    // through the correction cycle instead of silently splitting it.
    string paths_raw = extract_raw_arg_bounded(tool_call, "paths");
    if (path_value_malformed(trim_chars(paths_raw, " \t\r\n"))) {
      out.content = PATHS_NEWLINE_ERROR; out.is_error = true; out.malformed_schema = true; return out;
    }
    vector<string> paths = extract_array_arg_bounded(tool_call, "paths");
    if (!paths.empty()) {
      log_tool_diagnostic("read_files(" + join_paths(paths) + ")");
      FileSystemTools fs;
      NetworkTools net;
      result = "Files content:\n";
      prepend_edge_newline_note(result, strip_quotes(paths_raw), "paths", EdgeHandling::Trimmed);

      vector<string> local_paths_to_read;

      for (const auto& path : paths) {
        bool is_url = (path.find("http://") == 0 || path.find("https://") == 0);

        if (!is_url && state.file_cache.count(path)) {
          // Verify cached fingerprint matches current file metadata (mtime:size).
          string fp = file_fingerprint(path);
          if (!fp.empty() && state.file_cache[path] == fp) {
            // Fingerprint matches - cache hit.
            result += "Path: " + path + "\n";
            result += "[cached]\n";
            result += "---\n";
            display_result += (display_result.empty() ? "Read files: " : "\n            ") + path + " (cached)";
            continue;
          }
          // Fingerprint changed or stat failed - fall through to re-read.
        }
        if (is_url) {
          auto url_results = net.fetch_urls({path});
          for (const auto& file : url_results) {
            string f_path, f_content, f_error;
            if (file.count("path")) f_path = file.at("path");
            if (file.count("content")) f_content = file.at("content");
            if (file.count("error")) f_error = file.at("error");
            result += "Path: " + f_path + "\n";
            result += "Content:\n" + f_content + "\n";
            if (!f_error.empty()) result += "Error: " + f_error + "\n";
            result += "---\n";

            // URLs are not cached - they're always re-fetched.

            if (!f_error.empty()) {
              display_result += (display_result.empty() ? "Read files: " : "\n            ") + f_path + ": " + f_error;
            } else {
              display_result += (display_result.empty() ? "Read files: " : "\n            ") + f_path + ": " + to_string(f_content.length()) + " bytes";
            }
          }
        } else {
          local_paths_to_read.push_back(path);
        }
      }

      if (!local_paths_to_read.empty()) {
        auto results = fs.read_files(local_paths_to_read);
        for (const auto& file : results) {
          string f_path, f_content, f_error;
          if (file.count("path")) f_path = file.at("path");
          if (file.count("content")) f_content = file.at("content");
          if (file.count("error")) f_error = file.at("error");
          result += "Path: " + f_path + "\n";
          result += "Content:\n" + f_content + "\n";
          if (!f_error.empty()) result += "Error: " + f_error + "\n";
          result += "---\n";

          if (f_error.empty() && !f_path.empty()) state.file_cache[f_path] = file_fingerprint(f_path);

          if (!f_error.empty()) {
            display_result += (display_result.empty() ? "Read files: " : "\n            ") + f_path + ": " + f_error;
          } else {
            display_result += (display_result.empty() ? "Read files: " : "\n            ") + f_path + ": " + to_string(f_content.length()) + " bytes";
          }
        }
      }
    } else {
      result = "Error: No paths provided to read_files";
    }
  } else if (tool_name == "search_file") {
    string path_raw = extract_string_arg_bounded(tool_call, "path");
    string path = trim_chars(path_raw, " \t\r\n");
    if (path_value_malformed(path)) { out.content = PATH_NEWLINE_ERROR; out.is_error = true; out.malformed_schema = true; return out; }
    string text = extract_string_arg_bounded(tool_call, "text");
    // Numeric args: all whitespace is trimmable (strtol would skip it
    // anyway) -- trimming here keeps the diagnostic label tight
    // ("lines 1349-1354", not "lines 1349 -1354").
    string begin_str = trim_chars(extract_string_arg_bounded(tool_call, "begin"), " \t\r\n");
    string end_str = trim_chars(extract_string_arg_bounded(tool_call, "end"), " \t\r\n");
    if (!path.empty()) {
      string search_label = "search_file(\"" + path + "\"";
      if (!begin_str.empty() && !end_str.empty()) {
        search_label += ", lines " + begin_str + "-" + end_str;
      } else if (!begin_str.empty()) {
        search_label += ", line " + begin_str;
      } else if (!end_str.empty()) {
        search_label += ", lines 1-" + end_str;
      } else if (!text.empty()) {
        // Truncate long search text for the diagnostic label.
        string short_text = text.length() > 60 ? text.substr(0, 57) + "..." : text;
        search_label += ", \"" + short_text + "\"";
      }
      search_label += ")";
      log_tool_diagnostic(search_label);
      // Remember this path for edit_file inference.
      state.last_search_path = path;

      FileSystemTools fs;
      auto result_map = fs.search_file(path, text, begin_str, end_str);

      string r_content, r_error, r_display;
      if (result_map.count("content")) r_content = result_map.at("content");
      if (result_map.count("error")) r_error = result_map.at("error");
      if (result_map.count("display")) r_display = result_map.at("display");

      // Build the LLM-facing result string
      if (!r_error.empty()) {
        result = "Error: " + r_error;
        out.is_error = true;
      } else if (r_content.empty()) {
        // A 0-match is a legitimate negative answer, not an error. The
        // guidance goes before the rejection line: a model certain the text
        // exists stops reading at it and suspects the tool or the file.
        result = edge_newline_warning(text, "text");
        if (result.empty()) {
          result = "Re-verify TEXT matches the file byte-for-byte (no stray whitespace at either end).";
        } else {
          // The edge newline explains the 0 matches: frame it as an
          // operator correction (plain user turn, high_attention) so the
          // cause lands with scolding-level attention.
          result = "Your search_file call was malformed, so it searched the wrong bytes:\n" + result;
          out.high_attention = true;
        }
        result += "\n"+path+" has 0 matches for that exact TEXT.";
      } else {
        result = r_content;
      }

      display_result = r_display;
      prepend_edge_newline_note(result, path_raw, "path", EdgeHandling::Trimmed);
    } else {
      result = "Error: path is required for search_file";
    }
  } else if (tool_name == "write_file") {
    string path_raw = extract_string_arg_bounded(tool_call, "path");
    string path = trim_chars(path_raw, " \t\r\n");
    if (path_value_malformed(path)) { out.content = PATH_NEWLINE_ERROR; out.is_error = true; out.malformed_schema = true; return out; }
    string content = extract_string_arg_bounded(tool_call, "content");
    state.file_cache.erase(path);
    out.is_mutating = true;
    if (!path.empty()) {
      log_tool_diagnostic("write_file(\"" + path + "\")");
      FileSystemTools fs;
      auto result_map = fs.write_file(path, content);
      string r_status, r_error, r_dirs;
      if (result_map.count("status")) r_status = result_map.at("status");
      if (result_map.count("error")) r_error = result_map.at("error");
      if (result_map.count("dirs_created")) r_dirs = result_map.at("dirs_created");
      result = "Status: " + r_status;
      if (!r_error.empty()) {
        result += ", Error: " + r_error;
        out.is_error = true;
        display_result = "Write file: " + path + ": " + r_error;
      } else {
        display_result = "Write file: " + path + ": " + to_string(content.length()) + " bytes";
        if (!r_dirs.empty()) {
          result += "; created directories: " + r_dirs;
          display_result += " (created directories)";
        }
      }
      prepend_edge_newline_note(result, path_raw, "path", EdgeHandling::Trimmed);
      // allowed_trailing=1: a single trailing newline is the file's POSIX
      // EOF terminator, not an artifact; two or more still warns.
      prepend_edge_newline_note(result, content, "content", EdgeHandling::Passed, 1);
    } else {
      result = "Error: No path provided to write_file";
    }
  } else if (tool_name == "edit_file") {
    string path_raw = extract_string_arg_bounded(tool_call, "path");
    string path = trim_chars(path_raw, " \t\r\n");
    if (path_value_malformed(path)) { out.content = PATH_NEWLINE_ERROR; out.is_error = true; out.malformed_schema = true; return out; }

    string old_str = extract_string_arg_bounded(tool_call, "old");
    string new_str = extract_string_arg_bounded(tool_call, "new");
    state.file_cache.erase(path);
    out.is_mutating = true;
    if (!path.empty()) {
      log_tool_diagnostic("edit_file(\"" + path + "\")");
      if (path_inferred && is_debug) {
        diag("System: edit_file path " + path + " inferred from preceding search_file.", "\033[2;90m");
      }

      FileSystemTools fs;
      auto result_map = fs.edit_file(path, old_str, new_str);
      string r_status, r_changes, r_error;
      if (result_map.count("status")) r_status = result_map.at("status");
      if (result_map.count("changes")) r_changes = result_map.at("changes");
      if (result_map.count("error")) r_error = result_map.at("error");
      result = "Status: " + r_status;
      if (!r_changes.empty()) {
        int n = atoi(r_changes.c_str());
        result += ", " + to_string(n) + (n == 1 ? " change" : " changes");
        display_result = "Edit file: " + path + ": " + to_string(n) + (n == 1 ? " change" : " changes");
      } else {
        display_result = "Edit file: " + path;
      }
      if (!r_error.empty()) {
        // Check for expected edit errors (mismatch)
        bool mismatch = r_error.find("not found") != string::npos ||
                        r_error.find("exact match") != string::npos;
        out.is_error = true;
        out.is_expected_error = mismatch;
        string error_line = result + ", Error: " + r_error;
        if (mismatch) {
          string warning = edge_newline_warning(old_str, "old");
          if (!warning.empty()) {
            error_line = "Your edit_file call was malformed, so it could not match the file:\n" + warning + "\n" + error_line;
            out.high_attention = true;
          }
        }
        result = error_line;
      }
      prepend_edge_newline_note(result, path_raw, "path", EdgeHandling::Trimmed);
      // On an edge where old carries the same newline count as new, the note
      // is suppressed: equal old/new edge counts are the symmetric signature
      // of the model not gluing the tag to the content (harmless once the edit
      // matched), not a real defect.  Unequal counts mean new adds or drops a
      // line break relative to old, which still warrants the note.
      size_t old_lead = count_leading_newlines(old_str);
      size_t new_lead = count_leading_newlines(new_str);
      size_t old_trail = count_trailing_newlines(old_str);
      size_t new_trail = count_trailing_newlines(new_str);
      prepend_edge_newline_note(result, new_str, "new", EdgeHandling::Passed,
                                new_trail == old_trail ? new_trail : 0,
                                new_lead == old_lead ? new_lead : 0);
      if (r_error.empty()) {
        // The reverse asymmetry the `new` note cannot see: old carries more
        // edge newlines than new, so the replacement consumed line breaks
        // (lines merge).
        auto drop_note = [&result](const char* verb, const char* edge, size_t old_n, size_t new_n) {
          if (old_n > new_n)
            result += string("\n\nNote: old ") + verb + " with " + to_string(old_n) + " " + edge + " newline" + (old_n == 1 ? "" : "s") + ", new with fewer: the replacement consumed the difference.";
        };
        drop_note("began", "leading", old_lead, new_lead);
        drop_note("ended", "trailing", old_trail, new_trail);
      }
    } else {
      result = "Error: No path provided to edit_file";
    }
  } else if (tool_name == "exec_shell") {
    // The command is passed to the shell as-is, edge newline included: the
    // shell tolerates it, so altering the value would tamper with what the
    // model emitted.  A spurious edge newline gets a warning note (Passed)
    // to teach the model to keep the value on one line, not a failure.
    string command = extract_string_arg_bounded(tool_call, "command");
    // Label every call, matching the other tools.
    if (!command.empty()) log_tool_diagnostic("exec_shell(\"" + command + "\")");
    if (!command.empty()) {
      out.is_mutating = true;
      FileSystemTools fs;
      // Stream output to browser in real-time as the command produces it.
      // Output is wrapped in a green .tool-result box and streamed incrementally
      // via SEG_HTML so all chunks coalesce into a single scrolling <pre><code> block.
      // Defer opening the box until the first chunk arrives so empty results are hidden.
      bool box_opened = false;
      result = fs.exec_shell(
        command,
        nullptr,  // no on_open: the result box opens on the first chunk
        [&box_opened](const string& chunk) {
          // On first chunk, open the green tool-result box before streaming content.
          if (!box_opened) {
            stream_html("\n\n<div class='tool-result'><pre><code>");
            box_opened = true;
          }
          // Stream raw command output inside the green box as HTML-escaped text.
          // All SEG_HTML segments coalesce, so this builds up incrementally
          // within the same <pre><code> block.
          stream_html(html_escape(chunk));
        },
        [&box_opened](const string&) {
          // Close the code fence and tool-result div only if we opened it.
          if (box_opened) {
            stream_html("</code></pre></div>\n\n");
          }
        }
        );
      // Warn (informational note) if a spurious edge newline was passed
      // through as-is; the command still ran. LLM-facing only, like
      // path/paths.
      prepend_edge_newline_note(result, command, "command", EdgeHandling::Passed);
      // Don't show a separate summary box -- output is already streamed inside the green box above.
      display_result = "";
    } else {
      result = "Error: No command provided to exec_shell";
    }
  } else if (tool_name == "web_search") {
    // The query is URL-encoded before it goes on the wire and search
    // engines ignore edge whitespace, so an edge newline is harmless: pass
    // it through as-is rather than alter the value.  A spurious edge
    // newline gets a warning note (Passed) to teach the model to keep the
    // value on one line, not a failure.
    string query = extract_string_arg_bounded(tool_call, "query");
    // Label every call, matching the other tools.
    if (!query.empty()) log_tool_diagnostic("web_search(\"" + query + "\")");
    if (!query.empty()) {
      NetworkTools net;
      result = net.web_search(query);
      // Warn (informational note) if a spurious edge newline was passed
      // through as-is; the search still ran. LLM-facing only, like
      // path/paths.
      prepend_edge_newline_note(result, query, "query", EdgeHandling::Passed);
      display_result = "Web search: \"" + query + "\"";
      // Count results
      int n_results = 0;
      size_t wp = 0;
      while ((wp = result.find("Title:", wp)) != string::npos) {
        n_results++;
        wp += 6;
      }
      display_result += ": " + to_string(n_results) + (n_results == 1 ? " result" : " results");
    } else {
      result = "Error: No query provided to web_search";
    }
  } else {
    result = unknown_tool_error(tool_name);
  }

  out.content = result;
  out.display = display_result;
  if (out.is_error) return out;
  // Detect error from content string as fallback for tools that set result but not is_error
  if (result.find("Error:") != string::npos) {
    out.is_error = true;
  }

  // Propagate path_inferred to the result so tool_executor can skip malformed handling.
  out.path_inferred = path_inferred;

  // Clear last_search_path after any non-search_file tool, so path inference
  // only applies when edit_file immediately follows search_file.
  if (tool_name != "search_file") {
    state.last_search_path.clear();
  }

  return out;
}
