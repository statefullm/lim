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
#include <vector>

using namespace std;
using namespace Tokens;

extern volatile sig_atomic_t stop_generation;
extern bool is_debug;


const string PATH_NEWLINE_ERROR = "System Error: Invalid tool format. The path parameter contains newlines or a parameter tag, likely because a " + string(PARAM_END) + " closing tag is missing.";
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
// A failed edit_file / search_file whose OLD / TEXT carried an edge newline
// is that failure's cause: the newline is part of the value, so the bytes
// matched or searched were wrong.  State the defect plainly, give the fix as
// the primary imperative, and show the edge anchored to the parameter tag
// (the closing tag denoted PARAM_END, which the system prompt defines) so
// the model can verify it against its own output.  Returns the warning
// block, or an empty string if neither edge has a newline.
static string edge_newline_warning(const string& value, const char* param_name) {
  string warning;
  size_t leading_nl = count_leading_newlines(value);
  size_t trailing_nl = count_trailing_newlines(value);
  // One template for both edges; each block supplies only its own position
  // word, truncation, and the call snippet showing the offending edge bytes.
  auto edge_note = [&](const char* pos, const char* edge, size_t n, const string& tag, const string& core, const string& snippet) {
    bool plural = n > 1;
    if (!warning.empty()) warning += "\n";
    warning += "Your " + string(param_name) + " value " + string(pos) + " with "
               + (plural ? to_string(n) + " " + edge + " newlines" : string("a ") + edge + " newline")
               + ": " + tag + " is on a separate line, so the newline" + (plural ? "s are" : " is") + " part of the value.\n";
    warning += "Put " + core + " and retry.\n";
    warning += "Your call " + string(pos) + " with: \"" + snippet + "\"";
  };
  if (value.size() > 1 && leading_nl > 0) {
    string head = value.substr(leading_nl);
    if (head.size() > 10) head = head.substr(0, 10) + "...";
    string open_tag = string(PARAM_START) + param_name + TAG_CLOSE;
    edge_note("begins", "leading", leading_nl, open_tag,
              "the value on the same line as " + open_tag,
              open_tag + string(leading_nl, '\n') + head);
  }
  if (value.size() > 1 && trailing_nl > 0) {
    string tail = value.substr(0, value.size() - 1);
    if (tail.size() > 10) tail = "..." + tail.substr(tail.size() - 10);
    edge_note("ends", "trailing", trailing_nl, PARAM_END,
              string(PARAM_END) + " immediately after the last character of the value",
              tail + "\n" + PARAM_END);
  }
  return warning;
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

// Reduce a tool call to its content -- the tool name and the parameter tags --
// by removing the function tag's structure: FUNC_START at the front, FUNC_END
// at the back, and the FUNC_CLOSE between them.  The markers bound the call,
// they are not content, and a parameter whose closing tag was forgotten would
// otherwise run its value past the close.  The FUNC_CLOSE is structure while
// that last parameter closed; with the close forgotten the tail '>' is the
// value's last byte or the model's own close, indistinguishably, and it goes
// with the function.  Whitespace may sit after the close or between the
// pieces, so each is matched at the last non-whitespace byte rather than at
// the end of the string.  Call once the tool name has been read.  The front
// erase applies only when the string begins with FUNC_START: execute_tool_call
// gets a call sliced at that index, validate_tool_call the whole call, which
// keeps its front and still gets the back stripped.
static void strip_call_structure(string& tool_call) {
  const size_t fs_len = strlen(FUNC_START);
  if (tool_call.size() >= fs_len && tool_call.compare(0, fs_len, FUNC_START) == 0)
    tool_call.erase(0, fs_len);
  const string close_tag(1, FUNC_CLOSE);
  const vector<string> tail_pieces = { string(FUNC_END), close_tag };
  for (const string& piece : tail_pieces) {
    const size_t end = tool_call.find_last_not_of(" \t\r\n");
    if (end == string::npos || end + 1 < piece.size()) break;
    if (tool_call.compare(end + 1 - piece.size(), piece.size(), piece) != 0) break;
    tool_call.erase(end + 1 - piece.size());
  }
}

// The parameter tag whose closing tag is missing, in exact tag form: the first
// PARAM_START in the call that no PARAM_END follows.  Empty when every
// parameter tag is closed.  Every parameter is
// closed before the next one opens, and a block left open runs its value to the
// end of the call.
static string unclosed_param_tag(const string& tool_call) {
  const size_t ps_len = strlen(PARAM_START);
  for (size_t pos = 0; (pos = tool_call.find(PARAM_START, pos)) != string::npos;
       pos += ps_len) {
    if (tool_call.find(PARAM_END, pos + ps_len) != string::npos) continue;
    const size_t from = pos + ps_len;
    const size_t close = tool_call.find(TAG_CLOSE, from);
    if (close == string::npos) return "";  // no name to report
    return format_param_list({ tool_call.substr(from, close - from) });
  }
  return "";
}

// A call can fail for want of a required parameter without omitting it: a broken
// delimiter leaves the tag unparseable, so the parameter reads as absent and the
// missing-parameter error names a symptom.  Both shapes below are examined only
// after the call has already failed, so no accepted call is affected and the
// generic message stays the fallback whenever nothing concrete can be said.
//
// One: PARAM_START + a name from PARAM_NAMES + bytes before TAG_CLOSE.  A valid
// tag closes its NAME immediately, so anything between them leaves the NAME
// unmatched.  The longest known name wins, so a shorter name is never read as a
// prefix of a longer one.
// Two: an opener inside a block that was never closed, in either accepted form
// (canonical or bare alias).  The walk stays in that block's value, so a tag
// written there is content and names no parameter.  Reported only when the
// swallowed tag is one of the missing required parameters -- what makes the
// absence a consequence rather than a cause.
static string delimiter_defect(const string& tool_call, const string& tool_name,
                               const vector<string>& missing) {
  const size_t ps_len = strlen(PARAM_START);

  // One: a known NAME carrying bytes before its TAG_CLOSE.
  for (size_t pos = 0; (pos = tool_call.find(PARAM_START, pos)) != string::npos;
       pos += ps_len) {
    const size_t from = pos + ps_len;
    const size_t close = tool_call.find(TAG_CLOSE, from);
    // The NAME runs to TAG_CLOSE, or to the end of the call when it never comes.
    const string name = tool_call.substr(from, close == string::npos ? string::npos : close - from);
    size_t known = 0;
    for (const char* candidate : PARAM_NAMES) {
      const size_t len = strlen(candidate);
      if (len > known && name.compare(0, len, candidate) == 0) known = len;
    }
    if (known == 0 || known == name.size()) continue;  // no known name mangled
    // Show the intruding bytes on one line: a NAME that runs past TAG_CLOSE has
    // usually swallowed newlines with it, and those would break the layout.
    string tail;
    for (char c : name.substr(known)) {
      if (c == '\n' || c == '\r') break;
      if (tail.size() >= 24) { tail += "..."; break; }
      tail += c;
    }
    return "Error: Your " + tool_name + " call has a broken parameter tag: " +
           format_param_list({ name.substr(0, known) }) + " must end immediately at " +
           string(1, TAG_CLOSE) + ", but yours continues with \"" + tail +
           "\". Nothing belongs between the NAME and that " + string(1, TAG_CLOSE) +
           ", so this parameter reads as missing.";
  }

  // Two: an opener swallowed by the block left open before it.
  if (missing.empty()) return "";
  const size_t pe_len = strlen(PARAM_END);
  size_t pos = 0;
  bool in_block = false;
  string outer;
  while (pos < tool_call.size()) {
    if (in_block) {
      const size_t pe = tool_call.find(PARAM_END, pos);
      if (pe == string::npos) break;  // the block runs to the end of the call
      // Scan every opener inside the region rather than only the first: an
      // empty tag names a parameter that IS present, while the casualty
      // validation actually missed can sit further in.  find_bare_param_open
      // matches aliases against PARAM_NAMES itself, so no second name list
      // lives here.
      size_t scan = pos;
      while (scan < pe) {
        size_t bare_len = 0;
        const size_t bare = find_bare_param_open(tool_call, scan, bare_len);
        const size_t canon = tool_call.find(PARAM_START, scan);
        size_t name_from = string::npos, name_to = string::npos;
        if (canon != string::npos && (bare == string::npos || canon <= bare)) {
          const size_t iclose = tool_call.find(TAG_CLOSE, canon + ps_len);
          if (iclose != string::npos && iclose < pe) {
            name_from = canon + ps_len;
            name_to = iclose;
          }
        } else if (bare != string::npos && bare < pe) {
          name_from = bare + 1;              // past the alias's opening TAG_OPEN
          name_to = bare + bare_len - 1;     // its own TAG_CLOSE
        }
        if (name_from == string::npos) break;  // no opener left in this region
        const string iname = tool_call.substr(name_from, name_to - name_from);
        for (const auto& want : missing) {
          if (want == iname) {
            return "Error: Your " + tool_name + " call left " + format_param_list({ outer }) +
                   " open: " + format_param_list({ iname }) +
                   " was swallowed as part of its value, so " + iname +
                   " reads as missing. Close each parameter with " + string(PARAM_END) +
                   " before the next one opens.";
          }
        }
        scan = name_to + 1;  // this opener names a parameter that is present
      }
      pos = pe + pe_len;
      in_block = false;
      continue;
    }
    const size_t ps = tool_call.find(PARAM_START, pos);
    if (ps == string::npos) break;
    const size_t nc = tool_call.find(TAG_CLOSE, ps + ps_len);
    if (nc == string::npos) break;  // shape one reports that
    outer = tool_call.substr(ps + ps_len, nc - ps - ps_len);
    pos = nc + 1;
    in_block = true;
  }
  return "";
}

// The diagnosis for a call written in the native protocol instead of ours: an
// angle-bracketed parameter closer with no PARAM_START anywhere.  A legal call
// always carries PARAM_START, so the pair of conditions is unambiguous -- no
// accepted call can look like this.  Returns the body only; callers add their
// own prefix, since the correction cycle embeds it in a longer sentence.
string native_protocol_error(const string& text) {
  if (text.find(PARAM_START) != string::npos) return "";
  if (text.find(NATIVE_PARAM_CLOSE) == string::npos) return "";
  return "Your tool call used the native protocol: its parameters close with " + string(NATIVE_PARAM_CLOSE) +
         ". This system does not use that form -- every parameter is opened by " + string(PARAM_START) +
         " and closed by " + PARAM_END + ", inside a call bounded by " + FUNC_START + " and " + FUNC_END +
         ". Rewrite the call in that form.";
}

// The diagnosis for a call that closed its function tag with an angle bracket
// before opening any parameter.  NAME runs to the first TAG_OPEN, so such a call
// yields a name holding the bracket and whatever follows it -- which is why the
// generic unknown-tool message names garbage instead of the defect.  In this
// protocol FUNC_START is followed immediately by the tool name, with no bracket
// between the name and the first parameter block.
static string angle_bracket_tag_error(const string& text) {
  const size_t start = text.find(FUNC_START);
  if (start == string::npos) return "";
  const size_t name_from = start + strlen(FUNC_START);
  const size_t tag_open = text.find(TAG_OPEN, name_from);
  // The region this protocol expects to hold the bare tool name: up to the first
  // parameter opener, or to the end of the call when the call has none at all.
  const string head = tag_open == string::npos
      ? text.substr(name_from)
      : text.substr(name_from, tag_open - name_from);
  if (head.find(FUNC_OPEN) == string::npos && head.find(FUNC_CLOSE) == string::npos) return "";
  return "Your call closed the function tag with an angle bracket before any parameter. Here " +
         string(FUNC_START) + " is followed immediately by the tool name, then " +
         string(PARAM_START) + "NAME" + string(1, TAG_CLOSE) + "VALUE" + PARAM_END +
         " blocks -- no bracket between the name and the first parameter.";
}

bool validate_tool_call(const string& tool_call) {
  size_t ns = tool_call.find(FUNC_START);
  if (ns == string::npos) return false;
  ns += string(FUNC_START).length();
  // The name ends at the first parameter tag's opener, TAG_OPEN: TAG_CLOSE
  // closes a parameter's NAME, and it is the same character as TAG_OPEN only
  // when the protocol's two delimiters coincide.
  size_t ne = tool_call.find(TAG_OPEN, ns);
  if (ne == string::npos) return false;

  string raw_name = tool_call.substr(ns, ne - ns);
  // Strip stray quotes from the name.
  string clean_name = strip_quotes_from_name(raw_name);

  if (!is_known_tool(clean_name)) return false;
  string content = tool_call;
  strip_call_structure(content);
  // Same rule the executor reports on: a block left open swallows the call.
  if (!unclosed_param_tag(content).empty()) return false;
  if (!check_params(clean_name, content)) return false;
  if (path_params_malformed(clean_name, content)) return false;
  return true;
}

ToolResult execute_tool_call(const string& tool_call_in, SessionState& state) {
  ToolResult out;
  string display_result = "";
  string result = "";
  string tool_name = "";
  // Mutable copy of the tool call, since we may need to inject params.
  string tool_call = tool_call_in;
  {
    size_t ns = tool_call.find(FUNC_START);
    if (ns != string::npos) {
      ns += string(FUNC_START).length();
      // Same cut as validate_tool_call: the name runs to the first parameter
      // tag's opener, TAG_OPEN.
      size_t ne = tool_call.find(TAG_OPEN, ns);
      if (ne != string::npos) {
        tool_name = tool_call.substr(ns, ne - ns);
      }
    }
  }

  // Strip stray quotes from the tool name (e.g., "exec_shell" -> exec_shell).
  tool_name = strip_quotes_from_name(tool_name);

  // The name is read, so reduce the call to its content: the function tag's
  // markers bound the call but are not content, and a parameter whose closing
  // tag was forgotten would otherwise run its value past them.
  strip_call_structure(tool_call);

  // Check for interrupt before starting tool execution
  if (stop_generation) { out.content = "[Tool interrupted by user]"; return out; }

  // If this is an edit_file call missing a path (canonical or bare form)
  // but we just did a search_file, inject the inferred path into the call
  // before validation so check_params passes.
  bool path_inferred = false;
  if (tool_name == "edit_file" && !state.last_search_path.empty()) {
    if (!param_present(tool_call, "path")) {
      // Insert ahead of the first parameter tag, at its opener (TAG_OPEN): a
      // new tag can only go where a tag starts, and TAG_CLOSE -- which ends a
      // parameter NAME -- is not that place unless the delimiters coincide.
      size_t inject_at = tool_call.find(TAG_OPEN);
      if (inject_at != string::npos) {
        string injection = string(PARAM_START) + "path" + TAG_CLOSE + state.last_search_path + PARAM_END;
        tool_call.insert(inject_at, injection);
        path_inferred = true;
      }
    }
  }

  // Validate: is this a recognized tool with required parameters?
  out.recognized = is_known_tool(tool_name);
  out.params_valid = check_params(tool_name, tool_call);
  out.parsed_tool_name = tool_name;

  if (!out.recognized) {
    // A call written in the native protocol is not an unknown tool: name the
    // shape it had instead of reporting an empty tool name.  Tested against the
    // raw text: strip_call_structure removes the trailing FUNC_CLOSE, which in a
    // native call is also the '>' that completes its last parameter closer.
    string note = native_protocol_error(tool_call_in);
    if (note.empty()) note = angle_bracket_tag_error(tool_call_in);
    out.content = note.empty() ? unknown_tool_error(tool_name) : "Error: " + note;
    out.is_error = true;
    return out;
  }
  // Every parameter pair is closed before the next one
  // opens.  A block whose closing tag is missing runs its value to the end of
  // the call, and nothing in that value can be told from what leaked in after it
  // (stray newlines, a native closer), so this outranks the missing-parameter
  // check: it invalidates the rest of the call rather than describing one
  // parameter.
  const string unclosed = unclosed_param_tag(tool_call);
  if (!unclosed.empty()) {
    out.params_valid = false;
    out.content = "Error: Your " + tool_name + " call was not closed -- " + string(PARAM_END) + " is missing after " + unclosed + ", so the rest of the tool call was subsumed as the value of " + unclosed + "!";
    out.display = "Unclosed parameter block: " + unclosed;
    out.is_error = true;
    return out;
  }
  if (!out.params_valid) {
    vector<string> missing = find_missing_params(tool_name, tool_call);
    // A broken delimiter explains most absences: name the bytes that failed
    // rather than listing what the parser could not see.
    const string defect = delimiter_defect(tool_call, tool_name, missing);
    if (!defect.empty()) {
      out.content = defect;
      out.display = "Broken parameter tag in " + tool_name + " call";
      out.is_error = true;
      return out;
    }
    string missing_list = format_param_list(missing);
    // Targeted and fed back as an ordinary tool result: a recognized tool with
    // a required parameter absent.  A block left open to the end of the call is
    // reported above by unclosed_param_tag, and a delimiter that hides a
    // parameter by delimiter_defect just above, so what is left here is a
    // parameter that is genuinely absent.  This is the model's one quick self-fix chance
    // (tool_executor feeds the error straight back and latches it); only a
    // repeat minor error before any non-minor tool call is routed through the
    // correction cycle.  Naming the tool, the missing parameter(s), and the
    // tool's full required set avoids the theory-spewing a vague "invalid tool
    // call" invites.
    out.content = "Error: Missing required parameter(s) for " + tool_name + ": " + missing_list + ". Re-issue the call with all required parameters (" + required_params_list(tool_name) + ").";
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
          result = "Re-verify TEXT matches the file byte-for-byte.";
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
    } else {
      result = "Error: No path provided to edit_file";
    }
  } else if (tool_name == "exec_shell") {
    // The command is passed to the shell as-is: altering it would tamper
    // with what the model emitted.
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
      // Don't show a separate summary box -- output is already streamed inside the green box above.
      display_result = "";
    } else {
      result = "Error: No command provided to exec_shell";
    }
  } else if (tool_name == "web_search") {
    string query = extract_string_arg_bounded(tool_call, "query");
    // Label every call, matching the other tools.
    if (!query.empty()) log_tool_diagnostic("web_search(\"" + query + "\")");
    if (!query.empty()) {
      NetworkTools net;
      result = net.web_search(query);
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
