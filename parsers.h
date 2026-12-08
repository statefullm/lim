#ifndef PARSERS_H
#define PARSERS_H

#include <string>
#include <vector>

// --- Recursive Tokens::PARAM_END escape/unescape ---
void escape_parameter_tags(std::string& str);
void unescape_parameter_tags(std::string& str);

// --- Model turn token escape/unescape (runtime-dependent tokens) ---
// Escapes/unescapes model-specific turn delimiters in tool output content.
// Uses the same generic function as PARAM_END: insert '\' after first char.
// Must be called after model tokens are initialized (post init_model_tokens).
void escape_turn_tags(std::string& str);
void unescape_turn_tags(std::string& str);

// Strip surrounding matching quotes (single or double) from a string, with
// any whitespace around the quoted content; strings without surrounding
// quotes are returned unchanged (exact whitespace preserved).  Shared by
// the value extractors and the tools edge-newline note.
std::string strip_quotes(const std::string& s);

// Strip quote characters and surrounding whitespace from a string (used for
// forgiving tag-name matching: PARAM_START + "paths" + TAG_CLOSE -> paths).
std::string strip_quotes_from_name(const std::string& s);

// Trim leading/trailing characters that appear in 'chars'.
std::string trim_chars(const std::string& s, const std::string& chars);

// Extract the 'path' parameter value, trimming leading/trailing whitespace
// (space, tab, CR, LF).  Paths never contain newlines: edge newlines are just
// the model placing the value on its own line, while an INTERNAL newline
// means a missing PARAM_END closing tag, and param_has_newline flags that as
// a malformed call before the handler acts on the path.
std::string extract_path_arg(const std::string& tool_call);

// Generic escape: insert one copy of 'esc_char' after the first char of every
// occurrence of 'token'.  Handles recursive escaping: if already escaped, adds
// another esc_char.  Single pass.  (Used by the parameter and turn
// escape/unescape wrappers below.)
void escape_tag(std::string& str, const std::string& token, char esc_char);

// Generic unescape: remove one copy of 'esc_char' after the first char of
// every occurrence of 'token' (a raw, unescaped token is left alone).
// Single pass; the mirror of escape_tag.  Shared by the parameter and turn
// unescapers below.
void unescape_one_token(std::string& str, const std::string& token, char esc_char);

// Single-pass (O(n)) parsers: a call is scanned once per extraction,
// regardless of how many markers its content contains.
// No artificial limits on string length or array size.
std::string extract_string_arg_bounded(const std::string& tool_call, const std::string& arg_name);

// Raw variant: parameter block between the opening and closing parameter
// tags without quote stripping.  Used for value-level validation (e.g.
// newline detection in the "paths" array value).
std::string extract_raw_arg_bounded(const std::string& tool_call, const std::string& arg_name);

// Presence check shared by the validation gate (tools.cc): true when the
// parameter opens in either accepted form -- canonical PARAM_START + name +
// TAG_CLOSE, or the bare TAG_OPEN + name + TAG_CLOSE tag -- so the gate and
// the extractors apply the same rule.  The value is still terminated by
// PARAM_END only.
bool param_present(const std::string& tool_call, const std::string& arg_name);

// Earliest bare parameter opening tag -- TAG_OPEN + name + TAG_CLOSE for any
// name in Tokens::PARAM_NAMES -- at or after 'from'; sets 'tag_len' to the
// tag's length.  string::npos if none.  The streaming scanner uses it so it
// recognizes the same alias the gate and extractors accept.
size_t find_bare_param_open(const std::string& text, size_t from, size_t& tag_len);

std::vector<std::string> extract_array_arg_bounded(const std::string& tool_call, const std::string& arg_name);

// Collect base turn tokens from model turn markers.
// Extracts all individual <|...|> special tokens present in the model's
// turn delimiters (user_start, assistant_start, system_start, turn_end).
void collect_base_turn_tokens(std::vector<std::string>& out);

#endif // PARSERS_H
