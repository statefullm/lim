#pragma once

#include <cstring>  // strlen, for the marker/delimiter consistency asserts

namespace Tokens {
// --- Tag Delimiters ---
// The two characters that shape every tag: TAG_OPEN opens one (a function
// call, a parameter, or the bare "@name@" alias) and TAG_CLOSE terminates a
// tag's name and closes it.  The angle-bracket protocol this replaces opened
// with '<' and closed with '>'; the @ protocol uses '@' on both sides.
// Parsers and tools build every tag shape from these two characters, never
// from literals, so flipping the protocol is an edit here plus the four
// markers below -- and the asserts after PARAM_NAMES catch a half-flip.
constexpr char TAG_OPEN  = '@';
constexpr char TAG_CLOSE = '@';

// --- Tool Calling Schema ---
constexpr const char* FUNC_START = "@function=";
constexpr const char* FUNC_END   = "@/function@";

// --- Parameter Schema ---
constexpr const char* PARAM_START = "@parameter=";
constexpr const char* PARAM_END   = "@/parameter@";

// Every parameter name in the tool protocol (must match tool_specs in
// tools.cc).  Single source of truth for the bare @name@ fallback (the
// tolerated alias for PARAM_STARTname@): the validation gate, the
// extractors, and the streaming scanner all match against this list.
static constexpr const char* const PARAM_NAMES[] = {
  "paths", "path", "content", "old", "new", "text", "begin", "end", "command", "query"
};

// The markers must open with TAG_OPEN and the closing markers must end with
// TAG_CLOSE: a delimiter flip that missed one would leave the parser and the
// model speaking different protocols.
static_assert(FUNC_START[0] == TAG_OPEN && PARAM_START[0] == TAG_OPEN &&
              FUNC_END[0] == TAG_OPEN && PARAM_END[0] == TAG_OPEN);
static_assert(FUNC_END[strlen(FUNC_END) - 1] == TAG_CLOSE &&
              PARAM_END[strlen(PARAM_END) - 1] == TAG_CLOSE);

// --- Escape Characters ---
// Generic backslash escape for PARAM_END and turn tokens in parsers.cc.
// Inserted after the first character of a token to produce its escaped form.
constexpr char ESCAPE_CHAR        = '\\';

// Sentinel character used in HTML sentinel tokens like lt, gt, mth_N
// to represent special characters (<, >) and math markers that must not be
// interpreted as HTML tags by the browser.
constexpr char HTML_SENTINEL_CHAR = '%';

// Backslash escape specifically for HTML sentinel tokens in output.cc and
// viewer.html.  Inserted after the first character of an HTML sentinel to
// produce its literal form rather than being converted to "<" or ">").
constexpr char HTML_ESCAPE_CHAR   = '\\';

} // namespace Tokens
