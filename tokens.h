#pragma once

#include <cstring>  // strlen, for the marker/delimiter consistency asserts
#include <string>   // std::string, for FUNC_START_ALT

namespace Tokens {
// --- Tag Delimiters ---
// Two delimiter pairs.  FUNC_OPEN/FUNC_CLOSE shape the function tag
// (<function= ... </function>); TAG_OPEN/TAG_CLOSE shape every parameter tag
// (@parameter= ... @/parameter@) and the bare "@name@" alias.  Parsers and
// tools build every tag shape from these characters, never from literals, so
// flipping either protocol is an edit here plus the markers below -- and the
// asserts after PARAM_NAMES catch a half-flip.
//
// The function tag's NAME spans everything up to its close: the tool name,
// then the parameter tags.  The tool name is therefore the front of NAME up
// to the first TAG_OPEN -- the character that opens the first parameter --
// which is why the parsers search for TAG_OPEN, not FUNC_CLOSE, to end it.
// (TAG_CLOSE ends a parameter's own NAME; it is the same character as TAG_OPEN
// only when the protocol's two delimiters coincide.)  The
// parameters are TAG-delimited so that NAME holds exactly one FUNC_CLOSE;
// angle-bracketed parameters would put one inside NAME, and the single close
// would need nesting to resolve.  (A value containing a FUNC_CLOSE does end
// NAME early, but always after that cut, so the name is unaffected.)
constexpr char FUNC_OPEN  = '<';
constexpr char FUNC_CLOSE = '>';
constexpr char TAG_OPEN   = '@';
constexpr char TAG_CLOSE  = '@';

// --- Tool Calling Schema ---
constexpr const char* FUNC_START = "<function=";
constexpr const char* FUNC_END   = "</function>";

// --- Parameter Schema ---
constexpr const char* PARAM_START = "@parameter=";
constexpr const char* PARAM_END   = "@/parameter@";

// A tool-call opener the model leaks above a call; the pair with FUNC_START.
constexpr const char* SPURIOUS_TAG = "<tool_call>\n";
inline const std::string FUNC_START_ALT(std::string(SPURIOUS_TAG) + FUNC_START);

// The closers of that same native shape.  A model that forgets PARAM_END
// falls back to them as trailing text, and with the parameter region never
// exited the tool-end scanner would let them ride into the call -- so the
// EOG repair ends the call at the first of them (truncate_at_native_closer).
// The function closer needs no constant of its own: it is FUNC_END.
constexpr const char* NATIVE_PARAM_CLOSE = "</parameter>";
constexpr const char* NATIVE_CALL_CLOSE  = "</tool_call>";

// Every parameter name in the tool protocol (must match tool_specs in
// tools.cc).  Single source of truth for the bare @name@ fallback (the
// tolerated alias for PARAM_STARTname@): the validation gate, the
// extractors, and the streaming scanner all match against this list.
static constexpr const char* const PARAM_NAMES[] = {
  "paths", "path", "content", "old", "new", "text", "begin", "end", "command", "query"
};

// Each opening marker must start with its pair's opening character and each
// closing marker must end with that pair's closing character: a flip that
// missed one would leave the parser and the model speaking different
// protocols.
static_assert(FUNC_START[0] == FUNC_OPEN && PARAM_START[0] == TAG_OPEN &&
              FUNC_END[0] == FUNC_OPEN && PARAM_END[0] == TAG_OPEN);
static_assert(FUNC_END[strlen(FUNC_END) - 1] == FUNC_CLOSE &&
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
