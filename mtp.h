#ifndef MTP_H
#define MTP_H

// MTP (multi-token-prediction) speculative decoding for Qwen3.5/3.8-style
// models that ship a dedicated "nextn" draft head.
//
// Design (mirrors llama.cpp's common_speculative draft-mtp, adapted to LIM's
// immediate-feed token loop):
//
//   * A second llama_context over the SAME model (ctx_type =
//     LLAMA_CONTEXT_TYPE_MTP) holds a 1:1 positional mirror of the main KV
//     cache restricted to the single full-attention MTP layer.  Mirror cell p
//     stores (x_p, h_{p-1}) where h is the main model's final hidden state
//     (extracted per batch via llama_set_embeddings_nextn on the main ctx).
//     The mirror is pure attention: no recurrent state, no checkpointing.
//
//   * After every main-context decode, process() (hooked from
//     handle_llama_decode_error) extends the mirror with that batch's rows.
//     The last row of each batch gets MTP logits so the draft can sample its
//     first proposal from the existing mirror row (no re-decode).
//
//   * draft() proposes up to draft_len tokens: the first from the existing
//     mirror row (logits already computed), the rest by chaining the MTP head
//     (each chain row consumes the previous chain row's MTP output hidden).
//
//   * The main model verifies the drafts in ONE batch decode (the verify
//     batch).  The origin token (d1) is committed without its own decode:
//     the verify batch decodes [d1..dk] at fresh positions in one pass, so
//     d1's row supplies the logits that sample d2's position, and every
//     draft is verified against the target's sample at its own position --
//     the same protocol as common_sampler_sample_and_accept_n.  Each
//     committed token is a fresh sample from the full target sampler chain
//     at its verify row, compared against the draft: accept on match (the
//     KV cell already holds the identical token), stop at the first
//     mismatch (roll the main context back with seq_rm -- supported for the
//     hybrid recurrent state by the n_rs_seq snapshot window -- and feed
//     the target's own token).  Because the verify pass IS the normal
//     sampling code path, each committed token is a fresh sample from the
//     full target chain at its own verify row: distribution-exact under
//     any sampling configuration.  (Not token-identical to a plain run: the
//     verify batch decodes k drafts in ONE forward, whose GEMM/attention
//     shapes differ from k sequential decodes -- last-ulp logit differences,
//     amplified through the hybrid recurrent state.  A greedy MTP run
//     first diverges from plain at a close-argmax flip, both continuations
//     fluent.  Determinism check: two MTP runs at temperature 0 ARE
//     token-identical to each other.)
//
//   * Rejected draft cells in the mirror are never read again: the next
//     draft round re-derives from the last committed row, so the mirror
//     self-heals without explicit rollback.

#include "llama.h"
#include "common.h"
#include <chrono>
#include <string>
#include <vector>
#include <memory>

// --- decode-phase timing --------------------------------------------------
// Wall-clock attribution of a turn between the three decodes LIM drives per
// token: the main context's, the mirror's extension, and the draft chain.
// LIM_MTP_TIMING=1 prints one line per turn (session.cc), for MTP=0 runs too,
// as the baseline for the same phases.
struct MtpPhase {
  double ms = 0.0;
  int    n  = 0;
  void add(double t_ms) { ms += t_ms; ++n; }
  double avg() const { return n > 0 ? ms / n : 0.0; }
};

// Accumulates one MtpPhase; reset per turn.
struct MtpPhaseTimings {
  MtpPhase main_1;   // main decode, single row
  MtpPhase main_k;   // main decode, several rows (the MTP verify batch)
  MtpPhase hidden;   // llama_get_embeddings_nextn: the main decode's GPU wait + D2H
  MtpPhase mirror;   // one mirror extension (decode + sync + hidden read)
  MtpPhase mirror_sub; // its llama_process submit alone: the CPU-side cost
  MtpPhase hold;     // one pending-mirror decode: the held token's own row
  MtpPhase draft;    // one draft chain decode (decode + sample + hidden read)
  MtpPhase draft_sub;  // its llama_process submit alone: the CPU-side cost
  void reset() { main_1 = main_k = hidden = mirror = mirror_sub = hold = draft = draft_sub = MtpPhase{}; }
  std::string line() const;
};

// Times one MtpPhase, adding the elapsed milliseconds on destruction.
class MtpScopeTimer {
public:
  explicit MtpScopeTimer(MtpPhase & phase)
    : phase_(phase), t0_(std::chrono::steady_clock::now()) {}
  ~MtpScopeTimer() {
    phase_.add(std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0_).count());
  }
  MtpScopeTimer(const MtpScopeTimer &) = delete;
  MtpScopeTimer & operator=(const MtpScopeTimer &) = delete;

private:
  MtpPhase & phase_;
  std::chrono::steady_clock::time_point t0_;
};

extern MtpPhaseTimings g_mtp_timings;

// LIM_MTP_TIMING=1 (cached at first call).
bool mtp_timings_enabled();

// llama.cpp's own per-context counters for the same turn line: ms per single-row
// eval and per multi-row (prompt/verify) eval, plus how many of those decodes
// reused the previous ggml graph. ctx_dft is the draft context (nullptr with
// MTP off). mtp_perf_reset() at the turn boundary so they cover one turn.
std::string mtp_perf_line(llama_context * ctx_main, llama_context * ctx_dft);
void mtp_perf_reset(llama_context * ctx_main, llama_context * ctx_dft);

class MtpSpeculator {
public:
  // Create the MTP draft context.  Returns nullptr on failure (no MTP head in
  // the model, context creation failed, model does not support RS rollback).
  // On success also enables hidden-state extraction on ctx_main.
  // draft_batch caps the draft context's batch size (LIM_MTP_BATCH): its
  // scheduler work buffers scale with this and dominate the draft context's
  // VRAM cost, while nothing ever decodes more rows than this at once (the
  // draft chain is single-row; the mirror prefill just runs in more chunks).
  // mirror_type is the mirror KV type (LIM_MTP_KV_TYPE, default Q8_0).
  static MtpSpeculator* create(llama_context* ctx_main, llama_model* model,
                               const llama_context_params& cparams_main,
                               int draft_len,
                               int draft_batch,
                               ggml_type mirror_type = GGML_TYPE_Q8_0);

  ~MtpSpeculator();

  bool valid() const { return valid_; }
  llama_pos mirrorPos() const { return mirror_pos_; }

  // True when ctx is the main context this speculator mirrors.
  bool owns(llama_context* ctx) const { return ctx == ctx_main_; }

  // The draft context whose KV mirrors the main context (nullptr when no draft
  // context).  Exposed so the V1 fast-restore cache can persist/restore the
  // mirror KV alongside the main KV, keeping MTP enabled across a fast restore.
  llama_context* draft_ctx() const { return ctx_dft_; }

  // Re-arm the speculator after its mirror KV was restored from a V1 cache:
  // the mirror rows are exactly the saved session's rows, so it matches the
  // restored main context again.  Hidden-state bookkeeping (pending_h_, origin)
  // is refreshed by the first forward feed via process()'s position guard (one
  // slightly-off re-mirrored row at the heal point -- see the restore/rollback
  // comments in session.cc); any stale draft rows past n_past_ are trimmed by
  // that same guard.
  void on_mirror_loaded();

  // Mirror hook: extend the mirror with the rows of a main-context decode.
  // No-op when invalid.  On MTP decode failure the speculator invalidates
  // itself (falls back to normal decoding).
  void process(const common_batch& batch);

  // Mirror ONE row for a token that is committed but not yet decoded on main,
  // so a round can be drafted before its own row exists: the round's verify
  // batch decodes it as row 0.  The row's state is the main hidden of
  // `hidden_row`, the row of the last main decode that sampled this token (the
  // mirror convention is (x_p, h_{p-1})).  Rolls the mirror back to `pos`,
  // which the previous round's draft chain wrote past.
  void mirror_pending(llama_token token, llama_pos pos, int32_t hidden_row);

  // Clear the mirror (main context was cleared).  Re-arms the speculator:
  // the mirror rebuilds from the next main decode.
  void clear();

  // Invalidate: the mirror no longer matches the main context and can't be
  // healed by the process() position guard (e.g. a KV-exhausted truncation, or
  // a fast restore whose cache held no mirror state).  Drafting stops until the
  // next clear() or a full re-decode re-mirrors the context.
  void invalidate(const std::string& reason,
                  const char* reenable = "/clear or a re-decode restore");

  // Invalidate after a KV-exhausted truncation of the main decode.  The
  // truncated batch was never mirrored, so the mirror's rows up to
  // mirrorPos() are still valid: a /undo whose target stays within that range
  // re-arms the speculator via rearm_if_kv_exhausted() without a re-decode.
  void invalidate_kv_exhausted();

  // Re-arm after a /undo that followed a KV-exhaustion invalidation, when the
  // undo target (undo_n_past, the post-undo n_past) stays within the mirrored
  // range (undo_n_past <= mirrorPos() + 1).  The mirror is left as-is (ahead of
  // the truncated main context): the position guard in process() trims the
  // stale forward rows on the next decode, the same self-heal as the valid
  // instant-undo path.  Returns true when re-armed.
  bool rearm_if_kv_exhausted(llama_pos undo_n_past);

  // Draft up to draft_len tokens for the positions right after the last main
  // row (which must have been mirrored by process() and carry MTP logits).
  // Returns an empty vector when invalid or on failure.
  std::vector<llama_token> draft();

  // --- round bookkeeping (stats; acceptance logic lives in token_generator) ---
  void on_origin_match();
  void on_origin_mismatch();
  void on_verify_match();
  void on_verify_mismatch(int draft_idx); // 1-based index of the rejected draft
  void on_bonus();
  void on_abort(int committed_verify_rows, int verify_rows);

  // True when a new round can start (valid + origin ready).
  bool can_draft() const;

  // Report how many tokens a finished round committed (>= 0; 0 only for a
  // round aborted by a failed verify decode, including any bonus otherwise).
  // Feeds the adaptive auto-disable: sustained low acceptance means the
  // draft overhead is not paying for itself.
  void note_round(int committed);

  // Per-turn stats line for the .tps log, e.g.
  //   # MTP: rounds=120 drafted=479 matched=351 mean=2.85 full=9%
  // Returns false when no MTP rounds happened this turn.
  bool stats_line(std::string& out);
  void reset_stats();

private:
  MtpSpeculator() = default;

  llama_context* ctx_main_ = nullptr;
  llama_context* ctx_dft_ = nullptr;
  llama_sampler* mtp_smpl_ = nullptr;   // top-k(10) proposal chain
  std::unique_ptr<common_batch> mtp_batch_;  // dual token+state batch (like the reference)

  int32_t n_embd_ = 0;
  int draft_len_ = 4;
  int n_batch_mtp_ = 512;

  // Mirror bookkeeping (all updated by process()):
  llama_pos mirror_pos_ = -1;           // position of the last main row
  llama_token last_token_ = 0;          // token of the last main row
  bool origin_has_logits_ = false;      // last main row mirrored with MTP logits
  int32_t origin_row_idx_ = 0;          // batch row index of that row in the
                                        // last MTP decode (for sampling)
  std::vector<float> pending_h_;        // main h of the last main row (for the
                                        // next mirror row's embd)
  std::vector<float> mtp_h_last_;       // MTP output hidden of the last main row
                                        // (first chain row's embd)
  std::vector<float> mtp_last_embd_;    // main h used as the last row's embd
                                        // (= previous pending_h_; for the rare
                                        // origin re-decode fallback)

  bool valid_ = false;
  bool warned_ = false;                 // invalidation warning printed once
  bool kv_exhausted_ = false;           // last invalidation was a KV-exhausted
                                        // truncation: the mirror's rows up to
                                        // mirror_pos_ are still valid, so /undo
                                        // can re-arm via rearm_if_kv_exhausted

  // --- stats (per turn) ---
  uint64_t s_rounds_ = 0;               // rounds started (drafts produced)
  uint64_t s_drafted_ = 0;              // draft tokens proposed
  uint64_t s_origin_match_ = 0;
  uint64_t s_origin_mismatch_ = 0;
  uint64_t s_verify_match_ = 0;
  uint64_t s_verify_mismatch_ = 0;
  uint64_t s_bonus_ = 0;
  uint64_t s_aborted_ = 0;
  uint64_t s_committed_ = 0;            // tokens committed via MTP rounds
  // Adaptive off: trailing committed-per-round average.
  int trailing_committed_ = 0;          // sum over last ADAPT_WINDOW rounds
  int trailing_rounds_ = 0;
  int low_streak_ = 0;
};

// Global speculator (nullptr when MTP is disabled).  Set in main.cc.
extern MtpSpeculator* g_mtp;

#endif // MTP_H

