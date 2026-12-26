
// Phase 6 think-fence divergence policy (shared by run.mjs and the /tmp
// diagnostic scripts so they always agree): a per-frame segState mismatch
// between the phase 5 reference and the new viewer is allowed only in the
// documented shapes.  Returns null when the frame matches or the mismatch
// satisfies the policy, else an error string.
//
//  1. Commit-progress divergence, think segments only: while a SEG_THINK
//     segment has triggered the wait (the reference holds the tail
//     uncommitted until the fence closes or a jump frame, the new viewer
//     commits it progressively through the fence-continuation protocol),
//     the COMMIT-PROGRESS wrapper attributes may diverge for the rest of
//     the segment's life (the reference's one-shot jumps leave it ahead or
//     behind, its fence stash state lags the new viewer's).  The set is
//     POLICY_ATTRS below.  This is the phase 6 behavioral change itself.
//  2. Scan-state divergence is NEVER allowed: data-scan-hwm, data-in-fence,
//     data-last-break, data-break-fence, data-max-list, data-max-head,
//     data-pend-*, data-p0-* are deterministic in the segment text (both
//     viewers scan the same bytes from the same high-water mark) and must
//     match on every frame of every segment -- the phase 6 change must not
//     perturb the scanner.  data-raw (finish timing) and the segment
//     identity (count, type, class) are strict too.
//  3. Finish-mirror divergence, any segment: after a segment has FINISHED
//     (data-raw removed in both viewers) data-rendered-len may differ --
//     the phase 5 finish path left the mirror at the last force/break-
//     commit value when the finish committed a non-empty tail, the phase 6
//     finish commit sets the truthful total.  The attribute is write-only
//     in the viewer (never read), so this is a diagnostic artifact, not a
//     rendering difference.
//  4. Collapse-path divergence: data-think-collapsed may differ between
//     '1' (the finish commit's collapse gate) and 'auto' (the turn-end /
//     prose auto-sweep).  Both mean collapsed (the hidden/collapsed classes
//     are set identically); the value only records which code path did the
//     collapsing, and a progressively committed fence makes the finish
//     commit -- not the sweep -- the one that collapses.  Collapse timing
//     (the frame) is unchanged; '0' (user-expanded) is never relaxed.

export const POLICY_ATTRS = new Set([
  'data-rendered-len', 'data-fence-parity',
  'data-fence-midline', 'data-fence-content', 'data-fence-runlen',
]);

export function framePolicyViolation(cur, old) {
  if (cur.count !== old.count)
    return 'segment count ' + cur.count + ' vs ' + old.count;
  for (let i = 0; i < cur.segments.length; i++) {
    const c = cur.segments[i], o = old.segments[i];
    if (c.seg !== o.seg || c.cls !== o.cls)
      return 'segment ' + i + ' identity differs';
    const keys = new Set(Object.keys(c.attrs).concat(Object.keys(o.attrs)));
    for (const k of keys) {
      if (c.attrs[k] === o.attrs[k]) continue;
      if (k === 'data-rendered-len' &&
          !c.attrs['data-raw'] && !o.attrs['data-raw'])
        continue;   // finish-mirror divergence (policy 3)
      if (k === 'data-think-collapsed' &&
          c.attrs[k] !== '0' && o.attrs[k] !== '0')
        continue;   // collapse-path divergence (policy 4)
      if (c.cls !== 'think-block' || !POLICY_ATTRS.has(k))
        return 'segment ' + c.seg + ' (' + k + ') diverges' +
               (c.cls !== 'think-block' ? ' but is not a think block'
                                        : ' outside the commit-progress set');
    }
  }
  return null;
}

