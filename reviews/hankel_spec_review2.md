# Review 2 (re-check) of SPEC_HANKEL v0.2

Reviewer: GPT-6.2 Astra (high effort), same session as review 1, read-only, 2026-11-29. Recorded by the
coordinating agent from the reviewer's report; condensed.

Verdict: the primary construction is sound (separator-referenced dot kernel, balanced rows, document-trajectory
null). Four things to settle before the pilot:

- (1, material wording) The primary spectrum describes change from the separator, not differences among ordinary
  prefixes; the average-origin spectrum describes the latter.
- (6, material) Freeze the error norm, thresholds and cases of G2 to G4 before running.
- (8, material) The different-document reference in M4 does not exist at dense cuts with one dense document.
- (10, material) M3b measures probe variation of the departure from the separator; the question about distinctions
  among prefixes needs the same ratio on D[p,a] − D[p',a]. Compare A_k with B_k, not a subset with its superset.
- (13, material) Save what an audit needs beyond D: origin writes, endpoint inputs and outputs, keys, an oracle
  sample.
- Minor: drop the results-triggered mixture; M2 with replacement; two-step fixture needs CAv ≠ 0; define "grouping
  by cut"; freeze floors; flag an overlap if either member is degenerate; drop "no smaller OLMo exists".
- Resolved without change: 2, 3, 4, 5, 7, 9, 11, 12.

All were folded into v0.3. v0.3 itself has not been re-read by the reviewer.
