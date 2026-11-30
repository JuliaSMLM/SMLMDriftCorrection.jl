# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Package Overview

SMLMDriftCorrection.jl is a Julia package for fiducial-free drift correction in SMLM. It works on both 2D and 3D localization data and is part of the JuliaSMLM ecosystem (depends on SMLMData.jl for core data structures).

## Development Commands

```bash
# Run all tests
julia --project -e 'using Pkg; Pkg.test()'                    # Core group (what CI runs)
GROUP=QA julia --project -e 'using Pkg; Pkg.test()'           # QA group (test/qa/: Aqua, ExplicitImports)
GROUP=Long julia --project -e 'using Pkg; Pkg.test()'         # Long group (test/long/)
GROUP=Everything julia --project -e 'using Pkg; Pkg.test()'   # Core + QA + Long (the recorded run)

# Record the Everything run for the lab/tests status (from the package root, clean pushed checkout)
julia /home/kalidke/julia_shared_dev/kalidke/admiral/conventions/templates/package/record_tests.jl

# Build documentation
julia --project=docs docs/make.jl
```

Core is the bare function tests (test/*.jl, about 2 min); GitHub CI runs it with QA (package quality checks) through the lab's shared workflow. Long (test/long/) runs the pipeline end to end on simulated data (cross-basin seeds, Codex fixtures, sweeps, hot spots, continuous mode, the extended suite) and runs locally.

### Project Environments
- Root `Project.toml`: Main package
- `examples/Project.toml`: Example scripts
- `docs/Project.toml`: Documentation

## Code Architecture

### Algorithm Overview

The drift correction has two phases:
1. **Intra-dataset correction**: Corrects drift within each dataset using Legendre polynomial models (optimized via entropy minimization)
2. **Inter-dataset correction**: Aligns datasets to each other using constant shifts. In registered mode this is **CC-primary** (cross-correlation seed → entropy refine → overlap arbiter, per dataset), because the global merged-cloud entropy alone is ~1/N blind to a single dataset's offset — see Inter-dataset Alignment. Continuous mode instead cross-correlates consecutive chunks, with polynomial endpoint-chaining as a per-boundary fallback.

The algorithm uses **entropy minimization** as the cost function with **adaptive KDTree neighbor rebuilding** for efficiency.

### Type Hierarchy

```
AbstractDriftModel
├── AbstractIntraInter (combined intra+inter models)
│   └── LegendrePolynomial (main model used by driftcorrect)
│
AbstractIntraDrift (per-dataset models)
└── IntraLegendre (wraps LegendrePoly1D per dimension)
│
AbstractIntraDrift1D (1D polynomial components)
└── LegendrePoly1D (normalized to [-1, 1] time domain)
│
InterShift (per-dataset constant shift)

DriftConfig <: AbstractSMLMConfig (input config, @kwdef)
DriftInfo{M} <: AbstractSMLMInfo (output struct with model, timing, convergence, roi_indices)

AbstractAlignTransform
├── ShiftTransform (pure translation, default)
├── AffineTransform2D (rotation + uniform scale + translation, 4 params)
└── AffineTransform3D (Euler rotation + uniform scale + translation, 7 params)

AlignConfig <: AbstractSMLMConfig (input config for align_smld, @kwdef)
AlignInfo <: AbstractSMLMInfo (output struct with shifts, transforms, timing)
```

### Key Data Flow

1. `driftcorrect(smld)` or `driftcorrect(smld, config::DriftConfig)` creates a `LegendrePolynomial` model
2. `findintra!()` optimizes intra-dataset drift per dataset (parallelized with `Threads.@threads`)
3. Inter-dataset alignment: registered = `_cc_primary_inter!` (per-dataset CC seed → `findinter!` entropy refine → overlap arbiter, threaded); continuous = `_ccseed_inter_continuous!` (consecutive-chunk CC → `findinter!` refine). `findinter!` is the entropy-refine primitive both wrap.
4. `correctdrift(smld, model)` applies the final corrections
5. Returns tuple `(smld_corrected, info::DriftInfo)`
6. Optional continuation: `driftcorrect(smld, info::DriftInfo)` refines from previous result, reusing the original run's `dataset_mode` and chunking (so chunked continuous results continue). It takes the original, uncorrected input, fits all its localizations (`roi_indices = nothing`), and reports its own call: `history` starts at the entropy of the model it was given on this input and `maxn`, and `iterations` counts that start and the kept passes (appending to the old history mixed entropies of another `maxn` into one series)

**A failed CC stops the run.** CC is the primary inter-dataset objective in registered mode and the boundary measurement in continuous mode. Entropy is about 1/N blind to one dataset's offset, so without CC a dataset can end up microns off with `converged=true` and no other sign. A healthy FFT stack does not fail on valid input, so a failure means a broken environment, a bug, or invalid input, and a run without CC cannot be trusted. A CC that fails in the FFT logs an `@error` line and stops by rethrowing the original error. An input the cross-correlation refuses throws its own error without an `@error` line. Interrupts propagate without an error log. FFTA 0.3.2 broke `plan_rfft`, and while CC errors were swallowed a run lost its cross-correlations without a message.

### Source Files

- `interface.jl`: Main `driftcorrect()` function with quality tiers - start here
- `legendre.jl`: `LegendrePolynomial`, `IntraLegendre`, `LegendrePoly1D` types and evaluation
- `intrainter.jl`: `findintra!()`, `findinter!()`, `applydrift()`, `correctdrift()`
- `costfuns.jl`: `NeighborState`, adaptive entropy cost functions
- `cost_entropy.jl`: Entropy calculations (KL divergence, `entropy_HD`, `ub_entropy`)
- `utilities.jl`: `filter_emitters()`, `chunk_smld()`, `drift_trajectory()`
- `crosscorr.jl`: Cross-correlation helpers (`findshift` with optional `maxcount` bin cap, `histimage2D`, `crosscorr2D`; `_shared_cc_roi` builds the histogram ROI: camera field in x/y, floor/ceil of both SMLDs' z range padded by one bin in 3D)
- `roi_selection.jl`: Auto-ROI subsampling (`calculate_n_locs_required`, `find_dense_roi`)
- `affine.jl`: Affine (similarity) transform functions: `apply_affine_2d/3d`, `correct_affine_2d/3d`, `apply_affine_transform!`
- `align.jl`: `align_smld()` for alignment of independent SMLDs (shift or affine transform)
- `typedefs.jl`: Abstract types, `InterShift`, `DriftInfo`, `AlignConfig`, `AlignInfo`, `AbstractAlignTransform`, `ShiftTransform`, `AffineTransform2D/3D`

### Threading

Intra-dataset correction is parallelized with `Threads.@threads` (each dataset independent). Registered inter alignment (`_cc_primary_inter!`) is also threaded — each dataset's CC seed + entropy refine + overlap arbiter runs against a precomputed corrected snapshot. Continuous CC-seeding (`_ccseed_inter_continuous!`) is sequential (a consecutive-chunk chain), while its inter refine pass (`findinter!`) is threaded.

### Adaptive Neighbor Optimization (Intra-dataset)

The `NeighborState` / `InterNeighborState` structs track KDTree neighbors and rebuild only when drift changes significantly (threshold: 100 nm). This avoids O(N log N) tree rebuilds on every optimizer iteration.

### Entropy self term (0.2.11)

The intra entropy sums (per-dataset and merged-cloud, 2D and 3D) and `ub_entropy` include the localization's own term: `_logsumexp_self(kl, k)` = log(1 + Σ_j exp(-KL_ij)), normalized by log(k + 1), as in the bound of Cnossen et al. (2021), whose sum runs over every component, j = i included. Before 0.2.11 it was left out, so a localization with no partner nearby contributed -KL to its nearest unrelated neighbor, quadratic in the distance and unbounded, and on sparse data where most molecules are localized in a single burst those terms decided the intra fit (spurious drift of tens to hundreds of nm, and real drift missed). The inter refine keeps the sum without it, (4). Core tests: `test/intra_self_term.jl`, `test/entropy_report_iterative.jl`.

Eight things go with it. (1) Two candidates: the self term also bounds the long-range pull that let the old cost reach a partner spread far by a large drift, so the per-dataset fit (`findintra!`, every start) fits twice from its starting model, at the measured σ and coarse to fine (σ widened in quadrature by `_INTRA_COARSE_SIGMAS` = (160, 80, 40) nm, then the measured σ), and keeps the one with the lower measured-σ cost with neighbors found at each (a tie keeps the measured-σ fit). On the dense fixture of `test/long/extended.jl` the coarse candidate captures degree-2 drifts of 231-292 nm RMSD (Long "Intra capture range"); the measured-σ fit alone left 108-157 nm. The comparison is needed because the coarse stages can merge different nearby sites active at different times into a drift that is not there (Codex review round 2: a stationary hand-built sample went to a 70.6 nm span; with the comparison 0). The per-dataset intra fit takes 2.5-6 times as long as one measured-σ fit (the coarse stages run Nelder-Mead to the same g_abstol though each only seeds the next; loosening that is a possible speedup). (2) The continuous `:iterative` intra boundary prior is weighted as a log-posterior, λ/(2N) on the mean cost (λ = 1/σ_endpoint², N the chunk's localizations): with λ on the mean directly, the prior could outweigh a data term the self term keeps bounded (each localization's term moves by at most log(k + 1)). No fixed weight passed both of Codex's hand-built continuous cases (two chunks with a 16 nm boundary step the CC rounded to 0: fails with λ; a chunk observed only in frames 55-58 with misleading neighbors: 78 nm span with λ/(2N)), so SMLMSim data decided: a middle chunk interrupted to a 200-frame window, dense, λ/(2N) 0.7-0.8 nm, λ 112-279 nm, without the self term 3-30 μm; a last chunk half covered, sparse, 4-7 nm vs 6-9 nm vs 1.6-3 μm (a session script, not in the package). (3) Neighbor lists drop the query by identity (`_fill_others!`), not by position: with coincident localizations KNN can return another one first, which counted the self term twice and lost a real neighbor (all builders, `ub_entropy` and `position_frame_correlation` too).

(4) The inter refine (`costfun_entropy_inter_*_merged`, so also the arbiter cost and `align_smld(method=:entropy)`) keeps the neighbor sum without the own term, normalized by log k, and the continuous inter refine keeps its L2 penalty toward the CC-measured shift at λ on the mean cost. Both were tried with the own term (review round 5) and failed: the refine starts at a CC seed quantized to its 50 nm bin, and the unbounded pull is what reaches a partner across that bin; with the bounded term, ten sites at 2 nm precision shifted 20 nm were left at the 0 nm seed by both `align_smld(method=:entropy)` and registered `driftcorrect` (exp(-50) at 10 σ; Core "The inter refine keeps the neighbor sum without the own term"). Weighting the continuous penalty λ/(2N) to suit the bounded cost let a hand-built chunk's refine leave a correct 60 nm CC measurement for 99 nm. The gain was small (sparse registered inter error RMS 2.7 -> 2.4 nm 3D, 1.4 -> 0.8 nm 2D), and the CC seed, the overlap arbiter and the continuous penalty guard the refine against the pull of unrelated neighbors. The continuous refine starts at the measured shift (`cc_init = false`): a boundary measured as exactly zero is no longer replaced by a CC against chunk 1. `ub_entropy` (`info.entropy`, `info.history`, the `:iterative` stopping test) is the bound per localization: the mean entropy of the localizations' Gaussians (`_component_entropy_mean`, (K/2) log(2πe) + Σ_k log σ_k) minus the mean of log((1 + Σ_j exp(-KL_ij))/N) over each localization's own term and its maxn nearest others. Cutting the sum leaves out positive terms, so it stays an upper bound on the mixture's entropy (with 1/(k + 1) in place of 1/N it fell below it: two clusters of 101 coincident 10 nm Gaussians, -6.37 against -5.68). Before 0.2.11 it also added the summed `entropy_HD` instead of the mean component entropy, half of the log-determinant plus a constant per localization (three coincident Gaussians reported -9.56 against -6.37). `entropy_HD` stays as the fit costs' drift-independent offset; the overlap arbiter compares the costs less it (`_arbiter_cost`, `align_smld`), since its relative tie tolerance `_COST_RTOL` scaled with that N-sized sum (Codex round 6: at 25,000 sites a 20 nm better shift counted as a tie).

(5) The `:iterative` stopping test measures the relative improvement of the entropy's drift-dependent part, the mean neighbor term (`_entropy_progress`, `_entropy_constant`). Before 0.2.11 it divided by |ub_entropy|, which the θ-independent summed `entropy_HD` dominated, so `:iterative` exited after its second pass whatever the improvement, and a rise in the entropy counted as a plateau and was kept with `converged = true`. A pass that raises the entropy now ends the loop. In continuous mode it is undone (the model before it is kept, its entry left out of `info.history`, `info.iterations` not counting it), since the next pass would start from the same model. In registered mode its inter shifts stand, because the overlap arbiter chose them where the merged-cloud entropy is ~1/N blind (Codex round 6: one spot localized 60 times per dataset made the entropy prefer 0 over a correct 20 nm shift, and undoing the pass discarded it); its intra models are kept only if they lower the entropy at those shifts. Each call of `_driftcorrect_iterate!` first computes the entropy of the model it starts from on its own data and `maxn` and compares the first pass with that (a continued `:singlepass` result has no history, and a continuation can change `maxn`); it starts an empty history, so a history's entries are each computed with the data and `maxn` of the call that made them, and `info.iterations == length(info.history)`. Letting a rise continue the loop instead made Core's dark-dataset continuous `:iterative` case end 11.9 nm off against 10 nm. Core: "progress is measured on the drift-dependent entropy", "runs while passes lower the entropy, and keeps only those", "Continuation compares each pass with its own starting entropy".

(6) Chunks of one acquisition can differ in length (`chunk_smld`: equal chunks, the last also takes the remainder, so `smld.n_frames` of the chunked SMLD is the longest chunk's). Each chunk's polynomials span its own frames (`_set_frame_counts!`; `_chunk_frame_counts`; `_frame_count(intra)`), so every chunk-end evaluation (boundary prior targets, `_estimate_continuous_lambda`, the endpoint-chaining fallback, the convergence test's drift vectors, `findintra!`) and `drift_trajectory`'s global frame axis use the chunk's own last frame; a `frames` range is clipped to each dataset's frames. A new model and a warm start take the input's counts (a warm start's coefficients only seed the fit; a model from chunks of 333, 333 and 335 frames seeding three 335-frame datasets threw a DomainError); a warm start for another number of datasets seeds the datasets both have (`_warm_model`), and one of other dimensions throws an `ArgumentError`. A continuation re-expresses an older model's polynomials over each chunk's own frames without changing the drift at any frame (`_rebase_frame_counts!`: the polynomial is re-fit exactly in the new normalized time, its constant term moved into `inter`); resetting the counts instead moved its correction before any fit. Before 0.2.11 every chunk used the longest chunk's count: a shorter chunk's end was evaluated past its last frame, and the trajectory drew extra frames per chunk with its axis running ahead (1001 frames in 3 chunks: 1005 points, chunk 2 from frame 336). Core: `test/chunk_frame_counts.jl`.

(7) A cold start (no warm start) begins at zero drift. Before 0.2.11 `findintra!` began at random coefficients of about 10 nm, and from 1 of 40 such starts both candidates of the stationary hand-built sample (Core "keeps the measured-σ candidate") landed on a 70.6 nm span; from zero, none.

(8) `auto_roi` is used only when its region holds localizations of every dataset wherever in time the dataset has any (`_roi_frame_gaps`, over the frames each dataset is observed in, from its first to its last: each twentieth of that span that has localizations must have some in the region, and the region's first and last observed frames must be within 1% of the span of the full data's; covering the parts takes at least min(20, parts with localizations) distinct frames, enough for any degree below 20); otherwise the run fits all localizations, warns, and `info.roi_indices` is `nothing` (a continuation, which fits all localizations, reports `nothing` too). The region is sized with the degree of the model actually fitted (a warm start's). Codex round 6: a region seeing only frame 950 of observations at 901, 950 and 1000 left 79 nm of a degree-1 drift; round 7, with the parts and tolerance still fractions of all 2000 frames: observed in frames 901-940, a region at frames 920 and 921 left 78 nm. The fit applies each dataset's polynomial to all its localizations, so outside the region's frames the correction was the polynomial extrapolated: Codex's round-5 case (a middle chunk the region saw in frames 2900-3100 of 2000-4000) put the other 260 localizations 4.4 μm off, 3.8 nm without the region, and a dataset with no localization in the region kept its starting model (with a warning). Core: "auto_roi fits all localizations when its region leaves a dataset's frames out".

(9) Continuous boundaries (`_ccseed_inter_continuous!`, review rounds 6 and 7). A placement counts as measured only where its occupancy against the previous chunk beats chance (`_chance_occupancy`: the occupancy the capped CC reaches against a copy of the previous chunk whose sites, 30 nm cells, each move by a 0.3-1 μm step of their own drawn from a fixed hash and wrap around inside the camera field, keeping density, multiplicity and the histogram field and destroying structure (sites moved out of the field enlarged the FFT, a 3D run took 3-4 times as long); `_beats_chance`: more than `_TIE_Z` Poisson standard deviations above it). A reflection of the reference was the control first and failed review: a sample symmetric under it (40 sites and their point reflections) matched itself and a fully supported 400 nm shift was refused, and mirror images match any lattice (a 0.9 μm grid 60 nm apart between chunks stayed at 0). The CC at a boundary is taken between the two intra-corrected chunks in their own coordinates, the step, and added to the previous chunk's placement (cross-correlating against the placed chunk dropped sites the placement moved outside the camera field: three chunks 3 μm apart, chunk 3 left at 3 μm; `_shared_cc_roi` now also extends the histogram field to such coordinates). Where the CC agrees with the endpoint candidate within `_CC_VERIFY_RADIUS`, the one that overlaps the previous chunk significantly more precisely is kept (`_soft_leads`: `_overlap_leads`' statistic on `_soft_overlap`, the Gaussian overlap exp(-½ Σ d²/(σ_i² + σ_j²)) with the nearest reference localization), else the CC (the 13-site fixture's 16 nm boundary step, which the CC put at 0 at 3 nm precision, is now 16.00 nm); otherwise the CC where it leads the endpoint candidate at the site level (`_overlap_leads`, `_TIE_Z`) and beats chance, else the endpoint candidate. Before 0.2.11 the CC was taken unless it overlapped more than 0.05 of the localizations less, so where both overlapped at chance a noise peak won: simulated sparse data in 1000-frame chunks (Claude round 6, `k_on` 0.02, density 4) ended 657, 2385 and 1503 nm off, now 52, 40 and 24 nm (dense, dark-chunk and population-turnover cases unchanged). A chunk is anchored when a measurement ties it to chunk 1 (chunk 1, or measured against an anchored previous chunk); a chunk not anchored is cross-correlated against all anchored chunks together, which replaces its placement where it leads and beats chance and confirms it where it agrees within 30 nm and beats chance, and the 5 μm limit for that CC applies to the step from the last anchored chunk (Codex round 6: a middle chunk seen in 200 of its 2000 frames put the next, fully observed chunk 7.6 μm off; on that simulated case the first version of this fallback still left it 0.4-4.2 μm off, because it applied the limit to the step from the misplaced middle chunk; now 1-12 nm, Long `continuous_misplaced_middle.jl`). After the forward pass, chunks still not anchored are cross-correlated again against all anchored chunks, later ones included, until none changes, and the chunks placed relative to one that moves (measured against it, or chained from its endpoint) move with it (Codex round 7: populations A, B, and both in three chunks 0, 600 and 120 nm right; chunk 2 was left at 0, now 600). One warning names the chunks left unanchored, and those among them whose CC over 5 μm overlapped beyond chance (a stage move rather than sparse data); the middle chunk of the case above shares no more sites with chunks 1 and 3 together than chance, so it stays unanchored. An unanchored chunk is then placed by the drift of the anchored chunks around it (`_interpolate_unanchored!`, after the refine, and after every `:iterative` pass with the set recomputed by `_unanchored_chunks`): between two, its total drift runs linearly in acquisition time from the drift at the earlier one's last frame to the drift at the later one's first frame; after the last, it holds that drift; its polynomial becomes that line (Claude review round 7: placed by its own polynomial, fitted to few localizations, the middle chunk ended 1-24 μm off, now 2-14 nm; a nearly dark chunk among dense ones 235-248 nm, now 2-3 nm). The 5 μm limit applies to the step at a boundary (chunks 3 μm apart each stopped at 3 μm), and for the CC against the anchored chunks to the step from the nearest anchored chunk. After the entropy refine, `_keep_seed_if_refine_loses_overlap!` keeps the shift the refine started from where it overlaps all earlier chunks, as placed, at significantly more sites than the refined one (`_overlap_leads`, weighted, `_TIE_Z`) or significantly more precisely (`_soft_leads`) (Codex round 6: a correct 60 nm left for 93 nm; on the simulated case above the refine moved the anchored chunk 490 nm, pulled by the misplaced middle chunk, and a guard against the previous chunk only, at a 0.05-of-localizations threshold, kept it; round 7: a refine to 86.7 nm kept every site within 30 nm at 2 nm precision). `:fft` measures its shifts on positions the model's intra polynomials have corrected (`_apply_intra_only`; with a warm start it corrected the drift twice), and its stage-move diagnostic reads the uncorrected input (it applies the intra polynomials itself). Core: `test/alignment_regressions.jl`, `test/alignment_regressions_r7.jl`.

(10) Sub-bin cross-correlation (review round 7). Every CC that an alignment decision uses (registered seeds and cold start, the `:fft` passes, `align_smld` `:fft` and `:entropy`, continuous boundaries) is `_cc_shift`. The overlap guard (`_accept_if_better_overlap!`, cold start and `:fft`) judges a CC within 30 nm of the incumbent on precision (`_soft_leads`; a hairline occupancy lead kept a randomized-sweep dataset at its starting zero, 10 nm off). `_cc_shift` is the capped `findshift` peak resolved within 1.5 bins by `_resolve_shift`, the precision-weighted mode of the displacements between the two sets of localizations (every pair within the window, each weighted by the inverse local densities of both, so a bright spot counts once; grid mode, then the fixed-point iteration of the Gaussian cross-correlation Σ w exp(-½ Σ (d - δ)²/(σ_i² + σ_j²))). Sets over 20,000 localizations are thinned by stride and a window holding over 64 partners is thinned with its weights scaled. The histogram bins quantized the shift: 40 sites localized 102 times at 2 nm precision, 20 nm apart, measured 0 in registered `driftcorrect` and `align_smld` (with `maxn = 100` every entropy neighbor is in the localization's own set, so the refine could not move either); ten localizations 40 nm apart were left at the 50 nm bin because the refine fell outside the arbiter's 30 nm window. Pairing each localization with only its nearest k partners biased the mode toward the coarse peak (21.3 nm for 20). The chance controls and the stage-move diagnostic keep the bin-level `findshift`.

(11) Site occupancy (review round 7). `_overlap_inliers` flags a localization where it, or a localization of its own dataset within `_OCC_SEP` of it, lies within the radius (`site = true`; the stage-move diagnostic, which reports a fraction of localizations, uses `site = false`). A covered site then counts whole in `_occupancy`. Flagging each localization alone, unmatched localizations within 30 nm of 20 matched sites cut them to 2.5 sites, eight isolated sites matched by a 3 μm shift scored 8, and `:fft` applied 3 μm (the Dilution limit of 0.2.9-0.2.10). The site flags contain the plain ones, so occupancy stays monotone in them.

### Inter-dataset Alignment (registered mode: CC-primary)

Registered-mode inter alignment (`_cc_primary_inter!`) treats **cross-correlation as the primary** per-dataset objective and **entropy as the refinement**. For each dataset (including the reference when there are three or more datasets), per Jacobi pass over one corrected snapshot:

1. **CC seed** — cross-correlation of the dataset (intra-corrected) against the corrected consensus of all *other* datasets, on **bin-count-capped histograms** (`findshift(...; maxcount=_CC_MAXCOUNT)`, 4 localizations per 50 nm bin), its peak resolved below the bin (`_cc_shift`, entry (10)). CC is globally robust: it finds the right alignment basin even for a dataset the merged-cloud entropy can't see; the cap limits how much any heavily populated bin counts, so a single bright spot no longer captures the peak, though an aggregate spread over many bins still can (hot spots, below). The seed is the CC shift unless the incumbent shift's consensus overlap is strictly higher.
2. **Entropy refine** — `findinter!` minimizes the entropy of the dataset merged with that consensus, starting from the seed (no L2 reg — the seed is the anchor; `cc_init=false`, so a zero seed is used as chosen rather than replaced by findinter!'s own CC). The merged-cloud entropy properly incorporates localization uncertainties (σ) and gives sub-CC-bin precision *when it starts in the right basin*.
3. **Overlap arbiter** (backstop, `_arbitrate`) — on per-localization inlier flags (within `_CC_VERIFY_RADIUS` = 30 nm of a consensus localization) the candidate of {refined, CC, incumbent} with the largest **occupancy** picks the basin (ties keep refined, then CC, then incumbent); among the candidates within `_CC_VERIFY_RADIUS` of that winner W that W does not lead at the site level (McNemar on the weighted discordant localizations, `z > _TIE_Z` = 2; W always joins; evaluated only when two or more distinct shifts remain) the one with the lowest **entropy cost** is kept. Costs within `_COST_RTOL` of each other, taken less their σ-only offset (entry (4) above), count as equal and equal costs keep the order incumbent, refined, CC (a flat cost has resolved nothing, so a refined shift that merely equals the CC does not displace the incumbent; gridphase_replica seed 2 was 8.6 nm off in b2795da). Without the lead gate, entropy computed against a biased reference could buy back lost coverage (49 sites vs 40 in the Codex fixture; extended `maxn=100` rose 50.3 to 53.2 nm). The cost is the objective `findinter!` minimizes, built by the shared `_inter_entropy_cost` and evaluated at each candidate's own shift with neighbors built there (`_arbiter_cost`). A lead of a few localizations between candidates this close is noise. Occupancy (`_occupancy`) is the sum of inverse local density weights `w_i = 1/n_i` over the inlier localizations, flagged at the level of sites (entry (11)) (`_occupancy_weights`; `n_i` = the dataset's own localizations within `_OCC_SEP` = 30 nm of localization i, itself included), i.e. the number of effective sites: a compact site (all localizations within 30 nm of each other, sites farther apart) counts 1 however often it was localized or which candidate covers it. The weights depend only on the dataset (shift and emitter-order invariant, up to summation rounding), and occupancy is monotone in the inlier flags: a strict superset of inliers never scores lower. `n_i` is an exact count from a k-d tree with per-node populations (`_count_within`; `inrangecount` is quadratic inside compact aggregates). Occupancy sums that are equal in exact arithmetic differ in the last bits by summation order, so every occupancy comparison (guard, seed, arbiter winner, the gate's b - c') uses `_occ_gt` with the absolute `_OCC_ATOL` = 1e-6 effective sites (the sums cover only the localizations where the candidates' flags disagree, so a relative tolerance would shrink with the disagreement; a 1e-8 difference between groups of 10,000 and 10,001 localizations must stay a tie), keeping the tie preferences (guard and seed: CC; arbiter: refined, CC, incumbent); without it Codex's ten-motif fixture applied or vetoed a 3 μm CC depending on emitter order. Two earlier definitions failed this: greedy per-candidate thinning (b2795da review: `:fft` applied 3 μm) and greedy fixed site assignment in index order (912f617 review: an early unmatched localization absorbed two inlier groups 36 nm apart, `:fft` applied 3 μm). A raw inlier count lets a wrong shift that lays sites localized many times onto the consensus outscore the true shift (the cross-basin fixture, test "cross-basin overlap decision", left a dataset 4.2 μm off in 0.2.9 and with a McNemar margin); occupancy cannot be bought by repeated localizations of the same site. The seed and the cold start / `:fft` guard (`_accept_if_better_overlap!`) score the same way and keep the 0.2.9 tie rule: the CC is used unless the incumbent's occupancy is strictly higher (ties go to the CC, typically both zero when a correct but bin-quantized CC lands just past the radius on sparse precise data; Codex review of 537b421: keeping the incumbent there left 213 nm). `_overlap_leads` (McNemar) serves the stage-move warning (unweighted, `_OVERLAP_Z`) and the tie gate (weighted, `_TIE_Z`). The arbiter is required because the entropy is ~1/N blind (below) and so cannot, on its own, reveal a refine that wandered to a wrong local minimum.

**Two datasets and (N-1)/N damping.** With two datasets only DS2 is aligned, against DS1 (DS1 is held; only the relative shift is defined). With three or more, every dataset including the reference is aligned against the others. In the small-offset regime, each refine measures an offset from the mean of the others, which move in the same pass, so a simultaneous update overcounts the relative correction by N/(N-1). After the arbiter picks `best`, a move within `_CC_VERIFY_RADIUS` (30 nm) of the incumbent is damped, `new = inc + (N-1)/N * (best - inc)`, removing that overcount; a larger move into another basin is applied in full. N counts datasets with localizations, and a dataset with none is skipped. Cold start, `:fft` and continuous mode are unchanged by this damping rule.

**Over-5-μm CCs.** No tier (`:singlepass`, `:iterative`, or `:fft`) applies a cross-correlation shift with a component over 5 μm, however well it overlaps. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions); the warning leaves the kept shift unchanged. All three `:fft` passes follow this rule. Continuous `:singlepass` and `:iterative` drop such a boundary CC and fall back to endpoint chaining at that boundary; a chunk left unanchored whose refused CC overlapped beyond chance is named as a possible stage move in the continuous warning (entry (9)).

With three or more datasets, the reference (DS1) is included so a misaligned reference is fixable, then the result is re-anchored to `inter[1]=0` (an image-invariant global shift). `:singlepass` does a CC cold-start vs DS1 (kept unless the incumbent, i.e. zero, overlaps DS1 strictly better) then 2 passes; `:iterative` runs 1 pass per outer iteration. `:fft` is a separate, faster path (CC only, no entropy refine): every CC there is capped too, and each CC shift is overlap-guarded by `_accept_if_better_overlap!`.

**Hot spots capture a raw-count CC (fixed in 0.2.9).** `findshift` takes the argmax of an *unnormalized* histogram cross-correlation over the whole field (every tier then drops a candidate with any component over 5 μm). A bright aggregate localized thousands of times in one 50 nm bin, present in some datasets only, dominates a raw-count CC: the peak lands wherever the other dataset's densest cluster overlays the hot spot, microns from the true shift. In 0.2.7–0.2.8 the cold start accepted any such peak under 5 μm and the arbiter only compared the CC seed with its own refine, so a captured peak could leave a dataset microns off while the run reported `converged` (the global entropy barely changes). The `:fft` tier had the same exposure. 0.2.9 fixes the cause by capping the CC histograms (`_CC_MAXCOUNT = 4`), with the incumbent kept as an arbiter candidate as a backstop. Chosen over four rounds of richer arbiter designs (sub-bin grid search, count-then-distance ranking) because each round's review found a new failure and the cap measured best: a 40-scenario randomized SMLMSim sweep with known truth had 0 failures (worst 21.5 nm registered, 38.5 nm `:fft`; base 0.2.8 15/40, worst 5.6 μm). The continuous chunk seed remained uncapped until 0.2.11, where a bright spot in one chunk could put a micron false step at a chunk boundary; it is now capped too (Core regression "Continuous chunk seed: hot spot in chunk 1", `test/continuous_hot_spot.jl`). `align_smld` (`:fft`, `:entropy`, and the affine global shift) was also uncapped until 0.2.11, where a bright site in the reference put the result 4.2 μm off (`:fft`, `:entropy`) or stopped the affine fit; it is now capped (Core regression "align_smld: hot spot in reference", `test/align_hot_spot.jl`). Regression tests: CI "Hot spot in early datasets: CC-primary inter + :fft (registered)", "CC-primary inter: incumbent just past the radius vs captured CC" (includes raw vs capped `findshift`), "Overlap guard accepts a quantized CC (sub-bin shift, sparse)", "Overlap guard: zero-overlap tie goes to the CC", "findshift 3D: thin z stack"; extended "Registered driftcorrect: hot spot in early datasets" (< 30 nm) and "Unshared hot spot in the scored dataset".

**Why CC-primary — entropy blindness.** The merged-cloud entropy is a *global* cost: one dataset being offset is only ~1/N of the cloud, so a ~50 nm error in a single dataset moves the entropy by <1 part in 10⁶. Entropy-*only* inter alignment therefore has almost no gradient to align an individual dataset and can leave one badly misaligned; for the same reason the old `:iterative` loop could wander the inter parameters without lowering the cost (see Quality Tiers). Making CC the primary objective supplies the global signal entropy lacks, while the overlap arbiter keeps the entropy refine from regressing it. Note: on diffuse, low-contrast data CC is imprecise (no structure to lock onto), but the overlap arbiter caps the damage by not accepting a shift that significantly lowers consensus occupancy (the near-tie rule can pick a candidate that leads by less than the significance margin). **Continuous mode uses a different mechanism** — consecutive-chunk cross-correlation seeding (see Dataset Modes / Continuous Mode Internals), not the merged-cloud consensus (whose cloud is smeared across chunks by the drift itself).

### Known limits (0.2.11)

- Continuous `:iterative`, hand-built only: a chunk observed in a few frames whose sites have different neighbors 10 nm away (Codex review round 2) gets a polynomial span of about 41 nm (Codex and Claude, round 6) that the frames it was seen in do not determine (the extrapolation limit below).
- Extrapolation into unobserved time (all versions; improved in 0.2.11): each chunk's (or dataset's) polynomial is fitted where it has localizations and extrapolated elsewhere, and `drift_trajectory` shows the extrapolated polynomial at frames with no localizations (dense, a middle chunk interrupted to 200 of its 2000 frames: its fitted drift at its unobserved ends is 315-808 nm off while its localizations end at 0.83 nm RMS). In continuous mode a chunk that no measurement ties to chunk 1 is no longer placed by extrapolation but by the drift of the tied chunks around it (entry (9)); that is exact only as far as the drift is linear across the gap, and after the last tied chunk the drift is held. (Localizations left out of the fit by `auto_roi`, the third place extrapolation reached, are closed by (8) above.)
- Hand-built only: pairs of sites 80 nm apart, all along x, one of each pair active early and the other late, are fitted as a 127 nm drift (without the self term: 4 nm): the measured-σ cost itself prefers merging them.
- A reference dataset made mostly of structure the other dataset lacks can prefer a wrong basin in registered mode (0.2.9 too).
- Data too sparse to align: the cross-correlation can find a clear offset over 5 μm, which is refused as a likely collection failure; the intra polynomials and the entropy refine can then leave a dataset more than 5 μm off, with almost no co-localization. Treat such datasets as failed (SMLMAnalysis flags them): no shift can be measured from them.
- Intra capture range: the intra fit starts near zero and finds a drift only inside a capture range, and past it returns most of the drift with `converged=true`. The coarse-to-fine stages (0.2.11) put it near 300 nm RMSD on the dense simulated fixture in `test/long/extended.jl`: 231-292 nm are captured, 396 nm (its `@test_broken`) is not. A long acquisition left unchunked can drift past the capture range; chunk it (`n_chunks`, `chunk_frames`).
- Abrupt stage jumps: the model is smooth within each chunk (each dataset when unchunked) and follows only part of an abrupt jump inside a chunk, leaving nearby localizations off by up to the remainder. A jump on a chunk boundary is measured by the chunk CC and, since 0.2.11, kept by `:iterative` (Long "Continuous :iterative keeps a 60 nm step on a chunk boundary": 0.29 nm RMS, 0.2 nm of the step left; without the self term and the reweighted prior, 97 nm), because the continuity prior is weighted λ/(2N): every target is penalized, with a weight falling as 1/N, so on a chunk with tens of thousands of localizations it is nearly inert.
- Periodic structure (hand-built only): when consecutive chunks sample lattice sites one period apart and bins are filled past the cap, the capped chunk CC prefers the neighboring period. The raw CC finds the right period only because of one bright site.
- Sparse chunks: a boundary between chunks too sparse to share sites beyond chance cannot be measured; a warning names the chunk, and it is placed by interpolating the drift of the measured chunks around it, or after the last of them by holding that drift (see (9) above): accurate only as far as the drift is smooth across it. On simulated data with `k_on` 0.01 in 1000-frame chunks no boundary was measured and the run ended 0.4-0.9 μm off; use longer chunks on sparse data (2000-frame chunks of the `k_on` 0.02 case: 1.6-4.8 nm).

### Quality Tiers

- `:fft`: Fast cross-correlation only (~10x faster, less accurate); ignores `dataset_mode`
- `:singlepass` (default): Single pass of intra then inter correction
- `:iterative`: Full intra↔inter refinement, one inter pass per iteration (registered: a CC-primary pass; continuous: in-place inter refine, no per-iteration re-chain). Convergence trips when the max change across **both** inter and intra parameters falls below `convergence_tol`. In **both** modes an entropy **cost-plateau** early exit also applies (relative improvement of the entropy's drift-dependent part < `_ENTROPY_REL_TOL`=1e-4; a pass that raises the entropy is undone and ends the loop, see "Entropy self term" (5)): a movement-only test can run to the iteration cap at ~0% gain whenever the cost sits in a near-flat basin — registered via merged-cloud entropy blindness (above), continuous because the CC-seeded singlepass already solves the alignment so the iterate loop only wobbles params below the entropy scale. (This previously mis-reported `converged=false` on flat-basin continuous runs that had in fact reached the entropy floor — fixed in 0.2.8 by extending the plateau exit to continuous mode.)

### Dataset Modes

- `:registered` (default): Datasets are independent acquisitions with spatial overlap. Uses CC-primary inter alignment via `_cc_primary_inter!()` (CC seed → entropy refine → overlap arbiter).
- `:continuous`: One long acquisition split into chunks. Inter-chunk alignment **measures** each boundary shift by cross-correlating consecutive chunks (`_ccseed_inter_continuous!`), with polynomial endpoint-chaining kept as a per-boundary fallback at a boundary with an empty chunk (no CC is attempted), where the CC neither agrees with the endpoint candidate (within 30 nm) nor overlaps the previous chunk significantly better than it and than chance, or where its step exceeds the 5 μm component limit. A placement not tied to chunk 1 by measurements is tried once more by CC against all chunks that are, and after the forward pass again with later ones included; a chunk still not tied to chunk 1 is named in a warning. A CC that throws stops the run. Consecutive chunks share structure (same FOV, adjacent in time), so CC is reliable. Unlike endpoint extrapolation it neither accumulates directional residual nor propagates a single bad-boundary blow-up down the chain (see Continuous Mode Internals).

**Chunking guidance for continuous mode**: Consider chunking when acquisitions exceed ~4000 frames, using `chunk_frames=4000` as a reasonable maximum. Shorter acquisitions can use a single polynomial with moderate degree. Each chunk's inter shift is measured against the previous (corrected) chunk by cross-correlation; a soft intra boundary prior keeps the per-chunk polynomials continuous across boundaries.
```julia
# Short acquisition (<4000 frames) - single polynomial
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous, degree=3)

# Long acquisition - chunk into ~4000 frame segments
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous, chunk_frames=4000)

# Multi-file data - datasets already separate, no explicit chunking needed
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous)
```

For trajectory plotting in continuous mode, use the default: the fitted drift per chunk, `inter + intra`, including the shift at each chunk boundary (`cumulative=true` joins the polynomial endpoints and leaves those shifts out). At frames without localizations it shows the extrapolated polynomial. Its frame axis is the acquisition's: each chunk spans its own frames (chunks can differ in length):
```julia
traj = drift_trajectory(info.model)
```

## Usage Patterns

### Basic Usage
```julia
using SMLMDriftCorrection

# Returns tuple (smld_corrected, info::DriftInfo)
(smld_corrected, info) = driftcorrect(smld)

# Access model for trajectory extraction
traj = drift_trajectory(info.model)
# traj.frames, traj.x, traj.y ready for plotting
```

### Testing with Simulated Drift
```julia
DC = SMLMDriftCorrection

# Create random drift model
drift_model = DC.LegendrePolynomial(smld; degree=2, initialize="random", rscale=0.1)

# Apply drift (for testing)
smld_drifted = DC.applydrift(smld, drift_model)

# Correct drift (inverse operation - exact recovery)
smld_recovered = DC.correctdrift(smld_drifted, drift_model)
```

### Warm Start
```julia
# First dataset
(smld1_corrected, info1) = driftcorrect(smld1; degree=2)

# Second dataset - use model from first as starting point
(smld2_corrected, info2) = driftcorrect(smld2; warm_start=info1.model)
```

### Aligning Independent SMLDs

`method=:entropy` uses a CC seed, entropy refinement, and the registered overlap arbiter to guard against an entropy refine that wanders from a correct CC seed (the merged-cloud entropy is blind to a single offset, as in registered mode).

```julia
using SMLMDriftCorrection

# Align separate acquisitions to a common reference (smlds[1])
(aligned, info) = align_smld(smlds; method=:entropy)
info.shifts  # shift applied to each SMLD

# FFT-only (faster, less accurate)
(aligned, info) = align_smld(smlds; method=:fft)

# Affine alignment (rotation + scale + translation)
(aligned, info) = align_smld(smlds; transform=:affine)
info.transforms[2]  # AffineTransform2D(θ, scale, tx, ty)
info.shifts[2]      # translation component [tx, ty]

# Config struct form
config = AlignConfig(method=:entropy, transform=:affine, maxn=100)
(aligned, info) = align_smld(smlds, config)
```

### Filtering to ROI
```julia
x = [e.x for e in smld.emitters]
y = [e.y for e in smld.emitters]
# Thresholds are in μm
mask = (x .> 6.4) .& (x .< 12.8) .& (y .> 6.4) .& (y .< 12.8)
smld_roi = filter_emitters(smld, mask)
```

## Key Parameters

- `quality=:singlepass`: Quality tier (`:fft`, `:singlepass`, `:iterative`)
- `degree=2`: Polynomial degree for intra-dataset drift
- `maxn=100`: Maximum neighbors for entropy calculation
- `dataset_mode=:registered`: How to handle multi-dataset alignment
- `chunk_frames` / `n_chunks`: Chunking for continuous mode
- `max_iterations=10`: Iterations per attempt for `:iterative` mode (a non-converged run is retried from its current model up to 3 times)
- `convergence_tol=0.001`: Convergence tolerance (μm) for `:iterative` mode
- `warm_start=nothing`: Previous model for warm starting optimization
- `shift_scale=1.0`: No effect — read by no dataset mode. It was the registered-mode L2 inter-shift prior (λ=1/σ²) through 0.2.5; CC-primary registered inter (released in 0.2.7) uses no L2 prior. Kept in `DriftConfig` so existing configs construct; a non-default value logs one warning (`maxlog=1`). Whether registered mode should use it again is an open design question (after 0.2.9).
- `verbose=0`: 0=quiet, 1=info, 2=debug

### Auto-ROI Parameters

- `auto_roi=false`: Set to `true` for faster processing using a dense spatial subset (~15% of data). Trades some accuracy (~1.4nm vs ~0.5nm RMSD) for speed.
- `σ_loc=0.010`: Typical localization precision (μm) for ROI sizing
- `σ_target=0.001`: Target drift precision (μm) for ROI sizing
- `roi_safety_factor=4.0`: Safety multiplier for required localizations

When `auto_roi=true`, selects a contiguous rectangular region from the densest part of the FOV. This preserves blink pairs from the same emitters which is essential for entropy-based optimization. The region is used only when it holds localizations of every dataset wherever in time the dataset has any (`_roi_frame_gaps`, see "Entropy self term" (8)); otherwise the run fits all localizations and `info.roi_indices` is `nothing`.

### Alignment Parameters (align_smld)

- `method=:entropy`: `:entropy` (CC + entropy refinement + registered overlap arbiter) or `:fft` (CC only)
- `transform=:shift`: `:shift` (translation only) or `:affine` (rotation + scale + translation)
- `maxn=100`: Maximum neighbors for entropy calculation
- `histbinsize=0.05`: Histogram bin size (μm) for cross-correlation

The CC histograms are capped at 4 localizations per bin; affine tiles use uncapped Gaussian-rendered images.

`method=:entropy` now arbitrates the refine against its CC seed (Core test "align_smld entropy refine is arbitrated", `test/overlap_decision.jl`): before 0.2.11 an entropy refine could wander far from a CC seed within a few nm of the truth.

Note: `transform=:affine` is 2D only and ignores `method`; see the `align_smld` docstring for requirements. `info.transforms` stores a similarity approximation (`AffineTransform2D` with fields `θ`, `scale`, `tx`, `ty`); the exact affine correction is in `info.diagnostic`.

## Units

All distance units are in **micrometers (μm)**.

### SMLMData Compatibility and Emitter Types

Current compat: SMLMData 0.7. The package never constructs emitters: it copies them and sets fields (`x`, `y`, `z`, and `frame`/`dataset` when `chunk_smld` relabels chunks), so any mutable emitter type works, including GaussMLE's fit types (`Emitter2DFitSigma`, `Emitter2DFitGaussMLE`, ...), which carry extra fields and define no keyword constructor. Rebuilding emitters through SMLMData's keyword constructor made chunked continuous mode throw a `MethodError` on the fitter's own output (fixed in 0.2.11; test `chunk_emitter_type.jl`). `nDims` falls back to `hasfield(:z)` for types outside SMLMData.

### Continuous Mode Internals

For continuous mode (singlepass), inter-shifts are **CC-seeded per boundary** (`_ccseed_inter_continuous!`): cross-correlate consecutive intra-corrected chunks on histograms capped at 4 localizations per 20 nm bin, and keep the CC where it agrees with the endpoint candidate (within `_CC_VERIFY_RADIUS`) or leads it in occupancy against the corrected previous chunk and beats chance (entry (9) above); then entropy-refine regularized by boundary-gap estimates (`_estimate_continuous_lambda`, λ on the mean inter cost), starting at the measured shift (`cc_init = false`). An empty chunk is skipped, and the next chunk is cross-correlated against the last chunk that has localizations. Endpoint-chaining (`endpoint_drift()` − `startpoint_drift()`) survives as the per-boundary fallback at a boundary with an empty chunk (no CC is attempted), where the CC passes neither test, or where its step exceeds the 5 μm component limit; a placement not tied to chunk 1 is tried once more against all chunks that are (anchored, entry (9)), after the forward pass with later ones included, a chunk still not anchored is named in a warning, and after the refine `_keep_seed_if_refine_loses_overlap!` keeps the starting shift where it overlaps all earlier chunks at significantly more sites than the refined one. A CC that throws stops the run. Because CC *measures* each boundary, it avoids endpoint extrapolation's two failure modes: slow directional accumulation, and a single bad boundary (a degree-d polynomial blowing up at t=±1) propagated down the cumulative chain. The `:iterative` continuous path is separate (soft intra boundary priors + no per-iteration re-chain, `b463bd1`) and is left on its own machinery. Key functions: `endpoint_drift()`, `startpoint_drift()`, `evaluate_drift()` in `legendre.jl`.

## Key Dependencies

- **SMLMData.jl**: SMLD, Emitter types (compat: 0.7)
- **NearestNeighbors.jl**: KDTree for efficient spatial queries
- **Optim.jl**: BFGS for inter-dataset, Nelder-Mead for intra-dataset (10000 iterations)
- **LegendrePolynomials.jl**: Orthogonal polynomial basis (`Pl`)
- **SMLMSim.jl**: Test data generation (a test dependency only, in test/Project.toml)
