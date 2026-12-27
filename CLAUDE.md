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
6. Optional continuation: `driftcorrect(smld, info::DriftInfo)` refines from previous result, reusing the original run's `dataset_mode` and chunking (so chunked continuous results continue). It takes the original, uncorrected input, fits all its localizations (`roi_indices = nothing`), and reports its own call: `history` starts at the entropy of the model it was given (of a `:fft` result, after the `:singlepass` fits that come first) on this input and `maxn`, and `iterations` counts that start and the kept passes (appending to the old history mixed entropies of another `maxn` into one series)

**A failed CC stops the run.** CC is the primary inter-dataset objective in registered mode and the boundary measurement in continuous mode. Entropy is about 1/N blind to one dataset's offset, so without CC a dataset can end up microns off with `converged=true` and no other sign. A healthy FFT stack does not fail on valid input, so a failure means a broken environment, a bug, or invalid input, and a run without CC cannot be trusted. A CC that fails in the FFT logs an `@error` line and stops by rethrowing the original error. An input the cross-correlation refuses throws its own error without an `@error` line. Interrupts propagate without an error log. FFTA 0.3.2 broke `plan_rfft`, and while CC errors were swallowed a run lost its cross-correlations without a message.

### Source Files

- `interface.jl`: Main `driftcorrect()` function with quality tiers - start here
- `legendre.jl`: `LegendrePolynomial`, `IntraLegendre`, `LegendrePoly1D` types and evaluation
- `intrainter.jl`: `findintra!()`, `findinter!()`, `applydrift()`, `correctdrift()`
- `costfuns.jl`: `NeighborSum`, the one entropy cost of all fits, with its exact derivatives, and the minimizer (`fit_drift`)
- `cost_entropy.jl`: Entropy calculations (KL divergence, `entropy_HD`, `ub_entropy`)
- `utilities.jl`: `filter_emitters()`, `chunk_smld()`, `drift_trajectory()`; `_usable()` marks the localizations a fit can use
- `slice_check.jl`: Check of a finished correction, run by both `driftcorrect` methods (`_slice_check`: every time slice against all other localizations by a histogram of position differences, and groups spread evenly over the data for the chance level, with the shift found for each slice taken off first (drift left in many datasets would smear the groups, and until 0.2.11 the check then stayed silent) and each localization compared only with those outside its own slice (`slice_of`; with its unmoved neighbors in the slice the shift taken off would come back as chance); the number of runs that make a group is a prime that does not divide the number of datasets, because ten runs fell at the same phase of 10 or 20 datasets and drift that is the same in each, a stage that settles at every start, counted as chance; `_warn_slices`; `_warn_unchecked` for datasets or chunks with too few localizations to check and slices the data cannot judge). A slice's peak farther than `_SLICE_APART` = 50 nm from zero counts only if it rises `_SLICE_LEAD` = 5 times the noise above the histogram's value at zero shift, else the slice is not judged: on simulated movies of 400 to 1,000 localizations with 0.2 to 0.4 returns a molecule, 30 of 273 right corrections are still called shifted (144 of 272 before), and a jump of 100 nm half way passes in silence in 0 or 1 of 20 movies (up to 8 before). Closer in, zero lies on the flank of the peak itself, and the rule would hide shifts of 15 to 30 nm in dense data
- `crosscorr.jl`: Cross-correlation helpers (`findshift` with optional `maxcount` bin cap, `histimage2D`, `crosscorr2D`; `_shared_cc_roi` builds the histogram ROI: the field of both cameras in x/y, both SMLDs' z range padded by three bins in 3D; 3D correlations run in single precision)
- `roi_selection.jl`: Auto-ROI subsampling (`calculate_n_locs_required`, `find_dense_roi`)
- `affine.jl`: Affine (similarity) transform functions: `apply_affine_2d/3d`, `correct_affine_2d/3d`, `apply_affine_transform!`
- `joint.jl`: the joint fit (`quality = :joint`), see Joint Fit
- `align.jl`: `align_smld()` for alignment of independent SMLDs (shift or affine transform)
- `typedefs.jl`: Abstract types, `InterShift`, `DriftInfo`, `AlignConfig`, `AlignInfo`, `AbstractAlignTransform`, `ShiftTransform`, `AffineTransform2D/3D`

### Threading

Intra-dataset correction is parallelized with `Threads.@threads` (each dataset independent). Registered inter alignment (`_cc_primary_inter!`) is also threaded — each dataset's CC seed + entropy refine + overlap arbiter runs against a precomputed corrected snapshot. Continuous CC-seeding (`_ccseed_inter_continuous!`) is sequential (a consecutive-chunk chain), while its inter refine pass (`findinter!`) is threaded.

### The neighbor sum (all entropy fits)

The intra fits (per dataset and against the merged cloud), the inter refine, the arbiter cost and `align_smld(method=:entropy)` share one sum, `NeighborSum`, in 2D and 3D. Every drift is linear in its parameters, x_i(θ) = x_i - Σ_b Φ_bi θ_b per axis: Φ is the Legendre basis at the localization's frame (intra), 1 (inter shift), or 0 (localizations of other datasets, which stay). `neighbor_cost!` gives the cost and its exact derivative; the logarithms and 1/σ² of a pair are prepared per localization, and `_exp_neg` is an exponential the compiler vectorizes (Base's is called once per pair, which took most of the time). It runs in double precision: the value, with `entropy_HD` added as `_shift_cost` does, equals the former cost functions' to 1e-12, so `_COST_RTOL` still holds.

`fit_drift` minimizes with BFGS on fixed neighbors and finds them again only when the drift has moved more than 100 nm (`_REBUILD_THRESHOLD`). The first step's length comes from `curvature`, a parabola that touches the cost and lies on or above it; the mean curvature is added in every direction, since without it steps along directions few pairs constrain left some chunks of under 200 localizations hundreds of nm off (degree 3). Penalties (`Pull`: the continuous boundary prior, the inter refine's and `align_smld`'s pull toward the measured shift) are quadratic in θ and added with their derivatives.

### Entropy self term (0.2.11)

The intra entropy sums (per-dataset and merged-cloud, 2D and 3D) and `ub_entropy` include the localization's own term: `_logsumexp_self(kl, k)` = log(1 + Σ_j exp(-KL_ij)), as in the bound of Cnossen et al. (2021), whose sum runs over every component, j = i included. The intra costs normalize it by log(k + 1) and leave out the entropies of the localizations' own Gaussians; `ub_entropy`, the reported value, uses the mixture weight 1/N and the mean of the full component entropies (K/2) log(2πe) + Σ_k log σ_k. Both differences are constants in the drift. Before the self term it was left out, so a localization with no partner nearby contributed -KL to its nearest unrelated neighbor, quadratic in the distance and unbounded, and on sparse data where most molecules are localized in a single burst those terms decided the intra fit (spurious drift of tens to hundreds of nm, and real drift missed). The same terms fail a straight drift among sites seen many times with a few percent of stray localizations, whatever the search: the lowest cost is then at a wrong drift (Core `test/stray_localizations.jl`). The inter refine keeps the sum without it, (4). Core tests: `test/intra_self_term.jl`, `test/entropy_report_iterative.jl`.

Three things go with it, and the review of the change found six more, (4)-(9). (1) Several starts: the self term also bounds the long-range pull that let the old cost reach a partner spread far by a large drift, so the per-dataset fit (`findintra!`, every start) runs the measured-σ fit from its starting model and from the end of each coarse stage (σ widened in quadrature by `_INTRA_COARSE_SIGMAS` = (160, 80, 40) nm, each stage starting from the last), and keeps the end with the lowest measured-σ cost with neighbors found at each (a tie keeps the fit from the starting model; ends whose coefficients agree within 0.1 nm, `_same_fit`, are one and are not scored). On the dense fixture of `test/long/extended.jl` the coarse stages capture degree-2 drifts of 231-292 nm RMSD (Long "Intra capture range"); the measured-σ fit alone left 108-157 nm. The comparison is needed because the coarse stages can merge different nearby sites active at different times into a drift that is not there (Codex review round 2: a stationary hand-built sample went to a 70.6 nm span; with the comparison 0). Fits from the end of every stage, not only of the last, make up for a local minimizer: Nelder-Mead, used before, began with 25 nm steps that carried it over shallow minima. On SMLMSim tetramers 200 nm across, drift scale 100 nm, BFGS from two starts was worse than Nelder-Mead at about 150 localizations per dataset (mean error 48.0 against 44.4 nm over 360 fits) and from all four better (33.8 nm); from about 380 localizations per dataset on, all three reach the same drift. (2) The continuous `:iterative` intra boundary prior is weighted as a log-posterior, λ/(2N) on the mean cost (λ = 1/σ_endpoint², N the chunk's localizations): with λ on the mean directly, the prior could outweigh a data term the self term keeps bounded (each localization's term moves by at most log(k + 1)). No fixed weight passed both of Codex's hand-built continuous cases (two chunks with a 16 nm boundary step the CC rounded to 0: fails with λ; a chunk observed only in frames 55-58 with misleading neighbors: 78 nm span with λ/(2N)), so SMLMSim data decided: a middle chunk interrupted to a 200-frame window, dense, λ/(2N) 0.7-0.8 nm, λ 112-279 nm, main before the self term 3-30 μm; a last chunk half covered, sparse, 4-7 nm vs 6-9 nm vs 1.6-3 μm (a session script, not in the package). (3) Neighbor lists drop the query by identity (`_fill_others!`), not by position: with coincident localizations KNN can return another one first, which counted the self term twice and lost a real neighbor (all builders, `ub_entropy` and `position_frame_correlation` too).

(4) The inter refine (`_shift_sum`, so also the arbiter cost and `align_smld(method=:entropy)`) keeps the neighbor sum without the own term, normalized by log k, and the continuous inter refine keeps its L2 penalty toward the CC-measured shift at λ on the mean cost. Both were tried with the own term (review round 5) and failed: the refine starts at a CC seed quantized to its 50 nm bin, and the unbounded pull is what reaches a partner across that bin; with the bounded term, ten sites at 2 nm precision shifted 20 nm were left at the 0 nm seed by both `align_smld(method=:entropy)` and registered `driftcorrect` (exp(-50) at 10 σ). Weighting the continuous penalty λ/(2N) to suit the bounded cost let a hand-built chunk's refine leave a correct 60 nm CC measurement for 99 nm. Taken by itself the penalty is 2N times too heavy and `_estimate_continuous_lambda` measures the gaps without the shifts, but repairing both with the unbounded cost is worse: with 25% uniform false localizations every one of 28 simulated movies got worse and 5 ended 15 to 91 nm off (none before), though movies without false localizations gained 0.2 to 2 nm. The weight can only change together with the cost. The gain was small (sparse registered inter error RMS 2.7 -> 2.4 nm 3D, 1.4 -> 0.8 nm 2D), and the CC seed, the overlap arbiter and the continuous penalty guard the refine against the pull of unrelated neighbors. `ub_entropy` (`info.entropy`, `info.history`, the `:iterative` stopping test) is the bound per localization: the mean entropy of the localizations' Gaussians (`_component_entropy_mean`, (K/2) log(2πe) + Σ_k log σ_k) minus the mean of log((1 + Σ_j exp(-KL_ij))/N) over each localization's own term and its maxn nearest others. Cutting the sum leaves out positive terms, so it stays an upper bound on the mixture's entropy (with 1/(k + 1) in place of 1/N it fell below it: two clusters of 101 coincident 10 nm Gaussians, -6.37 against -5.68). Before 0.2.11 it also added the summed `entropy_HD` (per localization ½ log(2πe) + ½ Σ_k log σ_k, not the component's entropy) instead of the mean component entropy (three coincident Gaussians reported -9.56 against -6.37). `entropy_HD` stays only in `_shift_cost`, the arbiter's cost, whose tie tolerance `_COST_RTOL` is relative to it.

(5) The `:iterative` stopping test measures the relative improvement of the entropy's drift-dependent part, the mean neighbor term (`_entropy_progress`, `_entropy_constant`; the entropy reaches the constant only when every localization coincides with its neighbors and they share their precisions, and otherwise stays above it). Before 0.2.11 it divided by |ub_entropy|, which the θ-independent summed `entropy_HD` dominated, so a pass's relative improvement was nearly always under the 1e-4 plateau threshold and `:iterative` stopped at the first pass under it, usually the second (not always: a simulated three-dataset, 500-frame input took five passes), and a rise in the entropy counted as a plateau and was kept with `converged = true`. A pass that raises the entropy now ends the loop. In continuous mode it is undone (the model before it is kept, its entry left out of `info.history`, `info.iterations` not counting it), since the next pass would start from the same model. In registered mode its inter shifts stand, because the overlap arbiter chose them where the merged-cloud entropy is ~1/N blind (Codex round 6: one spot localized 60 times per dataset made the entropy prefer 0 over a correct shift, and undoing the pass discarded it; Core uses a 200 nm shift, which the bin-quantized CC measures exactly); its intra models are kept only if they lower the entropy at those shifts. Each call of `_driftcorrect_iterate!` first computes the entropy of the model it starts from on its own data and `maxn` and compares the first pass with that (a continued `:singlepass` result has no history, and a continuation can change `maxn`); it starts an empty history, so a history's entries are each computed with the data and `maxn` of the call that made them, and `info.iterations == length(info.history)`. Letting a rise continue the loop instead made Core's dark-dataset continuous `:iterative` case end 11.9 nm off against 10 nm. Core (`test/entropy_report_iterative.jl`): ":iterative progress is measured on the drift-dependent entropy", ":iterative runs while passes lower the entropy", "Registered :iterative keeps the arbiter's shift when the entropy prefers another", "Continuation compares each pass with its own starting entropy", "A continued :fft result counts its own history", "A continuation fits all localizations and reports no region".

(6) Chunks of one acquisition can differ in length (`chunk_smld`: equal chunks, the last also takes the remainder, so `smld.n_frames` of the chunked SMLD is the longest chunk's). Each chunk's polynomials span its own frames (`_set_frame_counts!`; `_chunk_frame_counts`; `_frame_count(intra)`), so every chunk-end evaluation (boundary prior targets, `_estimate_continuous_lambda`, the endpoint-chaining fallback, the convergence test's drift vectors, `findintra!`) and `drift_trajectory`'s global frame axis use the chunk's own last frame; a `frames` range is clipped to each dataset's frames. A new model and a warm start take the input's counts (a warm start's coefficients only seed the fit under `:singlepass` and `:iterative`; under `:fft` they are applied after the same rescaling, so a model of another length is stretched in time; a model from chunks of 333, 333 and 335 frames seeding three 335-frame datasets threw a DomainError); a warm start for another number of datasets seeds the datasets both have (`_warm_model`), and one of other dimensions throws an `ArgumentError`. A continuation requires the model's per-dataset frame counts to be the input's and throws an `ArgumentError` naming both when they differ (a model with the longest chunk's count on every chunk, as models before 0.2.11 had, is refused: reinterpreting its coefficients over the chunk's own frames moved its correction before any fit). Before 0.2.11 every chunk used the longest chunk's count: a shorter chunk's end was evaluated past its last frame, and the trajectory drew extra frames per chunk with its axis running ahead (1001 frames in 3 chunks: 1005 points, chunk 2 from frame 336). Core: `test/chunk_frame_counts.jl`.

(7) A cold start (no warm start) begins at zero drift. Before 0.2.11 `findintra!` began at random coefficients of about 10 nm, and from 1 of 40 such starts both candidates of the stationary hand-built sample (Core "keeps the measured-σ candidate") landed on a 70.6 nm span; from zero, none.

(8) `auto_roi` is used only when its region holds localizations of every dataset wherever in time the dataset has any (`_roi_frame_gaps`, over the frames each dataset is observed in, from its first to its last: each twentieth of that span that has localizations must have some in the region; covering the parts takes at least as many distinct frames as there are parts with localizations (at most 20), enough to constrain a degree below that number); otherwise the run fits all localizations, warns, and `info.roi_indices` is `nothing` (a continuation, which fits all localizations, reports `nothing` too). The region is sized with the degree of the model actually fitted (a warm start's). Codex round 6: a region seeing only frame 950 of observations at 901, 950 and 1000 left 79 nm of a degree-1 drift; round 7, with the parts still fractions of all 2000 frames: observed in frames 901-940, a region at frames 920 and 921 left 78 nm. The fit applies each dataset's polynomial to all its localizations, so outside the region's frames the correction was the polynomial extrapolated: Codex's round-5 case (a middle chunk the region saw in frames 2900-3100 of 2000-4000) put the other 260 localizations 4.4 μm off, 3.8 nm without the region, and a dataset with no localization in the region kept its starting model (with a warning). Core: "auto_roi fits all localizations when its region leaves a dataset's frames out", "auto_roi sizes its region with a warm start's degree".

(9) `:fft` measures its shifts on positions the model's intra polynomials have corrected (`_apply_intra_only`): with a warm start it measured the warm start's drift between datasets as a shift on raw positions and the output corrected that drift twice (a linear drift of ±0.1 μm left two datasets 0.2 μm apart). Every pass also measures against dataset 1 as the output places it: at the start the warm model's `inter[1]` is subtracted from every dataset's shift (a continuous-mode model has `inter[1] != 0` after `_normalize_continuous!`; without this chunk 1 ended that far from the rest, 11 nm against 1 nm on a simulated 4000-frame, four-chunk acquisition), and a cold start is unchanged. A warm model for `:fft` must describe this acquisition's drift: its intra polynomials are applied, not fitted. Its stage-move diagnostic reads the uncorrected input, since it applies the intra polynomials itself. Core: `test/fft_warm_start.jl`.

### Inter-dataset Alignment (registered mode: CC-primary)

Registered-mode inter alignment (`_cc_primary_inter!`) treats **cross-correlation as the primary** per-dataset objective and **entropy as the refinement**. For each dataset (including the reference when there are three or more datasets), per Jacobi pass over one corrected snapshot:

1. **CC seed** — cross-correlation of the dataset (intra-corrected) against the corrected consensus of all *other* datasets, on **bin-count-capped histograms** (`findshift(...; maxcount=_CC_MAXCOUNT)`, 4 localizations per 50 nm bin). CC is globally robust: it finds the right alignment basin even for a dataset the merged-cloud entropy can't see; the cap limits how much any heavily populated bin counts, so a single bright spot no longer captures the peak, though an aggregate spread over many bins still can (hot spots, below). The seed is the CC shift unless the incumbent shift's consensus overlap is strictly higher.
2. **Entropy refine** — `findinter!` minimizes the entropy of the dataset merged with that consensus, starting from the seed (no L2 reg — the seed is the anchor; `cc_init=false`, so a zero seed is used as chosen rather than replaced by findinter!'s own CC). The merged-cloud entropy properly incorporates localization uncertainties (σ) and gives sub-CC-bin precision *when it starts in the right basin*.
3. **Overlap arbiter** (backstop, `_arbitrate`) — on per-localization inlier flags (within `_CC_VERIFY_RADIUS` = 30 nm of a consensus localization) the candidate of {refined, CC, incumbent} with the largest **occupancy** picks the basin (ties keep refined, then CC, then incumbent); among the candidates within `_CC_VERIFY_RADIUS` of that winner W that W does not lead at the site level (McNemar on the weighted discordant localizations, `z > _TIE_Z` = 2; W always joins; evaluated only when two or more distinct shifts remain) the one with the lowest **entropy cost** is kept. Costs within `_COST_RTOL` count as equal and equal costs keep the order incumbent, refined, CC (a flat cost has resolved nothing, so a refined shift that merely equals the CC does not displace the incumbent; gridphase_replica seed 2 was 8.6 nm off in b2795da). Without the lead gate, entropy computed against a biased reference could buy back lost coverage (49 sites vs 40 in the Codex fixture; extended `maxn=100` rose 50.3 to 53.2 nm). The cost is the objective `findinter!` minimizes, built by the shared `_inter_sum` and evaluated at each candidate's own shift with neighbors built there (`_arbiter_cost`). A lead of a few localizations between candidates this close is noise. Occupancy (`_occupancy`) is the sum of inverse local density weights `w_i = 1/n_i` over the inlier localizations (`_occupancy_weights`; `n_i` = the dataset's own localizations within `_OCC_SEP` = 30 nm of localization i, itself included), i.e. the number of effective sites: a compact site (all localizations within 30 nm of each other, sites farther apart) counts 1 however often it was localized or which candidate covers it. The weights depend only on the dataset (shift and emitter-order invariant, up to summation rounding), and occupancy is monotone in the inlier flags: a strict superset of inliers never scores lower. `n_i` is an exact count from a k-d tree with per-node populations (`_count_within`; `inrangecount` is quadratic inside compact aggregates). Occupancy sums that are equal in exact arithmetic differ in the last bits by summation order, so every occupancy comparison (guard, seed, arbiter winner, the gate's b - c') uses `_occ_gt` with the absolute `_OCC_ATOL` = 1e-6 effective sites (the sums cover only the localizations where the candidates' flags disagree, so a relative tolerance would shrink with the disagreement; a 1e-8 difference between groups of 10,000 and 10,001 localizations must stay a tie), keeping the tie preferences (guard and seed: CC; arbiter: refined, CC, incumbent); without it Codex's ten-motif fixture applied or vetoed a 3 μm CC depending on emitter order. Two earlier definitions failed this: greedy per-candidate thinning (b2795da review: `:fft` applied 3 μm) and greedy fixed site assignment in index order (912f617 review: an early unmatched localization absorbed two inlier groups 36 nm apart, `:fft` applied 3 μm). A raw inlier count lets a wrong shift that lays sites localized many times onto the consensus outscore the true shift (the cross-basin fixture, test "cross-basin overlap decision", left a dataset 4.2 μm off in 0.2.9 and with a McNemar margin); occupancy cannot be bought by repeated localizations of the same site. The seed and the cold start / `:fft` guard (`_accept_if_better_overlap!`) score the same way and keep the 0.2.9 tie rule: the CC is used unless the incumbent's occupancy is strictly higher (ties go to the CC, typically both zero when a correct but bin-quantized CC lands just past the radius on sparse precise data; Codex review of 537b421: keeping the incumbent there left 213 nm). `_overlap_leads` (McNemar) serves the stage-move warning (unweighted, `_OVERLAP_Z`) and the tie gate (weighted, `_TIE_Z`). The arbiter is required because the entropy is ~1/N blind (below) and so cannot, on its own, reveal a refine that wandered to a wrong local minimum.

4. **Chance** (`_shift_on_sites`, `src/align.jl`; also in the cold start and in `:fft`) — the kept shift stays when its matches over all sites are beyond doubt (`_chance` < `_SURE` = log 0.001; `_shown` is a quick test for it on 2000 localizations that ordinary data pass). Otherwise `_align_seed` judges the raw, capped and once-per-bin CCs and the incumbent as in `align_smld`; one that an entry over 10 localizations a site (`seed.k > 1`) shows beyond doubt, with at least twice the log evidence of the kept shift, replaces it and is refined on those sites (`_refine_on`). Evidence of all sites alone does not replace it: on datasets of about 400 localizations with one molecule in four returning, it cured shifts micrometers off in 12 of 168 movies but moved right ones by 5 to 17 nm in 6. Reason: datasets that share 3 to 10 beads and no returning molecule ended hundreds of nm apart without a warning (0.2.10 too), because chance brings more molecules together under some shift than there are beads. `_warn_apart` names datasets whose final shift chance explains. Core `test/datasets_on_beads.jl`.
   **Joined blinks.** SMLMAnalysis joins the localizations of a blink over frames before the drift correction; an always-on bead is then one localization in a dataset, with the frame number of its first and the mean position of all. Counts cannot find it. Where the count-based evidence fails, `_precise_shift` compares the localizations worth more than 10 to 1000 usual ones (`_worth`: median variance over their own; `_precise_sites`) by all their pairwise differences, since a histogram spreads three matches over several bins, and `_chance` judges the result by the same rule. No entropy fit follows (`k = 0` in `align_smld`): with uncertainties under 1 nm it would settle on one pair. `_whole_span` replaces the drift of the first frame by the mean over the frames the bead lasted: until the next localization at its place (150 nm) worth a quarter of it or more, else to the last frame recorded in its dataset. Its worth must not give the length: a bead brighter than a molecule then counted as on to the end where its track was cut, and one as dim as a molecule as gone halfway (up to 45 nm at 150 nm of drift, all beads alike, no warning). A bead that goes dark early is off by up to half the drift within the dataset; SMLMFrameConnection 0.4.1 will hand on `metadata["track_frames"]`. What chance gives is counted for precise sites from the pairs up to 1 μm beside the shift (`_pairs_beside`): spots of each channel's own within 2 μm were taken for shared beads in 11 of 12 pairs, micrometers off without a warning, while chance was counted as if they were spread over the field. `n` such pairs count as `n - √n`, else two of three shared beads that lie within 1 μm of each other hide the shift. To stay at the shift a dataset has (`also` of `_shift_on_sites`) less is asked (`_DOUBT`) than to move (`_SURE`): on all the others together the own bright spots of each add up, and places found beyond doubt on DS1 were given up in later passes (5 shared beads beside 20 of each dataset's own: 4 of 12 simulated movies lost, now none). `_warn_apart` still asks `_SURE`, so such a movie can be right and warned. `_warn_apart` asks the same evidence before it warns. Tests: `test/joined_beads.jl`.

**Two datasets and (N-1)/N damping.** With two datasets only DS2 is aligned, against DS1 (DS1 is held; only the relative shift is defined). With three or more, every dataset including the reference is aligned against the others. In the small-offset regime, each refine measures an offset from the mean of the others, which move in the same pass, so a simultaneous update overcounts the relative correction by N/(N-1). After the arbiter picks `best`, a move within `_CC_VERIFY_RADIUS` (30 nm) of the incumbent is damped, `new = inc + (N-1)/N * (best - inc)`, removing that overcount; a larger move into another basin is applied in full. N counts datasets with localizations, and a dataset with none is skipped. Cold start, `:fft` and continuous mode are unchanged by this damping rule.

**Over-5-μm CCs.** No tier (`:singlepass`, `:iterative`, or `:fft`) applies a cross-correlation shift with a component over 5 μm, however well it overlaps. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions); the warning leaves the kept shift unchanged. All three `:fft` passes follow this rule. Continuous `:singlepass` and `:iterative` drop such a boundary CC and fall back to endpoint chaining at that boundary without a warning.

With three or more datasets, the reference (DS1) is included so a misaligned reference is fixable, then the result is re-anchored to `inter[1]=0` (an image-invariant global shift). `:singlepass` does a CC cold-start vs DS1 (kept unless the incumbent, i.e. zero, overlaps DS1 strictly better) then 2 passes; `:iterative` runs 1 pass per outer iteration. `:fft` is a separate, faster path (CC only, no entropy refine): every CC there is capped too, and each CC shift is overlap-guarded by `_accept_if_better_overlap!`.

**Hot spots capture a raw-count CC (fixed in 0.2.9).** `findshift` takes the argmax of an *unnormalized* histogram cross-correlation over the whole field (every tier then drops a candidate with any component over 5 μm). A bright aggregate localized thousands of times in one 50 nm bin, present in some datasets only, dominates a raw-count CC: the peak lands wherever the other dataset's densest cluster overlays the hot spot, microns from the true shift. In 0.2.7–0.2.8 the cold start accepted any such peak under 5 μm and the arbiter only compared the CC seed with its own refine, so a captured peak could leave a dataset microns off while the run reported `converged` (the global entropy barely changes). The `:fft` tier had the same exposure. 0.2.9 fixes the cause by capping the CC histograms (`_CC_MAXCOUNT = 4`), with the incumbent kept as an arbiter candidate as a backstop. Chosen over four rounds of richer arbiter designs (sub-bin grid search, count-then-distance ranking) because each round's review found a new failure and the cap measured best: a 40-scenario randomized SMLMSim sweep with known truth had 0 failures (worst 21.5 nm registered, 38.5 nm `:fft`; base 0.2.8 15/40, worst 5.6 μm). The continuous chunk seed remained uncapped until 0.2.11, where a bright spot in one chunk could put a micron false step at a chunk boundary; it is now capped too (Core regression "Continuous chunk seed: hot spot in chunk 1", `test/continuous_hot_spot.jl`). `align_smld` (`:fft`, `:entropy`, and the affine global shift) was also uncapped until 0.2.11, where a bright site in the reference put the result 4.2 μm off (`:fft`, `:entropy`) or stopped the affine fit; it is now capped (Core regression "align_smld: hot spot in reference", `test/align_hot_spot.jl`). Regression tests: CI "Hot spot in early datasets: CC-primary inter + :fft (registered)", "CC-primary inter: incumbent just past the radius vs captured CC" (includes raw vs capped `findshift`), "Overlap guard accepts a quantized CC (sub-bin shift, sparse)", "Overlap guard: zero-overlap tie goes to the CC", "findshift 3D: thin z stack"; extended "Registered driftcorrect: hot spot in early datasets" (< 30 nm) and "Unshared hot spot in the scored dataset".

**Why CC-primary — entropy blindness.** The merged-cloud entropy is a *global* cost: one dataset being offset is only ~1/N of the cloud, so a ~50 nm error in a single dataset moves the entropy by <1 part in 10⁶. Entropy-*only* inter alignment therefore has almost no gradient to align an individual dataset and can leave one badly misaligned; for the same reason the old `:iterative` loop could wander the inter parameters without lowering the cost (see Quality Tiers). Making CC the primary objective supplies the global signal entropy lacks, while the overlap arbiter keeps the entropy refine from regressing it. Note: on diffuse, low-contrast data CC is imprecise (no structure to lock onto), but the overlap arbiter caps the damage by not accepting a shift that significantly lowers consensus occupancy (the near-tie rule can pick a candidate that leads by less than the significance margin). **Continuous mode uses a different mechanism** — consecutive-chunk cross-correlation seeding (see Dataset Modes / Continuous Mode Internals), not the merged-cloud consensus (whose cloud is smeared across chunks by the drift itself).

### Quality Tiers

- `:fft`: Fast cross-correlation only (about 2 to 4 times faster than `:singlepass` since the exact derivatives; no drift within a dataset); ignores `dataset_mode`
- `:singlepass` (default): Single pass of intra then inter correction
- `:iterative`: Full intra↔inter refinement, one inter pass per iteration (registered: a CC-primary pass; continuous: in-place inter refine, no per-iteration re-chain). Convergence trips when the max change across **both** inter and intra parameters falls below `convergence_tol`. In **both** modes an entropy **cost-plateau** early exit also applies (relative improvement of the entropy's drift-dependent part < `_ENTROPY_REL_TOL`=1e-4; a pass that raises the entropy ends the loop, see "Entropy self term" (5)): a movement-only test can run to the iteration cap at ~0% gain whenever the cost sits in a near-flat basin — registered via merged-cloud entropy blindness (above), continuous because the CC-seeded singlepass already solves the alignment so the iterate loop only wobbles params below the entropy scale. (This previously mis-reported `converged=false` on flat-basin continuous runs that had in fact reached the entropy floor — fixed in 0.2.8 by extending the plateau exit to continuous mode.)

- `:joint`: one fit of all intra polynomials and inter shifts together (`_driftcorrect_joint!`, `joint.jl`), registered and continuous, 2D and 3D

### Joint Fit (`:joint`)

Maximizes over all coefficients `θ` (shift and polynomials × datasets × axes) the sum over localizations of `log(1 + sum of overlaps with the others)`, less a Cauchy pull on the polynomial coefficients. Each constant below was set by simulated movies with known drift and by recordings of which half the molecules were left out of the fit; change none without both.

- `_link_datasets`: start. Band-passed cross-correlations of all pairs of datasets, linked greedily; a link needs a peak `_CLEAR` = 2 times any other. Not clear: a group of its own, kept where measured.
- A dataset without a link is fitted by itself (`findintra!`) and linked again, and linking and climbing are repeated once if one still has none. The first links are looked up before any drift is taken off: about 1 μm of drift within a dataset (the first chunk of a movie whose stage settles by 2 μm) smeared it, and it stayed up to 2.2 μm off in 16 of 20 simulated movies, 4 of them without a warning. The two parts cure different movies; keep both. `_climb_again` keeps the higher result, for all or for single datasets: with 12 to 30 localizations a piece the fit of a piece by itself invents drift, chance then links it, and taking every such link doubled the pieces over 1 μm off (100 instead of 54 of 1680; now 37). A link counts wherever the dataset ends where the link put it, also when the value is the same: otherwise `_link_on_beads` moves right datasets onto beads that went dark early (3 of 40 movies, up to 108 nm).
- `_last_frames(...; begun = 0.05)`: only a precise localization that is on within the first twentieth of its dataset, or follows such a one at its place, is a bead. Without it, molecules among many poor localizations (each worth over ten usual ones) got the mean drift of the rest of their dataset, and the worst dataset ended 37 to 65 nm off instead of 0.5. The other tiers do not ask for it.
- `_climb`: L-BFGS on top of the weighted least-squares step of all coefficients (majorize-minimize: never lowers the value). The plain steps creep on dense data and ended up to 2 nm early.
- `_higher`: climbed with the pull from the start and without it at first, and the higher of the two taken, for all datasets or for single ones. With the pull alone one straight movie of 672 was held at zero drift (60 nm off); without it, datasets of a few dozen localizations take invented drift. Asking for a clear gain (10) before leaving the held drift lost more datasets of sparse fields (53 of 455, now 14) and improved nothing.
- `_with_wide_pull`, `_pull`: the size of the pull from the data. At a fixed 3 nm, drift of 30 nm in every dataset was shrunk (3.5 instead of 2.5 nm left).
- `_or_as_measured`: climbs from no correction too, with a Cauchy pull on the shifts of the size that is most likely, and takes the more likely result. Without it 40 localizations a dataset that hardly return ended 90 to 150 nm off in simulation, where no correction leaves 10. In 54 such movies it was never worse than none. A chunk tied to the one before it is not charged for its shift (`_size`): charged, whole movies stayed uncorrected.
- `_evidence` judges between results (`_mixed`), not `_height`: there a pair counts at most log 4 however few localizations could meet by chance, and jumps of 100 nm that the data showed were taken for none. The share `again` of a localization matters too: counting half of every match is right for molecules seen twice only. Not for `_link_on_beads`, which has a test of its own: judged by `_evidence`, 32 of 36 movies with joined beads went wrong. It needs joined blinks: a molecule seen in three frames in a row counts as three matches.
- `_likeliest_fit` chooses the length of the chunks: whole datasets, then 5000, 2000 and 1000 frames, taken where the corrected localizations get more likely (`_evidence`, no pulls) by `_EACH_COEFFICIENT` = 2.5 for every coefficient added. No length set by density alone was right: with 3000 localizations a chunk, 10 datasets of 20,000 frames and 400 localizations each, 300 nm apart, lost their links (337 nm left, whole 0.5), and a stage settling by 1 μm in 2000 of 10,000 frames kept 25 nm (chunks of 1000 frames 0.4). In simulation a settling stage gains 3 to 100 for each coefficient, ordinary drift 1.8 at most; a lower limit cuts data that whole datasets describe better. Up to 20 chunks every length is tried, since one length can lose a link by chance that the next shorter one finds. A length in which any dataset gets less likely (by 5%) is not taken: with all chunks in place every dataset gained at least 1% in 594 cases of simulation, with one off it had at most 89%; judged by the sum alone, full datasets outvoted one of 30 to 100 localizations, which ended up to 400 nm off. From 1000 localizations in 1000 frames on it starts at chunks of 3000 localizations, from 3000 on it takes 1000 frames without trying.
- `only_beads` (`_fit_drift`): a fit in chunks is given up for whole datasets only where a dataset with an unlinked chunk and another one hold two beads or more each. One precise localization that nothing follows passes for a bead in every third movie without beads; with one such and one poorly linked chunk, movies were fitted whole that chunks follow far better (21 nm left instead of 0.7).
- `Base.invokelatest` around `_driftcorrect_joint!` and `_value` keeps the compiler from looking into them before they run. Without it a function that hands qualities or keywords on for data of unknown type (`several` in `test/joint_fit.jl`) was compiled for 99 s and, once the choice of the length was in, for more than 9 minutes. A first call with everything known takes 23 s either way, so timing plain calls does not show it.
- `_link_to_sum!`: all datasets to the sum of those linked already, if every one is twice as clear as it has to be; else all pairs. Of 100 chunks the 4950 pairs took 44% of the time.
- `_MISFIT` = 5 nm is added to every localization, not to a bead that lasts its dataset. Without it the fit of sparse data climbs chance peaks: a higher value, with drift that is not there. A stronger pull does not help.
- A pair counts by the height of its normal distribution, so that a few joined beads (sub-nm precision) are not outvoted by the chance pairs of thousands of molecules; `_link_on_beads` places datasets that share only beads after a first climb, and the climb goes on from there without widening the distances.
- `_GAP`: the end of a chunk's drift is pulled to the start of the next (`tied`), in registered mode only within a dataset.
- Parts of the pair sum are fixed in number (`_near`), so the answer does not depend on the number of threads. `_near` draws partners by the golden ratio, always the same, so that the repeated climb settles.

### Dataset Modes

- `:registered` (default): Datasets are independent acquisitions with spatial overlap. Uses CC-primary inter alignment via `_cc_primary_inter!()` (CC seed → entropy refine → overlap arbiter).
- `:continuous`: One long acquisition split into chunks. Inter-chunk alignment **measures** each boundary shift by cross-correlating consecutive chunks (`_ccseed_inter_continuous!`), with polynomial endpoint-chaining kept only as a per-boundary fallback at a boundary with an empty chunk (no CC is attempted), where a completed CC overlaps clearly worse by more than 0.05 of the localizations, or where its shift exceeds the 5 μm component limit. A CC that throws stops the run. Consecutive chunks share structure (same FOV, adjacent in time), so CC is reliable. Unlike endpoint extrapolation it neither accumulates directional residual nor propagates a single bad-boundary blow-up down the chain (see Continuous Mode Internals).

**Chunking guidance for continuous mode**: With its own term in the cost, the intra fit makes as many localizations compact as it can; where the polynomial cannot follow the drift, it is right for part of a movie and far off for the rest (0.2.10 spread the error over the movie), so one long movie needs chunks, of at least about 500 localizations; `_slice_check` warns. Consider chunking when acquisitions exceed ~2500 frames, using `chunk_frames=2500` where the chunks then hold about 500 localizations or more. Shorter acquisitions can use a single polynomial with moderate degree. Each chunk's inter shift is measured against the previous (corrected) chunk by cross-correlation; a soft intra boundary prior keeps the per-chunk polynomials continuous across boundaries.
```julia
# Short acquisition (<2500 frames) - single polynomial
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous, degree=3)

# Long acquisition - chunk into ~2500 frame segments
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous, chunk_frames=2500)

# Multi-file data - datasets already separate, no explicit chunking needed
(smld_corrected, info) = driftcorrect(smld; dataset_mode=:continuous)
```

For trajectory plotting in continuous mode, use the default: the fitted drift per chunk, `inter + intra`, including the shift at each chunk boundary (`cumulative=true` joins the polynomial endpoints and leaves those shifts out). At frames without localizations it shows the extrapolated polynomial. Its frame axis is the acquisition's: each chunk spans its own frames (chunks can differ in length):
```julia
traj = drift_trajectory(info.model)
```

## Who calls this package, and what blocks a review

The callers are the lab's analysis pipeline (SMLMAnalysis: its optional drift step runs `driftcorrect` in
registered or continuous mode at any quality tier, and its channel-alignment step runs `align_smld`) and lab
members' own scripts, on localization data from real acquisitions. No input is hostile.

| A finding is | when |
|---|---|
| **Blocking** | on data such a caller would pass (an acquisition simulated with SMLMSim in settings like real ones, or data of the kind the lab records), the change gives a wrong correction, a result worse than the version in General, an error, or behavior other than its stated design; or, in docs, text that contradicts the code or tells a caller something wrong |
| **Dropped** | it needs an input built to defeat the method: points packed and moved by an exact multiple of a bin, a sample engineered against one threshold, a chunk with most of its frames or localizations deleted. Any algorithm fails on such inputs. It gets no new rule in the code and is not listed as a limitation; the docs carry no "known limitations" |
| **Dropped, test removed** | a test on such a built input turns red and the same failure does not appear on a realistic input: the pull request deletes the test and says why |

A pull request gets one review round: Codex and a Claude reviewer at the same time, on its diff. The session that
owns the pull request sorts the findings by the table and lists the dropped ones, with the reason, on its merge
page, not in the repository. Each blocking finding is fixed at its cause and checked with one yes-or-no question
(is finding N closed); a fix commit is not opened to a second free search. A real finding in code a fix of the same
round added means that fix was cut wrong: redo it at the cause rather than patch it. Core, QA and Long run on the
first head and on the merging head.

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
info.shifts[2]      # displacement at the centroid (tx, ty are the translation at the origin)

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
- `chunk_frames` / `n_chunks`: Chunking for continuous mode (registered mode ignores them with a warning)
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

`_align_seed` tries three CCs (raw counts, capped at 4, capped at 1) and takes the shift whose matches exceed chance most (`_chance`: log of the number of shifts of the field expected to match as many sites by chance, a Chernoff bound on a Poisson count; expected matches are the larger of the uniform number and the median 200 nm beside the shift). It is evaluated over all sites and over those seen more than `_SEEN_OVER` times (`_shared_sites`), and the smallest counts. Of shifts within 60 nm of the best one, `_apart` picks the one that brings the sites closest. `find_affine_shift_field` takes its global shift the same way, and that of the raw counts where chance explains the best one (turned channels match few sites, so there is no warning); affine tiles use uncapped Gaussian-rendered images.

Why all three: a cap makes a precise bead (4 nm, every frame, one to four bins) weigh no more than a molecule, so with caps of 4 and 1 alone, 2 to 20 shared beads among 1000 to 10,000 molecules of each channel's own were missed by 0.1 to 5 μm in most pairs, a third of them silently, where 0.2.10 (raw counts) was right; raw counts alone are captured by a bright spot of one channel. Why not compare the candidates by sites: chance brings more molecules together at some shift than the beads are. A count over all localizations also misled the entropy refine, which is why `_align_entropy!` fits only the localizations of the entry that decided (`seed.k`): with 1 to 3 beads 0.2.10 moved up to 0.4 μm away from a right seed. On 31 kinds of simulated pairs, 8 each, no shift over 100 nm off was silent. Core `test/align_few_sites.jl`.

`method=:entropy` now arbitrates the refine against its CC seed (Core test "align_smld entropy refine is arbitrated", `test/overlap_decision.jl`): before 0.2.11 an entropy refine could wander far from a CC seed within a few nm of the truth.

Note: `transform=:affine` is 2D only and ignores `method`; see the `align_smld` docstring for requirements. `info.transforms` stores a similarity approximation (`AffineTransform2D` with fields `θ`, `scale`, `tx`, `ty`); the exact affine correction is in `info.diagnostic`.

## Units

All distance units are in **micrometers (μm)**.

### Localizations a Fit Cannot Use

GaussMLE writes the uncertainty `Inf` for a fit that failed. One such localization makes the entropy `NaN` at every drift: before 0.2.11 the optimizer then returned zero drift with `converged = true`, or, with several datasets, the arbiter's `findfirst` returned `nothing` and the call stopped. Both `driftcorrect` methods and `align_smld` now fit on `_only(smld, _usable(smld))` (finite position, finite uncertainties above 0) and apply the correction to all localizations; `info.roi_indices` stays numbered as the input. Data without any usable uncertainty stop `driftcorrect` (not `:fft`), and `align_smld(method=:entropy)` returns the CC's shift for them. Core `test/failed_fits.jl`.

### SMLMData Compatibility and Emitter Types

Current compat: SMLMData 0.7. The package never constructs emitters: it copies them and sets fields (`x`, `y`, `z`, and `frame`/`dataset` when `chunk_smld` relabels chunks), so any mutable emitter type works, including GaussMLE's fit types (`Emitter2DFitSigma`, `Emitter2DFitGaussMLE`, ...), which carry extra fields and define no keyword constructor. Rebuilding emitters through SMLMData's keyword constructor made chunked continuous mode throw a `MethodError` on the fitter's own output (fixed in 0.2.11; test `chunk_emitter_type.jl`). `nDims` falls back to `hasfield(:z)` for types outside SMLMData.

### Continuous Mode Internals

For continuous mode (singlepass), inter-shifts are **CC-seeded per boundary** (`_ccseed_inter_continuous!`): cross-correlate consecutive intra-corrected chunks on histograms capped at 4 localizations per 20 nm bin, and keep the CC unless its overlap with the corrected previous chunk is more than 0.05 of the current chunk's localizations below the endpoint candidate's overlap (`_overlap_score` within `_CC_VERIFY_RADIUS`); then entropy-refine regularized by boundary-gap estimates (`_estimate_continuous_lambda`). An empty chunk is skipped, and the next chunk is cross-correlated against the last chunk that has localizations. Endpoint-chaining (`endpoint_drift()` − `startpoint_drift()`) survives only as the per-boundary fallback at a boundary with an empty chunk (no CC is attempted), where a completed CC overlaps clearly worse by more than 0.05 of the localizations, or where its shift exceeds the 5 μm component limit. A CC that throws stops the run. Because CC *measures* each boundary, it avoids endpoint extrapolation's two failure modes: slow directional accumulation, and a single bad boundary (a degree-d polynomial blowing up at t=±1) propagated down the cumulative chain. The `:iterative` continuous path is separate (soft intra boundary priors + no per-iteration re-chain, `b463bd1`) and is left on its own machinery. Key functions: `endpoint_drift()`, `startpoint_drift()`, `evaluate_drift()` in `legendre.jl`.

## Key Dependencies

- **SMLMData.jl**: SMLD, Emitter types (compat: 0.7)
- **NearestNeighbors.jl**: KDTree for efficient spatial queries
- **Optim.jl**: BFGS with exact derivatives for all entropy fits
- **LegendrePolynomials.jl**: Orthogonal polynomial basis (`Pl`)
- **SMLMSim.jl**: Test data generation (a test dependency only, in test/Project.toml)
