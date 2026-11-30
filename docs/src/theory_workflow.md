```@meta
CurrentModule = SMLMDriftCorrection
```

# Theory and Workflow

## Background

Sample drift is a fundamental challenge in single molecule localization microscopy (SMLM). During acquisition, thermal fluctuations, mechanical settling, and other perturbations cause the sample to move relative to the optical system. Because super-resolution images are constructed from thousands of individual localizations accumulated over minutes to hours, even nanometer-scale drift degrades the final resolution.

This package implements a **fiducial-free** drift correction algorithm -- no reference markers are needed. Instead, the algorithm exploits the statistical redundancy inherent in SMLM data: the same fluorophores blink multiple times across different frames, creating repeated observations of fixed structures. By finding the drift trajectory that produces the tightest spatial clustering of these repeated observations, the drift can be estimated and corrected.

## Drift Model

### Algorithmic Framework

This package is based on [Wester et al. (2021)](https://doi.org/10.1038/s41598-021-02850-7), which introduced a two-phase parametric approach to fiducial-free drift correction:

1. **Intra-dataset correction**: Drift within each acquisition segment is modeled as a polynomial function of frame number (a proxy for time), with no constant term since global offsets are handled separately.

2. **Inter-dataset correction**: Constant lateral shifts between datasets account for registration errors or repositioning between acquisition segments.

This decomposition separates two physically distinct drift sources: continuous thermal/mechanical drift during acquisition (intra) and discrete repositioning errors between acquisitions (inter).

The current implementation makes two key updates to the original Wester et al. algorithm:

### Update 1: Entropy Cost Function

Wester et al. used a **saturated nearest-neighbor distance** cost function:

```math
C(\theta) = \sum_{i=1}^{N} \min(d_i, \ell)
```

where ``d_i`` is the nearest-neighbor distance for localization ``i`` after drift correction and ``\ell`` is a saturation threshold. The saturation prevents distant pairs (from different emitters) from dominating the cost. While effective, this cost function does not account for the varying localization precisions (``\sigma``) of individual localizations.

We adopted the **entropy minimization** cost function of [Cnossen et al. (2021)](https://doi.org/10.1364/OE.426620), which models the SMLM reconstruction as a Gaussian mixture:

```math
p(\mathbf{r}) = \frac{1}{N} \sum_{i=1}^{N} \mathcal{N}(\mathbf{r};\, \boldsymbol{\mu}_i - \mathbf{d}(t_i),\, \boldsymbol{\Sigma}_i)
```

where ``\boldsymbol{\mu}_i`` is the measured position, ``\boldsymbol{\Sigma}_i`` is the diagonal covariance from localization uncertainty, and ``\mathbf{d}(t_i)`` is the drift at frame ``t_i``.

Since the entropy of a Gaussian mixture has no closed form, we use the **variational upper bound** of Cnossen et al., with its sum cut to each localization's nearest neighbors:

```math
H_{\text{ub}}(\mathbf{D}) = \frac{1}{N}\sum_i H_i - \frac{1}{N}\sum_i \log\!\Bigl(\frac{1}{N}\Bigl[1 + \sum_{j \in \mathcal{N}_k(i)} e^{-D_{\text{KL}}(p_i \| p_j)}\Bigr]\Bigr)
```

where ``H_i = \frac{K}{2}\log(2\pi e) + \sum_{k=1}^{K} \log\sigma_{i,k}`` is the entropy of localization ``i``'s Gaussian in ``K`` dimensions, ``\mathcal{N}_k(i)`` is the set of the ``k`` nearest other localizations of localization ``i`` (see below), and the 1 is localization ``i``'s own term, ``e^{-D_{\text{KL}}(p_i \| p_i)} = e^0``. The bound of Cnossen et al. sums over all ``N`` components with weight ``1/N``, ``j = i`` included. Cutting the sum to the ``k`` nearest leaves out positive terms, so ``H_{\text{ub}}`` stays an upper bound on the mixture's entropy, and the terms left out are negligible when ``k`` reaches past each localization's partners. The intra fit minimizes the same neighbor term normalized by ``k + 1`` in place of ``N``, with the ``H_i`` summed rather than averaged; both differences are constants that do not depend on the drift, so they change no fit. The own term keeps each localization's contribution bounded: for a localization with no partner nearby the bracket is about 1, and the localization adds a constant to the cost, whatever the drift and however far its nearest unrelated neighbor is. Without it (as in versions before 0.2.11) such a localization contributed ``-D_{\text{KL}}`` to that neighbor, which grows with the squared distance without limit, and on sparse data where most molecules are localized in a single burst those terms decided the intra fit.

Bounding each term also removes the long-range pull that reached a partner a large drift had spread apart, so the per-dataset intra fit has two candidates from its starting model: the fit at the measured ``\sigma``, and a **coarse-to-fine** fit, first with each localization's ``\sigma`` widened in quadrature by 160, 80 and 40 nm, each fit starting from the last, then at the measured ``\sigma``. At a widened ``\sigma`` partners spread apart by a large drift still overlap and pull the drift toward them, but different nearby sites that are active at different times can also merge into a drift that is not there. The candidate with the lower cost above, with neighbors found at each candidate, is kept. In continuous `:iterative` runs the intra fit also carries a Gaussian prior on the gaps between neighboring chunks' polynomial endpoints, weighted against the cost as a log-posterior (the data term counts each of the ``N`` localizations once).

`info.entropy` and `info.history` report ``H_{\text{ub}}`` per localization, in nats, and the `:iterative` stopping test uses it (before 0.2.11 the reported value left out the own term and added, in place of the mean of the ``H_i``, a sum over the localizations of half of each one's log-determinant term plus a constant, so it grew with ``N`` and was not the bound). The fit costs carry that older sum as their first term: it does not depend on the drift, so it changes no fit. The entropy refine of the shift between datasets (also used by `align_smld` with `method=:entropy`) keeps the neighbor sum without the own term, normalized by ``k``. It starts at a cross-correlation seed quantized to a 50 nm bin, and the unbounded pull is what reaches a partner across that bin: with the own term, a 20 nm shift between datasets of 2 nm precision was left at the seed. The seed and an overlap check guard the refine against the pull of unrelated neighbors. In continuous mode the refine of each chunk's shift carries a Gaussian penalty, ``\lambda \lVert \text{shift} - \text{target} \rVert^2`` on the cost with ``\lambda = 1/\sigma^2`` from the gaps between neighboring chunks' polynomial ends, toward the shift measured by cross-correlation (in later `:iterative` passes, toward the previous shift). Each ``H_i`` depends only on localization uncertainties and is constant during optimization. The second term depends on pairwise KL divergences between Gaussian localizations:

```math
D_{\text{KL}}(i, j) = \frac{1}{2}\sum_{k=1}^{K} \left[\log\frac{\sigma_{j,k}^2}{\sigma_{i,k}^2} + \frac{\sigma_{i,k}^2}{\sigma_{j,k}^2} + \frac{(\mu_{i,k} - \mu_{j,k})^2}{\sigma_{j,k}^2} - 1\right]
```

The drift parameters enter through the corrected positions ``\mu_{i,k}``. When drift is correctly removed, localizations from the same emitter cluster tightly, the KL divergences shrink, and the entropy decreases.

For computational efficiency, the pairwise sum is truncated to the **k nearest neighbors** of each localization (default ``k = 100``), computed via KDTree. The neighbors are held fixed during each optimizer run and found again between runs: at the start of each fit and stage, and when the drift estimate has changed by more than 100 nm, avoiding ``O(N \log N)`` rebuilds on every optimizer iteration.

### Update 2: Legendre Polynomial Basis

Wester et al. used standard monomials (``f, f^2, \ldots``) for the drift polynomial. We use **Legendre polynomials** (``P_1(t), P_2(t), \ldots``) evaluated on normalized time ``t \in [-1, 1]``:

```math
t = \frac{2(f - 1)}{n_{\text{frames}} - 1} - 1
```

where ``n_{\text{frames}}`` is the dataset's frame count. A chunked continuous run gives each chunk its own: chunks hold equal numbers of frames except the last of each acquisition, which also takes the remainder, so each chunk's first and last frames map to ``-1`` and ``+1`` (a one-frame chunk maps to 0) and the drift at a chunk's end is evaluated at its last frame.

The orthogonality of the Legendre basis provides better optimization conditioning, especially for higher polynomial degrees. Each coefficient captures independent variation, preventing the numerical ill-conditioning that arises with standard polynomial bases at high degree.

As in Wester et al., the constant term (``P_0``) is excluded from the intra-dataset model. Global offsets are handled by the inter-dataset shifts.

## Dataset Modes

The package supports three acquisition scenarios through the `dataset_mode` parameter and chunking options. `dataset_mode` selects the inter-dataset algorithm: registered mode uses CC-primary alignment against the consensus, while continuous mode uses consecutive-chunk CC. `quality=:fft` ignores `dataset_mode` and uses registered-style CC passes. Continuation, `driftcorrect(smld, info)`, reuses the original run's `dataset_mode` and chunking.

A failed CC stops the run. A cross-correlation that fails in the FFT logs an `@error` line and rethrows its original error. An input the cross-correlation refuses throws its own error without an `@error` line. No quality tier continues without it. CC is the primary inter-dataset objective in registered mode and the boundary measurement in continuous mode. Entropy is about ``1/N`` blind to one dataset's offset, so without CC a dataset can end up microns off with `converged=true` and no other sign. A failure on valid input indicates a broken FFT environment or a bug. The same error behavior applies to `align_smld`, including `transform=:affine`. Interrupts propagate without an error log.

### Continuous (Single Polynomial)

For short acquisitions (fewer than ~4000 frames), drift is modeled as a single polynomial over the entire dataset:

```julia
config = DriftConfig(dataset_mode=:continuous, degree=3)
(smld_corrected, info) = driftcorrect(smld, config)
```

This fits one ``n``-th order Legendre polynomial per spatial dimension to capture the smooth, continuous drift trajectory. Best when the drift is well-described by a low-order polynomial over the full acquisition.

### Continuous (Piecewise Chunked)

For long acquisitions, a single polynomial may not capture complex drift patterns or may become numerically unstable at high degree. The data is arbitrarily split into temporal chunks, each fit with its own polynomial:

```julia
config = DriftConfig(dataset_mode=:continuous, chunk_frames=4000)
(smld_corrected, info) = driftcorrect(smld, config)
```

Each chunk is treated as a separate "dataset" internally. The inter-chunk shift at each boundary is **measured by cross-correlating consecutive chunks** rather than extrapolated from polynomial endpoints -- consecutive chunks image the same structure (same field of view, adjacent in time), so cross-correlation locks on reliably. As in registered mode, the histograms are capped at 4 localizations per bin to limit how much any heavily populated bin counts, so a single bright spot no longer captures the peak (an aggregate spread over many bins still can). The endpoint-chained prediction (``\text{inter}[n] = \text{inter}[n-1] + \text{endpoint}(n-1) - \text{startpoint}(n)``) is kept as a per-boundary fallback at a boundary with an empty chunk (no CC is attempted), or where its step exceeds the 5 μm component limit. Otherwise the CC is taken where it agrees with the endpoint prediction within 30 nm, or where it overlaps the previous chunk at significantly more sites than the endpoint prediction does and than a cross-correlation reaches by chance (measured against a copy of the previous chunk whose sites each move by a random step of 0.3 to 1 μm, which keeps its density and destroys its structure). Where the cross-correlation and the endpoint prediction agree within 30 nm, the one that overlaps the previous chunk more closely on the scale of the localization precision is kept. A chunk whose placement is not tied to chunk 1 by such measurements (no measurement, or one against a previous chunk that is itself not tied) is cross-correlated once more against all chunks that are, under the same tests, so a misplaced chunk does not carry later chunks with it; after the last chunk, chunks still not tied are tried again with the later chunks included, and the chunks placed relative to one that moves move with it. All cross-correlation shifts are resolved below the histogram bin, as the precision-weighted mode of the displacements between the two sets of localizations near the cross-correlation peak. A chunk whose placement no overlap ties to chunk 1 is named in a warning and placed by the drift of the tied chunks around it: between two, interpolated linearly in time; after the last, held. After the entropy refine, a chunk whose starting shift overlaps all earlier chunks at significantly more sites than its refined shift, or significantly more closely on the scale of the localization precision, keeps the starting shift. A cross-correlation that throws stops the run. The result is entropy-refined with regularization from boundary-gap estimates. Measuring each boundary independently avoids the two failure modes of endpoint extrapolation: slow directional residual accumulation across many seams, and a single mis-fit boundary (a polynomial extrapolating poorly at ``t = \pm 1``) propagating downstream through the cumulative chain. This piecewise approach provides the flexibility of high-order modeling without requiring a single high-degree polynomial over the full acquisition.

### Registered

For instruments that periodically register the sample to a reference position between acquisition segments -- such as the Sequential Super-resolution Microscope (SeqSRM) described in [Schodt et al. (2023)](https://doi.org/10.1364/BOE.477501) -- the datasets are independent acquisitions with bounded drift:

```julia
config = DriftConfig(dataset_mode=:registered)
(smld_corrected, info) = driftcorrect(smld, config)
```

Between acquisition segments, the microscope acquires a brightfield z-stack, computes 3D cross-correlation against a reference, and iteratively moves the stage to realign the sample. This bounds the inter-dataset drift to the registration precision (typically 5-10 nm lateral). However, residual registration errors and intra-segment drift still require computational correction.

In registered mode, datasets are spatially overlapping images of the same field of view. The inter-dataset alignment is **CC-primary**. For each dataset being aligned, a cross-correlation against the corrected consensus of all *other* datasets gives a shift estimate (the **seed**). Histograms are capped at 4 localizations per 50 nm bin to limit how much any heavily populated bin counts, so a single bright spot no longer captures the peak (an aggregate spread over many bins still can). The seed is the cross-correlation shift unless the current shift overlaps strictly better. It is then **refined** by minimizing the merged-cloud entropy of that dataset combined with the consensus, incorporating localization uncertainties ``\sigma`` for sub-bin precision.

An **overlap arbiter** chooses among {refined, cross-correlation, current}. The largest *occupancy* picks the basin: localizations within 30 nm of a consensus localization count as inliers, and so do the localizations of the same dataset within 30 nm of an inlier, so a covered site counts whole even where unmatched localizations lie near it; each is weighted by inverse local density so a compact site localized many times counts about once. The cross-correlation shift is resolved below its histogram bin, as the precision-weighted mode of the displacements between the two sets of localizations near the peak. Occupancy ties prefer refined, then cross-correlation, then current. Among candidates within 30 nm of that winner that it does not lead significantly in occupied sites, the lowest merged-cloud entropy cost wins. Equal costs prefer current, then refined, then cross-correlation **among those eligible candidates**. Cross-correlation supplies the global signal because merged-cloud entropy alone is only about ``1/N`` sensitive to a single dataset's offset (here ``N`` is the number of datasets). The arbiter provides a backstop against a captured CC peak or a refinement into a wrong basin; the near-tie rule can accept a small occupancy decrease.

With **two datasets**, only the second is aligned, against the first; the first is held fixed. With **three or more**, every dataset including the reference is aligned against the others. In the small-offset regime, each dataset's refine measures its offset from the mean of the others, which move in the same pass, so a simultaneous update overcounts the relative correction by ``N/(N-1)``. A move within 30 nm of the incumbent is therefore damped by ``(N-1)/N`` to remove that overcount; larger moves into another basin are applied in full. Here ``N`` and the two-versus-three rule count only datasets that have localizations; an empty dataset is skipped. The result is then re-anchored to keep the reference shift at zero, preserving the global frame. This damping applies to the registered CC-primary passes; the cold start, `:fft`, and continuous mode use their own update rules.

No tier, `:fft` included, applies a cross-correlation shift with a component over 5 μm. Registered `:singlepass` and `:iterative`, and `:fft` regardless of `dataset_mode`, warn once per dataset per call when a dropped CC overlaps clearly better than the shift the dataset ends with, indicating a likely collection failure (the stage moved between acquisitions); the warning leaves the kept shift unchanged. Continuous `:singlepass` and `:iterative` drop such a boundary CC; where the chunk is then left without a measured placement, the continuous warning names it, as a possible stage move when the refused CC overlapped beyond chance.

## Quality Tiers

The package provides three quality tiers that trade speed for accuracy. All three share the same drift model (Legendre polynomials + inter-shifts); they differ in how the model parameters are estimated.

!!! tip "Multi-threading"
    Intra-dataset correction is parallelized with `Threads.@threads` (each dataset is independent). Registered inter-dataset alignment is also threaded (each dataset's CC seed and entropy refine run against a precomputed snapshot of corrected coordinates). Continuous CC seeding walks the chunks sequentially; its entropy refine is threaded against chunk 1, then sequential against earlier chunks. Start Julia with multiple threads for best performance:
    ```
    julia -t auto        # use all available cores
    julia -t 8           # use 8 threads
    ```

### FFT (`:fft`)

The fastest tier. Uses **cross-correlation** of histogram images to estimate inter-dataset shifts. No intra-dataset polynomial fitting is performed.

**Procedure:**
1. Build 2D (or 3D) histogram images from each dataset's localizations
2. **Pass 1**: Compute cross-correlation of each dataset against dataset 1 via FFT; extract shift from the correlation peak with sub-pixel Gaussian refinement
3. **Pass 2**: Refine each dataset's shift against a merged histogram of all other (shifted) datasets
4. **Pass 3**: Detect outlier shifts (more than `median + 5*max(MAD, 100 nm)`, with at least 4 datasets) and re-align them against dataset 1 using a Gaussian-damped cross-correlation prior

Every CC shift, in all three passes, is computed on bin-count-capped histograms. Subject to the 5 μm component limit, it replaces the current shift unless the current shift has strictly higher occupancy near the reference (ties go to the CC). A CC with a component over 5 μm is not applied; when a dropped CC overlaps clearly better than the shift the dataset ends with, `:fft` warns once per dataset per call of a likely collection failure (the stage moved between acquisitions). `:fft` ignores `dataset_mode`: `:fft` with `:continuous` runs the same registered-style passes against dataset 1 and the merged others.

Best for: quick previews, very large datasets, or as initialization for entropy-based methods.

### Singlepass (`:singlepass`)

The default tier. Performs one pass of entropy-based intra-dataset correction followed by inter-dataset alignment.

**Procedure:**
1. **Intra-dataset correction** (threaded across datasets):
   - Start the polynomial coefficients at zero, or at a warm-start model's
   - Minimize entropy upper bound using Nelder-Mead optimization (10,000 iteration limit)
   - Adaptive KDTree rebuilding avoids unnecessary recomputation
2. **Inter-dataset alignment** -- mode-specific:
   - **Registered**: CC-primary, as described under Dataset Modes: a CC cold start against dataset 1 followed by two passes of CC seeding, BFGS entropy refinement, and overlap arbitration against the corrected consensus. With two datasets only the second is aligned; with three or more, all datasets including the reference are aligned, with small moves damped as described above.
   - **Continuous**: CC-seeded per boundary. An empty chunk is skipped, and the next chunk is cross-correlated against the last chunk that has localizations. The boundary cross-correlations walk the chunks **sequentially** (each placement builds on the previous chunk's), falling back to endpoint-chaining at a boundary with an empty chunk (no CC is attempted), where the CC neither agrees with the endpoint prediction nor overlaps the previous chunk significantly better than it and than chance, or where its step exceeds the 5 μm component limit (see Dataset Modes). A CC that throws stops the run. The entropy refine that follows (with boundary-gap regularization) is threaded against chunk 1, then sequential against earlier chunks.
3. Apply corrections to produce the final SMLD

### Iterative (`:iterative`)

The most accurate tier. Iterates between intra and inter correction until convergence.

**Procedure:**
1. Run the full singlepass procedure as initialization (this establishes the CC-seeded inter shifts -- continuous benefits from the CC seed here too)
2. **Iterate until convergence** (default: 10 iterations per attempt, tolerance 1 nm):
   a. Re-run intra-dataset correction with inter-shifts applied (shifted coordinates), threaded across datasets
   b. Re-run inter-dataset alignment over a corrected snapshot -- registered: one CC-primary pass; continuous: refine the inter shifts in place (the boundary cross-correlation is *not* re-chained every iteration, which would otherwise overwrite the refined shifts and stall convergence)
   c. Check convergence: the maximum change across **both** inter-shift and intra-drift components (the latter sampled at frame start/mid/end) falls below `convergence_tol`. In **both** modes an additional early exit fires when the merged-cloud entropy cost plateaus -- the entropy is nearly flat with respect to the inter shifts there, so a movement-only test could otherwise run to the iteration cap at ~0% gain. The plateau is a relative improvement below 1e-4 of the entropy's drift-dependent part, the averaged neighbor term (between 0 and ``\log(k+1)``); before 0.2.11 the reported entropy carried a sum of a ``\sigma``-only term over the localizations, which dominated it, and measured against it every pass looked like a plateau, so the loop stopped after its second pass. A pass that raises the entropy ends the loop. In continuous mode it is undone, and the model before it is returned; in registered mode its shifts between datasets stand (the overlap check chose them), and its intra models are kept only if they lower the entropy at those shifts.
   d. Each attempt runs at most `max_iterations` iterations; a run that has not converged is retried from its current model up to 3 times, so `info.iterations` can exceed `max_iterations`.
3. Track entropy history for diagnostics (`info.history`: the entropy after the singlepass start and after each kept iteration; empty for `:fft` and `:singlepass`)

The iteration resolves the coupling between intra and inter corrections: the optimal polynomial depends on the inter-shifts, and vice versa. For data with significant inter-dataset drift, iterative mode can improve accuracy substantially over singlepass.

## Known limits

- A reference dataset made mostly of structure the other dataset lacks can prefer a wrong basin in registered mode.
- Data too sparse to align: the cross-correlation can find a clear offset over 5 μm, which is refused as a likely collection failure; the intra polynomials and the entropy refine can then leave a dataset more than 5 μm off, with almost no co-localization. Treat such datasets as failed (SMLMAnalysis flags them): no shift can be measured from them.
- Intra capture range: the intra fit starts near zero and finds a drift only inside a capture range; past it, most of the drift is left and the run still reports `converged=true`. With the coarse-to-fine stages (see the entropy bound above) the range is near 300 nm RMSD on a dense simulated fixture: drifts of 231-292 nm are captured and 396 nm is not. A long acquisition left unchunked can drift past the capture range; chunk it.
- Extrapolation into unobserved time: each chunk's (or dataset's) polynomial is fitted where it has localizations and extrapolated elsewhere, and across a long gap the extrapolated drift can be hundreds of nm to microns off. It shows in the trajectory. In continuous mode a chunk whose placement no measurement supports is placed by the drift of the measured chunks around it, interpolated linearly in time (or held after the last of them), which is as accurate as the drift is linear across the gap.
- Abrupt stage jumps: the fit is smooth within each chunk and follows only part of an abrupt jump inside a chunk, leaving nearby localizations off by up to the rest. A jump on a chunk boundary is measured by the chunk cross-correlation and kept by `:iterative`.
- Periodic structure (hand-built only): on a lattice sampled one period apart across consecutive chunks, with bins filled past the cap, the capped chunk CC prefers the neighboring period. The raw CC finds the right period only because of one bright site.
- Sparse chunks: a boundary between chunks too sparse to share sites beyond chance cannot be measured. A warning names the chunk, and it is placed by the drift of the measured chunks around it; where no later chunk is measured, the drift is held from the last measured one. Use longer chunks on sparse data.

## References

- Cnossen J, Cui TJ, Joo C, Smith C. "Drift correction in localization microscopy using entropy minimization." *Optics Express* 29(18):27961-27974, 2021. [DOI: 10.1364/OE.426620](https://doi.org/10.1364/OE.426620)

- Wester MJ, Schodt DJ, Mazloom-Farsibaf H, Fazel M, Pallikkuth S, Lidke KA. "Robust, fiducial-free drift correction for super-resolution imaging." *Scientific Reports* 11:23672, 2021. [DOI: 10.1038/s41598-021-02850-7](https://doi.org/10.1038/s41598-021-02850-7)

- Schodt DJ, Farzam F, Liu S, Lidke KA. "Automated multi-target super-resolution microscopy with trust regions." *Biomedical Optics Express* 14(1):429-440, 2023. [DOI: 10.1364/BOE.477501](https://doi.org/10.1364/BOE.477501)
