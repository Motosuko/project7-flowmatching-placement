# Standard-cell placement with conditional flow matching

**Project 7 | Implementation and experimental analysis**

Can a model trained on small synthetic grids improve legal placements on million-object circuits? We trained four velocity fields on CPU, applied them to compressed circuit graphs, and expanded the predictions into full Bookshelf placements. Every method used the same row legalizer. The comparison measures how much the learned starting arrangement survives that conversion.

### Main findings

All 40 layouts passed the official legality check. Across eight ISPD 2005 circuits, Medium / Hybrid reduced half-perimeter wirelength (HPWL) by **28.25%** relative to random initialization. After the density penalty, the reduction was **19.00%**. Both figures use the geometric mean of within-circuit ratios.

| Training variant | Raw change | Adjusted change | Raw wins vs. random |
| --- | ---: | ---: | ---: |
| Small / Pure | -26.92% | -16.67% | 8 of 8 |
| Small / Hybrid | -25.51% | -18.11% | 8 of 8 |
| GAT-only / Hybrid | -18.38% | -12.98% | 8 of 8 |
| Medium / Hybrid | -28.25% | -19.00% | 8 of 8 |

Every model also beat random on the adjusted metric on every circuit. The best model depended on the circuit. Medium / Hybrid won four adjusted comparisons, Small / Hybrid won three, and the local-only model won one.

### What the experiment establishes

The random control already benefits from connectivity-based clustering and a deterministic legalizer. The measured gain therefore describes the additional value of learned cluster coordinates in this pipeline. A separate synthetic diagnostic measures proximity to a known optimum or a constructive bound. Neither experiment establishes parity with optimized industrial placers.

The analysis covers a single seed and two Colab CPU sessions. The second session supplied all five bigblue3 layouts. The comparisons preserve that pairing throughout. [Official scores](../results/colab/summary.csv) and [paired results](../results/placement_scores.csv).

---

## Synthetic supervision and the transfer problem

### A reference placement with a proof

Each example starts on a rectangular lattice whose width and height are independently sampled from 9 through 14. The generator draws a vacancy probability between 5% and 25%, removes sites independently, and connects occupied horizontal and vertical neighbors. It drops approximately 12% of these edges. A random permutation of node IDs prevents the model from reading the original row order.

The generator samples an anchor probability between 10% and 25%, then forces at least one fixed and one movable node. Every retained edge joins two distinct unit cells one grid step apart. Any legal assignment to distinct lattice sites costs at least one Manhattan unit per edge. The generating placement attains this lower bound simultaneously on all edges, so its Pure HPWL is optimal.

### What changes in Hybrid

For the paired graph, the generator keeps the same sites, anchors and short edges. It samples extra two-pin connections, removes duplicates, and keeps pairs separated by at least three Manhattan steps. It adds up to one extra edge per four local edges. The original coordinates remain feasible, so their HPWL gives an upper bound on the Hybrid optimum. Long edges can make a different arrangement preferable.

| Graph population | Objects | Mean pins per net | Nets above two pins |
| --- | ---: | ---: | ---: |
| Pure train + validation | 16,099 total | 2.00 | 0% |
| Hybrid train + validation | 16,099 total | 2.00 | 0% |
| adaptec1 | 211,447 | 4.27 | 46.44% |
| bigblue3 | 1,096,812 | 3.41 | 26.39% |
| bigblue4 | 2,177,353 | 3.99 | 30.47% |

### Why transfer is difficult

Across 128 training and 16 validation graphs, Hybrid increases the net count from 21,971 to 27,415 while holding the underlying layouts fixed. It changes connection length but leaves every net at degree two. On bigblue4 the largest net has 20,766 pins. Real designs also introduce unequal cell areas, obstacles and multi-row objects. Coarsening addresses graph size while leaving these distribution differences visible to the model.

[Generator](../src/data/gen_synth.py) and [statistics for all eight circuits](../results/netlist_shift.csv).

---

## Learning a conditional velocity field

### Coordinates, paths and the loss

Represent a graph by its incidence structure, geometry features and fixed locations. Normalize each coordinate axis to [-1, 1]. Let M be the movable nodes, X1 the reference positions and X0 independent uniform coordinates for movable nodes. Copy the fixed coordinates into both endpoints. Draw one time t uniformly in [0, 1] for the graph.

```text
Xt = (1 - t) X0 + t X1
U  = X1 - X0
L  = E [ sum over i in M of ||v_i(Xt, t, G) - U_i||^2 / (2 |M|) ]
```

Here v is the learned field and G is the conditioning graph. The factor of two averages over the two coordinate components. The expectation covers graphs, random starts and times. Training evaluates the field at one interpolated state per update. This avoids unrolling the inference trajectory during backpropagation. The network learns a conditional average of target velocities when several paths are consistent with the same observation.

### How the graph conditions motion

Each node contributes five geometry and status features, two current coordinates and eight sinusoidal spatial features. A linear projection maps these 15 values to the model width. Four sine/cosine pairs encode time. A small network converts them into a channel-wise scale and shift, so the same weights can predict different motions early and late in the path.

Each of two residual blocks uses four local attention heads. It averages projected node values over each hyperedge, then scores the incident nets of each node. A log weight biases the scores before the node-wise softmax. The resulting weighted message updates that node. This incidence computation avoids expanding every multi-pin net into a clique.

With global attention enabled, each block also applies four-head self-attention across all coarse nodes. A node can then use distant anchors in one block, even if they share no incident net. GAT-only removes these dense attention updates. A normalized output network predicts two velocity components per node.

### Sampling

Start from the same seeded distribution as the control. At step k, add the predicted velocity at t = k/12 divided by 12. Restore every fixed coordinate after each step and clip the final movable coordinates to the normalized box. All reported runs use zero gradient guidance. Legal row occupancy is enforced downstream.

[Velocity field and sampler](../src/models/flow_matching.py) and [flow matching background](https://arxiv.org/abs/2210.02747).

---

## Scaling inference to real circuits

### From Bookshelf objects to a bounded graph

The parser reads object sizes, row geometry, pin connectivity and placement records. Movable coordinates are excluded from the grouping decision. Standard cells and taller movable objects are processed separately. For ordering, nets with at most 32 pins contribute sparse star connections. Reverse Cuthill-McKee ordering places graph neighbors near one another in a one-dimensional sequence. Cutting that sequence by cumulative area gives roughly balanced groups.

The targets are 128 standard-cell groups and up to 128 movable macro groups. The largest 32 fixed macros can remain individual anchors. Other fixed objects share bins on an 8 by 8 grid, represented by area-weighted centers with a minimum weight of one. The five input features encode two normalized side estimates from the square root of group area, area fraction, mobility and macro status.

### Which connectivity survives

Map each net to the set of groups it touches. Drop nets confined to one group, merge identical sets by summing weights, retain at most the 4,096 strongest sets and compress their weights with log(1 + weight). The degree cutoff applies to the ordering graph. The coarse hyperedge pass starts from the original netlist.

The eight inference graphs contained 188 to 315 nodes. For example, bigblue4 shrank from 2,177,353 objects to 224 nodes. Global attention therefore operates on a small matrix. This compression discards intra-group wiring and detailed pin geometry. The final scorer still evaluates every original net.

![Five snapshots of coarse placement](../results/figures/placement_evolution.png)

*Figure 1. Small / Hybrid on adaptec1. The five snapshots span the twelve Euler updates. Points represent groups, so apparent clearance between points cannot establish cell-level legality.*

[Graph construction](../src/bookshelf/cluster.py) and [actual graph sizes](../results/colab/summary.csv).

---

## Turning predictions into legal layouts

### Expansion and placement constraints

Map each predicted center back to physical coordinates independently along both axes. For a group of total movable area A, add a seeded uniform offset between minus and plus half the square root of A along each axis. Subtract half the individual cell dimensions to obtain its lower-left corner and clip the proposal to the layout boundary. This inexpensive expansion spreads cells with identical group predictions. It leaves possible overlaps for the row legalizer.

The legalizer subtracts fixed rectangles from all intersected rows. It places movable multi-row objects in descending area order, searching outward from the proposed row for an aligned span common to every covered row. Once placed, each object consumes that interval on every row it occupies.

For single-row cells, the legalizer reserves space for wider cells first. It chooses a nearby row with sufficient contiguous capacity and a segment close to the proposed horizontal coordinate. Within each segment it packs right to left in target order. The upper and lower bounds on each site leave room for the remaining cells. This stage can shift a proposal substantially, especially near fixed obstacles.

![Density before and after legalization](../results/figures/placement_density.png)

*Figure 2. The adaptec1 diagnostic bins movable area by cell center on a 64 by 64 grid. It shows how legalization redistributes area. The official density score uses its own evaluator.*

### A controlled baseline

Random draws coarse coordinates with the same seed, locks the same anchors and goes straight to expansion. All five methods use identical grouping, jitter rules and CPU legalization. No analytical global placement or detailed-placement refinement follows the sampler. The comparison includes any interaction between the predicted geometry and the legalizer.

[Expansion](../src/uncluster/expand.py), [row legalization](../src/eval/legalize.py) and [figure construction](../src/eval/visualize.py).

---

## Training budget and model selection

Each corpus has 128 training graphs and 16 validation graphs. Each variant receives 300 single-graph updates with seed 7. AdamW starts at 0.0003 with weight decay 0.0001. The learning rate follows a cosine schedule toward 5% of its initial value. Gradients are clipped to a norm of one. CPU training uses single precision.

Validation reuses a fixed stream of random positions and times. The trainer records the initial loss, evaluates every 50 steps and retains the lowest validation loss. The best recorded step was 300 for all four variants. This selection uses synthetic validation data throughout.

| Variant | Width | Global attention | Initial loss | Best loss |
| --- | ---: | --- | ---: | ---: |
| Small / Pure | 64 | Yes | 0.6681 | 0.3303 |
| Small / Hybrid | 64 | Yes | 0.6671 | 0.3763 |
| GAT-only / Hybrid | 64 | No | 0.7512 | 0.4319 |
| Medium / Hybrid | 128 | Yes | 0.6892 | 0.3394 |

![Training and validation histories](../results/figures/training.png)

*Figure 3. The validation traces use the same evaluation draws at each checkpoint. Individual training observations can fluctuate because the graph and noise change.*

On Hybrid, doubling the width reduced the final validation loss from 0.3763 to 0.3394. Disabling global attention raised it to 0.4319. Pure and Hybrid have different validation distributions, so ranking all models by this loss alone would be misleading. The benchmark results below provide a common comparison.

[Training implementation](../scripts/train.py) and [checkpoint histories](../results/ablation_training.csv).

---

## Distance from a synthetic reference

The held-out diagnostic generates 16 fresh graphs per family with seed 7 + 8,192. After sampling, it removes fixed sites from the available grid and solves a one-to-one linear assignment. The cost is squared distance from each predicted center to a candidate site. This projection makes every assignment feasible while allowing unused sites.

For each graph divide realized Manhattan wirelength by the reference wirelength. The table reports geometric means across graphs. Smaller is better. The Pure denominator is an optimum. The Hybrid denominator is a feasible construction, so a value below one would also be possible.

| Method | Pure ratio | Hybrid ratio |
| --- | ---: | ---: |
| Random | 7.414 | 3.052 |
| Small / Pure | 4.347 | 1.965 |
| Small / Hybrid | 4.861 | 2.153 |
| GAT-only / Hybrid | 5.748 | 2.480 |
| Medium / Hybrid | 3.899 | 1.833 |

![Held-out synthetic reference ratios](../results/figures/synthetic_reference.png)

*Figure 4. Ratios are comparable within a column. The two reference constructions give the columns different meanings.*

Medium / Hybrid roughly halves the Pure ratio relative to random, yet still uses nearly four times the optimal wirelength. The result leaves substantial room for improving the learned field and the assignment step. Small / Pure beats Small / Hybrid even on the Hybrid reference set. Adding long edges alone therefore did not reliably improve recovery of the generating layout.

[Assignment and diagnostic](../src/eval/reference.py) and [means and medians](../results/synthetic_reference.csv).

---

## Official scoring on eight ISPD designs

The official Perl tools check boundaries, fixed positions, row and site alignment, and overlap. After legalization, each net contributes its horizontal pin span plus its vertical pin span, including pin offsets. Summing these spans gives HPWL. The density tool reports scaled overflow S at target density 0.60. The adjusted score is A = HPWL times (1 + S/100). Lower values are better for both scores.

For method m and design d, form r(d,m) by dividing its score by the random score on that design. The reported percentage equals 100 multiplied by the difference between the geometric mean of the eight ratios and one. Each design thus has equal weight on the log scale. Summing absolute lengths first would give large designs much more influence.

![Raw wirelength changes by circuit](../results/figures/official_hpwl.png)

*Figure 5. Each cell compares one legal model output with the legal random layout for the same design. Negative changes indicate a reduction.*

### Reading the raw scores

All 32 learned layouts reduced HPWL. Medium / Hybrid led on five designs. Small / Pure led on adaptec1, adaptec2 and bigblue1. The bigblue1 margin was especially narrow, with 1.5456 billion versus 1.5464 billion for Medium / Hybrid. A single seed gives limited evidence for ranking such close outcomes.

The early adaptec1 pilot recorded a 0.87% reduction for its global model on both local and Colab CPUs. That pilot used a different configuration. The full comparison above uses only the four 300-step variants and their matched random baselines.

[ISPD 2005 inputs](https://www.ispd.cc/contests/05/contest.htm), [official tools](https://www.ispd.cc/contests/06/contest.html) and [pilot records](../results/adaptec1.csv).

---

## What the density penalty changes

![Density-adjusted changes by circuit](../results/figures/density_adjusted_hpwl.png)

*Figure 6. The same 32 paired comparisons after applying the density multiplier to both the model and its baseline.*

### A worked example on adaptec1

On adaptec1, Medium / Hybrid cuts raw HPWL from 1.7521 to 1.3937 billion, a 20.45% reduction. Scaled overflow rises from 46.92 to 67.76. Applying the two different multipliers gives adjusted scores of 2.5742 and 2.3381 billion. The gain falls to 9.17%. GAT-only has a smaller raw gain here, yet its lower overflow gives the best adjusted reduction, 12.49%.

### Three controlled comparisons

**Training connectivity.** At width 64 with global attention, adding long nets moves the raw reduction from 26.92% to 25.51%. The adjusted reduction improves from 16.67% to 18.11%. Hybrid has lower overflow than Pure on all eight circuits. This consistent density difference explains the reversal in aggregate ranking.

**Global interaction.** Restoring global attention on Small / Hybrid improves raw HPWL on all eight designs. Its adjusted gain over the local-only model holds on seven. The observed difference also includes the extra parameters introduced by the attention projections.

**Width.** Doubling Hybrid width improves raw HPWL on every design. The adjusted aggregate advantage over Small / Hybrid is only 0.89 percentage points relative to random. The smaller model retains the better adjusted score on bigblue1, bigblue2 and bigblue4.

[All raw scores, overflow values and adjusted comparisons](../results/placement_scores.csv).

---

## Circuit-level results and limitations

The table gives absolute raw HPWL in billions of benchmark units for the random control and Medium / Hybrid. Both change columns compare Medium / Hybrid with random. The last column identifies the lowest adjusted score among all five methods.

| Circuit | Random | Medium | Raw change | Adjusted | Best adjusted |
| --- | ---: | ---: | ---: | ---: | --- |
| adaptec1 | 1.752 | 1.394 | -20.45% | -9.17% | GAT-only |
| adaptec2 | 2.604 | 1.776 | -31.80% | -24.54% | Medium |
| adaptec3 | 7.690 | 5.970 | -22.36% | -8.46% | Medium |
| adaptec4 | 7.826 | 4.993 | -36.20% | -28.67% | Medium |
| bigblue1 | 2.346 | 1.546 | -34.08% | -24.32% | Small / Hybrid |
| bigblue2 | 7.079 | 5.327 | -24.75% | -12.32% | Small / Hybrid |
| bigblue3 | 19.534 | 13.872 | -28.99% | -23.44% | Medium |
| bigblue4 | 47.302 | 35.108 | -25.78% | -18.50% | Small / Hybrid |

### How much confidence to place in the comparison

The largest adjusted gain for Medium / Hybrid occurs on adaptec4. The smallest occurs on adaptec3 despite a raw reduction above 22%. Both circuits contain hundreds of thousands of objects. Circuit size alone gives little guidance about how much of a raw improvement will survive density scoring.

The eight designs form a fixed benchmark suite. Each design contributes one draw per method in the initial matrix. Training losses matched to five decimal places across the two CPU sessions, but checkpoint hashes differed. All five bigblue3 results use the second session. The follow-up below measures seed sensitivity on adaptec1 and bigblue1.

### Computational scope

The recorded Medium / Hybrid trial times range from 38.36 seconds on bigblue1 to 575.46 seconds on bigblue4. Each timer spans proposal generation, expansion, legalization, placement writing and evaluation, with some overlapping work. Parsing, shared clustering and training occur outside those timers. These measurements describe the run configuration and cannot establish an end-to-end speedup.

The initial evidence supports using the learned field as a low-cost initializer under this legalizer. The follow-up quantifies the gap to published analytical placement results. Routed congestion and timing closure remain outside the measured outcomes.

---

## Reproducing and auditing the experiment

### Run the CPU pipeline

Use Python 3.10 or newer with Perl on the executable path. From the repository root, install the numerical dependencies, run the smoke test and download the ISPD inputs. The experiment driver trains the four variants, evaluates the five methods, and builds the report.

```bash
python -m pip install -r requirements_colab.txt
python -m scripts.smoke_test
python -m scripts.prepare_ispd --work_dir work --benchmark all
python -m scripts.run_experiments --work_dir work --device cpu
```

The default run writes under work/experiments/ablation-v1. The saved protocol uses seed 7, 128 standard-cell groups, 12 Euler steps and density 0.60. To check one circuit first, prepare adaptec1 and add --designs adaptec1 --run-name single to the final command. For a hosted CPU run, use the self-contained [Colab experiment notebook](../notebooks/Project7_Colab_Experiments.ipynb).

### Trace one score back to a placement

For bigblue3, download the corresponding placement ZIP and select medium_hybrid.pl. The complete experiment ZIP contains the associated metrics and raw Perl logs under reports/bigblue3/medium_hybrid/. Match the HPWL and scaled overflow to the same row in the original summary. Use the random row for the denominator. The parallel snapshot contains the corresponding model weights.

The archived bigblue3 notebook contains source cells with empty output fields. The parallel logs preserve its actual evaluations. The final results notebook combines the two sessions and retains the rendered plots. For exact historical comparisons, use the archived placements because retraining can change floating-point trajectories.

### Implementation and evidence

[Experiment driver](../scripts/run_experiments.py), [official evaluator wrapper](../src/eval/official_eval.py) and [saved protocol](../results/colab/protocol.json).

[Executed results notebook](../notebooks/colab_runs/Project7_Colab_Official_Results.ipynb), [archive guide](colab_archive.md), [release downloads](https://github.com/Motosuko/project7-flowmatching-placement/releases/tag/project7-colab-archive) and [SHA-256 manifest](../results/colab/release_assets.csv).

The experiment uses a project-specific PEKO-style generator. The [course brief and bibliography](project_brief.md) describe the known-optimum construction and related placement work. The [official summary](../results/colab/summary.csv) and [paired aggregates](../results/ablation_summary.csv) provide the numerical basis for this report.

---

## Published placer comparison

The table compares raw HPWL in millions of Bookshelf units on the same eight ISPD 2005 names. Project 7 uses the best legal raw HPWL among the four original Colab variants on each circuit. This per-circuit selection gives the project the benefit of choosing its strongest observed raw result. RePlAce comes from Table 2 of the DREAMPlace DAC 2019 paper. DREAMPlace and Xplace use the nondeterministic defaults reported side by side in Table II of the Xplace journal paper, where both flows use ABCDPlace for legalization and detailed placement.

| Circuit | Project 7 | RePlAce | DREAMPlace | Xplace | Project / Xplace |
| --- | ---: | ---: | ---: | ---: | ---: |
| adaptec1 | 1368.78 | 73.26 | 73.20 | 73.09 | 18.73x |
| adaptec2 | 1756.19 | 81.87 | 82.18 | 81.30 | 21.60x |
| adaptec3 | 5970.48 | 193.20 | 193.26 | 193.62 | 30.84x |
| adaptec4 | 4993.28 | 175.23 | 174.14 | 173.36 | 28.80x |
| bigblue1 | 1545.56 | 89.85 | 89.37 | 89.08 | 17.35x |
| bigblue2 | 5326.69 | 138.09 | 136.92 | 136.91 | 38.91x |
| bigblue3 | 13871.96 | 304.83 | 304.38 | 303.08 | 45.77x |
| bigblue4 | 35107.73 | 743.73 | 744.11 | 742.19 | 47.30x |

The geometric mean gap is 29.02x for RePlAce, 29.08x for DREAMPlace and 29.18x for Xplace. The 1.394 billion value on adaptec1 in the original circuit-level table refers to Medium / Hybrid. Small / Pure achieved the better raw result of 1.369 billion shown here.

The external values are published measurements. Project 7 and the papers use different placement pipelines and evaluation harnesses, so the table gives a quality reference. The industrial flows optimize wirelength and density through global and detailed placement. Project 7 predicts coarse group centers and legalizes an inexpensive expansion. The gap includes the loss of within-group connectivity and pin geometry, unconstrained expansion, and the absence of cell-level wirelength optimization. A controlled follow-up with a common downstream placer would isolate the effect of initialization.

[RePlAce, DAC 2019 Table 2](https://yibolin.com/publications/papers/PLACE_DAC2019_Lin.pdf#page=6), [DREAMPlace and Xplace, TCAD Table II](https://liulixinkerry.github.io/src/tcad24_xplace2.pdf#page=10), and [full-precision comparison](../results/published_placer_comparison.csv).

---

## Original PEKO-MS benchmarks

The authors' archive supplies adaptec5 and newblue1 through newblue7. These are constructed near-optimal instances derived from ISPD 2006 geometries. The archive includes actual cell sizes, fixed and movable objects, row sites, a reference placement named Peko-opt.pl, and rounded reference and lower-bound HPWL estimates. The design is held out exclusively for evaluation. The flow checkpoint is the original 300-step Medium / Hybrid model, tested with seed 7 and 12 Euler steps. Random and the learned field share the same clustering, jitter and legalizer.

### Scoring convention

The stock legality checker assumes a row height of 12 and equates the number of sites with physical row width. For example, newblue1 has a row height and site spacing of 32. The follow-up checks coordinates against each real row and site. It verifies that fixed coordinates match, each movable box fits every row it occupies, and movable boxes neither overlap one another nor enter fixed obstacles. The unchanged ISPD Perl HPWL program then measures both the generated placement and the supplied reference, using the same pin-coordinate convention.

The reference HPWL recalculated under this convention can differ from the rounded value in the archive. All reported reference ratios use the recalculated denominator. The published lower bounds describe the authors' own objective and are preserved as provenance. The recalculated reference comparison is an empirical quality gap.

### Results

All 24 placements passed the geometry check. HPWL below is in millions of Bookshelf units. The reference column is the supplied placement rescored with the same Perl script.

| Circuit | Reference | Random | Medium / Hybrid | Flow / ref. | Flow vs. random |
| --- | ---: | ---: | ---: | ---: | ---: |
| adaptec5 | 81.89 | 14926.50 | 15729.84 | 192.1x | +5.38% |
| newblue1 | 20.50 | 2707.03 | 3774.21 | 184.1x | +39.42% |
| newblue2 | 32.87 | 4543.71 | 5275.46 | 160.5x | +16.10% |
| newblue3 | 73.51 | 6839.70 | 8113.29 | 110.4x | +18.62% |
| newblue4 | 49.14 | 6549.50 | 6995.27 | 142.3x | +6.81% |
| newblue5 | 102.08 | 20119.55 | 26107.89 | 255.8x | +29.76% |
| newblue6 | 90.66 | 20793.00 | 24114.98 | 266.0x | +15.98% |
| newblue7 | 206.18 | 67030.34 | 77654.47 | 376.6x | +15.85% |

The learned initializer beat random on 0 of eight PEKO-MS designs. Its ratio to the supplied layout ranged from 110.4x to 376.6x. Both initializers lose the local geometry of the construction when many cells share a center and receive independent jitter. The results show that the gains on the ISPD 2005 suite do not transfer to this constructed distribution.

[Per-placement scores and published reference metadata](../results/followup/peko_ms_scores.csv).

[Author archive at the evaluated revision](https://github.com/jshinnerl/pekoMS_2006_book/tree/cc3b2290fec8f1a7c665f0a75abc2e04239c9cec), [PEKO-MS paper](https://arxiv.org/abs/2305.16413), and [PEKO-MS evaluation driver](../scripts/evaluate_peko.py).

---

## Repeated training and finer sampling

The follow-up trains Small / Pure and Medium / Hybrid from scratch at seeds 7, 17 and 27, with 1,200 updates per combination. It uses both a local CPU and a Colab Tesla T4. Each seed determines the model initialization, synthetic graphs and placement initialization. Changes across seeds therefore measure the sensitivity of that combined protocol. Best checkpoints still use synthetic validation losses. Longer training changes the cosine schedule as well as the step budget.

The two evaluation designs are adaptec1 and bigblue1. Each method at 12 Euler steps has a matched same-seed random baseline. A separate solver sweep uses the seed-7 Medium / Hybrid checkpoint with 12, 32 and 64 steps. Device labels refer to training. Sampling, expansion, row legalization and official Perl scoring use the CPU. Very small pairwise margins remain sensitive to this protocol, and three seeds on two circuits give a descriptive repeatability check.

The official Google Colab MCP endpoint authenticated the session but returned HTTP 403 because it required a Google Cloud quota project. The official Colab CLI successfully provisioned a Tesla T4 and supplied the runtime used for these runs. The CUDA trainer uses mixed precision on the T4. A same-VM check measures the wall-clock time of 300 updates for Medium / Hybrid at seed 7 on CPU and T4, including validation and checkpoint writes.

### Training budget and T4 timing

The 300-update wall clock fell from 7.38 s on CPU to 6.81 s on T4, a 1.08x speedup in this measurement. Graphs have roughly a hundred nodes, batch size is one, and the timing also covers validation and I/O. These small operations leave little work per GPU kernel. Expansion, legalization and Perl scoring remain CPU operations.

On the Colab T4, Medium / Hybrid seed 7 improved its best synthetic validation loss from 0.3471 at the 300-update budget to 0.2793 in the 1,200-update run. The comparable local CPU run reached 0.2778. Across the 12 long runs, the best checkpoint occurs at update 1,150 or 1,200. This supports the larger budget while leaving convergence unresolved.

Some same-seed random layouts differ across the Windows and Colab environments. For example, adaptec1 seed 7 measured 1.752 billion locally and 1.799 billion in Colab. Version differences in PyTorch and SciPy accompany the platform change. Compare candidates only against their own environment and seed, and interpret the same-host 300-step run separately as the accelerator timing control.

[Training history](../results/followup/training_history.csv), [stage timing](../results/followup/training_timings.csv), [runtime versions](../results/followup/environments.json), [experiment driver](../scripts/robustness.py), and [official Colab MCP documentation](https://developers.google.com/colab/api/reference/mcp).

---

## Seed and solver sensitivity

All 44 follow-up ISPD placements passed official legality, HPWL and density checks. The table gives the range of paired percentage changes from three seeds at 12 steps. Smaller values indicate lower HPWL. Both designs use their own same-seed random baseline within each environment.

| Training | Circuit | Small raw | Medium raw | Small adjusted | Medium adjusted |
| --- | --- | ---: | ---: | ---: | ---: |
| Local CPU | adaptec1 | -29.0% to -17.9% | -32.3% to -23.4% | -21.4% to -2.8% | -25.7% to -10.5% |
| Local CPU | bigblue1 | -41.5% to -35.8% | -45.4% to -40.1% | -30.9% to -25.4% | -37.0% to -30.4% |
| Colab T4 | adaptec1 | -30.2% to -23.9% | -32.9% to -31.1% | -22.1% to -13.8% | -28.3% to -19.4% |
| Colab T4 | bigblue1 | -45.4% to -27.5% | -46.9% to -36.8% | -35.5% to -15.3% | -37.3% to -24.6% |

Medium / Hybrid beat Small / Pure on raw HPWL in 12 of 12 matched comparisons and on adjusted HPWL in 12 of 12. This supports the wider hybrid configuration on the two repeated designs. Dataset and width differ between the two configurations, so this result concerns their combined effect. The initial eight-circuit single-seed ranking still has limited statistical support.

### Euler resolution at seed 7

The entries below are adjusted HPWL changes relative to random, using the same trained Medium / Hybrid model and initial coordinates for every column.

| Training | Circuit | 12 steps | 32 steps | 64 steps |
| --- | --- | ---: | ---: | ---: |
| Local CPU | adaptec1 | -10.47% | -12.30% | -12.13% |
| Local CPU | bigblue1 | -30.36% | -30.96% | -31.28% |
| Colab T4 | adaptec1 | -19.41% | -21.11% | -21.75% |
| Colab T4 | bigblue1 | -24.61% | -25.31% | -25.43% |

At 12 steps the median sampling time across these four trials was 0.23 s. The median expansion, legalization and writing time was 5.52 s, and independent scoring took 21.86 s. More Euler steps can move the input to the legalizer enough to change density. The ordering of 32 and 64 steps varies across cases.

[Per-seed outcomes and stage timings](../results/followup/robustness.csv), [checkpoint hashes](../results/followup/checkpoint_hashes.csv) and [reproduction commands](followup_protocol.md).
