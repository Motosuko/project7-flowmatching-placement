# Projects 6 and 7: standard-cell placement with diffusion models and flow matching

## Project brief

Project 6 generates standard-cell placements with a diffusion model, and project 7 with a flow-matching model.

While your own ideas are welcome, here is a basic idea you can pursue:

1. Create large-scale training data with the known-optimal placement examples described below.
2. Use that data to train your diffusion or flow-matching model, and test its generalization to the test set below.
3. Understand the distribution shift between the training and test data (PEKO/PEKU vs. real).
4. Understand the model structure needed (hint: placement needs global interaction between cells).

## Examples with known optimal wirelength

PEKO (placement examples with known optimal wirelength) and PEKU (placement examples with a known upper bound) build
a netlist around a chosen placement, so the optimal wirelength, or an upper bound on it, is known [1, 3, 4]. Later
work keeps the optimum known with long nets and different whitespace layouts [2]. Its 8 circuits (200K to 2.6M
objects, a few macros) are available with near-optimal reference placements at
https://github.com/jshinnerl/pekoMS_2006_book. The original PEKO and PEKU files are no longer online, and the papers
describe how to build them.

## Test set: ISPD 2005

The test set is the 8 circuits of the ISPD 2005 placement contest [10]: adaptec1 to adaptec4 and bigblue1 to
bigblue4, with about 211K to 2.2M objects each (116 MB to download in total). Treat fixed objects as anchors and
check for movable objects taller than a row. In bigblue3 there are 2,485 such objects. For example, adaptec1 has
211,447 objects, 543 of them fixed macros and I/O blocks, and
221,142 nets with 944,053 pins. Each circuit
is in Bookshelf format: `.nodes` (cell sizes and fixed objects), `.nets` (pins and their offsets), `.pl` (positions),
`.scl` (placement rows), and `.wts` (net weights). A result is the HPWL of a legal placement, which can be compared
with the HPWL that RePlAce, DREAMPlace, and Xplace report for each circuit [5, 8, 9]. The files are at
https://www.ispd.cc/contests/05/contest.htm.

## Tools

- DREAMPlace [5], a GPU placer that reads Bookshelf and LEF/DEF and can legalize a given placement:
  https://github.com/limbo018/DREAMPlace
- Xplace [8], a GPU placer: https://github.com/cuhk-eda/Xplace
- ISPD 2006 evaluation scripts for HPWL, legality, and density: https://www.ispd.cc/contests/06/contest.html

## Related work

ChipDiffusion [6] (https://github.com/vint-1/chipdiffusion) and FlowPlace [7] (https://github.com/lamda-bbo/flowplace)
generate macro placements with a diffusion model and a flow-matching model, and leave the standard cells to
DREAMPlace.

## References

1. C.-C. Chang, J. Cong, M. Romesis, and M. Xie. Optimality and Scalability Study of Existing Placement
   Algorithms. IEEE TCAD, pp. 537–549, April 2004.
2. J. Cong, M. Romesis, J. R. Shinnerl, K. Sze, and M. Xie. Locality and Utilization in Placement Suboptimality.
   arXiv:2305.16413.
3. C.-C. Chang, J. Cong, and M. Xie. Optimality and Scalability Study of Existing Placement Algorithms. ASP-DAC
   2003.
4. J. Cong, M. Romesis, and M. Xie. Optimality, Scalability and Stability Study of Partitioning and Placement
   Algorithms. ISPD 2003.
5. Y. Lin et al. DREAMPlace: Deep Learning Toolkit-Enabled GPU Acceleration for Modern VLSI Placement. DAC 2019.
6. V. Lee et al. Chip Placement with Diffusion Models. ICML 2025.
7. P. Xie et al. FlowPlace: Flow Matching for Chip Placement. DAC 2026.
8. L. Liu et al. Xplace: An Extremely Fast and Extensible Placement Framework. IEEE TCAD, 2024.
9. C.-K. Cheng, A. B. Kahng, I. Kang, and L. Wang. RePlAce: Advancing Solution Quality and Routability Validation in
   Global Placement. IEEE TCAD, 38(9):1717–1730, 2019.
10. G.-J. Nam, C. J. Alpert, P. Villarrubia, B. Winter, and M. Yildiz. The ISPD2005 Placement Contest and Benchmark
    Suite. ISPD 2005.
