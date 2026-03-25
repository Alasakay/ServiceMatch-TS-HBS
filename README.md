# ServiceMatch-TS-HBS

**Two-Stage Hybrid Beam Search for Sustainable Service Composition on Digital Platforms**

This repository contains the source code for the algorithms presented in the following paper:

> **Sustainable Service Composition on Digital Platforms: An Interactive Approach with Provider Synergies**
>
> Jiapeng You, Hongwei Jiang, Jiahao Xu, Xinguo Ming, Poly Z.H. Sun
>
> *Department of Industrial Engineering, Shanghai Jiao Tong University*

---

## Overview

This work addresses the composite service matching problem on Digital Industrial Service Platforms (DISPs). We propose an interactive, two-stage method for generating composite service plans that considers dynamic provider capacities, inter-service spatiotemporal dependencies, and provider collaboration effects.

The repository provides the implementation of the following algorithms evaluated in the paper:

| Algorithm | File | Description |
|-----------|------|-------------|
| **Gurobi** | `algorithms/exact_solver.py` | Exact solver baseline using Gurobi optimizer |
| **Greedy** | `algorithms/greedy.py` | Greedy heuristic baseline |
| **BS** | `algorithms/beam_search.py` | Standard Beam Search algorithm |
| **HBS / TS-HBS** | `algorithms/hbs.py` | Proposed Hybrid Beam Search with multi-strategy exploration and iterative optimization |

## Requirements

- Python 3.8+
- NumPy
- Gurobi (with valid license, required for `exact_solver.py`)
- Matplotlib (optional, for visualization)

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** A valid [Gurobi license](https://www.gurobi.com/academia/academic-program-and-licenses/) is required to run the exact solver. Academic licenses are available for free.

## Repository Structure

```
ServiceMatch-TS-HBS/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── algorithms/
    ├── __init__.py
    ├── exact_solver.py    # Gurobi exact solver (GlobalExactSolver)
    ├── greedy.py           # Greedy baseline (GlobalGreedyServicePlanGenerator)
    ├── beam_search.py      # Beam Search (HybridBeamSearchServicePlanGenerator)
    └── hbs.py              # HBS / TS-HBS (EnhancedHBS)
```

## Algorithm Details

### Exact Solver (Gurobi)
The `GlobalExactSolver` class formulates the composite service matching problem as a mixed-integer programming model and solves it using the Gurobi optimizer. This serves as the ground-truth baseline for evaluating solution quality on small-scale instances.

### Greedy Baseline
The `GlobalGreedyServicePlanGenerator` implements a greedy heuristic that sequentially assigns services to providers based on a weighted scoring function considering price, quality, rating, time, and travel cost.

### Beam Search (BS)
The `HybridBeamSearchServicePlanGenerator` implements a standard beam search algorithm with capacity-aware planning, sequential user processing, and dynamic capacity reservation.

### HBS / TS-HBS (Proposed Method)
The `EnhancedHBS` class extends the Beam Search with:
- **Multi-strategy exploration**: Tests multiple user ordering strategies (random, heavy-task-first, default, earliest-start-time) and selects the best solution
- **Iterative optimization**: Performs intra-plan service reassignment and cross-demander service exchanges
- **Ecosystem incentive mechanism**: Integrates provider loyalty and opportunity scores to balance user satisfaction with platform sustainability
- **Safety verification**: Includes comprehensive capacity violation detection and correction

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{you2026sustainable,
  title={Sustainable Service Composition on Digital Platforms: An Interactive Approach with Provider Synergies},
  author={You, Jiapeng and Jiang, Hongwei and Xu, Jiahao and Ming, Xinguo and Sun, Poly Z.H.},
  year={2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
