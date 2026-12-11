# Active Inference

Exploring active inference by building toy models on SPM12's `spm_ADEM` solver.

## Requirements

- macOS with Homebrew
- GNU Octave: `brew install octave`

## Models

### Morphogenesis

Reproduces [Friston et al. 2015 - "Knowing one's place: a free-energy approach to pattern regulation"](https://pmc.ncbi.nlm.nih.gov/articles/PMC4387527/). 16 cells start at identical positions and self-assemble into a target morphology (head-body-tail) over 32 time steps using free energy minimization.

```bash
octave --gui run_morphogenesis.m
```

### Psychology

An agent expends energy and observes what comes back: reward (diminishing returns) and fatigue (quadratic cost). It maintains core beliefs about self-efficacy — "effort pays off," "moderate returns," or "effort is futile" — that shape how much energy it expends, which shapes what it observes, which reinforces the beliefs.

Same generative process, same model structure, different precision balance:

- **Healthy**: loose prior, high sensory precision — beliefs update from evidence, agent converges to moderate effort
- **Depressed**: rigid prior toward "effort is futile," low sensory precision — low effort produces low reward, confirming the belief
- **Manic**: rigid prior toward "effort always pays off," low sensory precision — high effort hits diminishing returns, but prediction errors are ignored

```bash
octave --gui run_psychology.m
```

See [psychology.md](psychology.md) for the full model description.

## Spirit Realm (Interactive Field Studio)

A standalone Luminous Dark Studio interactive environment (`spirit-realm/`) where Active Inference runs directly as a **60fps game-physics engine** with zero decorative animation fluff — every flight path, tree branch, PIMO mask split, policing wave, excommunication break, and branch schism emerges from real-time variational free-energy minimization.

- **7-chapter self-explanatory tour**: *The Living Flock (Murmuration)*, *Coherence Without Consensus (The Millipus)*, *The Shared Spirit (Morphogenetic Tree)*, *Agonist & Antagonist (The Split Self)*, *Inside the Membrane (PIMO)*, *Crossing the Wall (Excommunication)*, and *Branch Schism & Free Sandbox*.
- **Dual alignment gauges on every node**: left coral arc = alignment with **The Whole**; right emerald arc = alignment with **Inner Unit**; inner disc = private self `b`; outer rim = public mask `s`.
- **Interactive canvas**: drag the live Predator / Reality Beacon through the flock or across tree branches, click any node to inspect or intervene, and scrub backward through the live timeline.

```bash
cd spirit-realm
npm install
npm run dev
```

Then open http://localhost:5174.

## Web Explorer & Python Toolkit

The `python/` package (`aif`) ports SPM12's continuous (`spm_ADEM`) and discrete (`spm_MDP_VB_X`) solvers to Python (`numpy`/`scipy` + optional `jax`) with a declarative modeling DSL (`aif.dsl`), compile-time diagnostics & hysteresis workbench (`aif.workbench`), and reference models (Psychology v2, Morphogenesis, T-Maze, and Cult Dynamics). See [python/README.md](python/README.md).

The interactive **Active Inference Explorer** in `web/` is backed by a persistent Python worker (`aif.workers.explorer`) and provides three workspaces:

- **Hierarchy & Force Space**: Interactive 2D playground built on `OverlappingAgencySystem` and the pluggable `InnerProductSpace` type class (`EuclideanSpace` & LLM `EmbeddingSubspace`). Rotate vectors, stretch precision tensors, and click a live 2D `Scope × Subsumption` phase map showing that strict tree hierarchy is just one corner subset (~20%) of force-alignment space alongside *Orthogonal Pluralism*, *Aligned Synergy*, *Last Days + 30-Yr Mortgage Compartmentalization*, and *Competing Membranes (PIMO)*.
- **Cults, Swarms & Membranes**: Compare 5 shared-physics collective regimes (*Murmuration*, *Open Community*, *Echo Chamber*, *Hierarchical Cult*, and *Internalized Spirit Cult*), scrub the live collective Markov-blanket SVG ring, toggle `Start Inside` vs. `Start Outside` to observe PIMO preference falsification and excommunication snap-through, run live two-branch bimodal hysteresis sweeps, and inspect DSL anatomy & `diagnose()` guardrails.
- **Psychology (v2)**: Compare Healthy, Depressed, Manic, and Therapy interventions with live debounced sliders (~60 ms per run).

Requires Node.js and the Python environment (`cd python && uv sync --extra dev`).

```bash
# Terminal 1: start the server (runs the persistent Python explorer worker)
cd web/server
npm install
npm run dev

# Terminal 2: start the client
cd web/client
npm install
npm run dev
```

Then open http://localhost:5173.

## Documentation

- [Architecture](docs/architecture.md) - How the SPM12 library and custom model code interact
- [Experiments](docs/experiments/README.md) - Modeling log: beliefs, interventions, outcomes, and next steps

## Notes

- `spm12/spm_platform.m` was patched to support Apple Silicon (arm64)
- SPM12 source: https://github.com/spm/spm12
