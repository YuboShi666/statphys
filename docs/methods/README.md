# Classical stochastic methods atlas

**188 entries · 11 topics · 176 distinct DOI records**
[Searchable table](catalog.csv) · [Source index](sources.md) · [Event simulations](../event_currents.md) · [Classical noise](../../examples/classical_noise.py) · [StatPhys home](../../README.md)

The atlas covers models, simulation algorithms, theoretical tools and diagnostics. The last column of each topic page distinguishes **79 entries with a StatPhys API**, **1 demonstrated in an example** and **108 literature entries**. Multiple entries can share an API or a reference. A paper about a quantum experiment qualifies only for the classical stochastic construction used in that experiment.

## Implementation priorities

Strategy and availability are independent. **Core** assigns the physical model or algorithm to StatPhys, with standard numerical primitives supplied by libraries. **External** delegates the main numerical work to an existing implementation. **Theory** identifies references for interpretation. Only entries marked with a callable or an example have that level of coverage today. Coverage can be partial. For instance, the first-passage estimator detects sampled hits and the time-averaged MSD covers scalar records. See [stochastic simulation](../processes.md) and [numerical conventions](../computation.md).

| Topic | Core | External | Theory |
|---|---:|---:|---:|
| events | 13 | 3 | 1 |
| biology | 10 | 8 | 4 |
| diffusion | 14 | 4 | 1 |
| memory | 13 | 3 | 1 |
| bath | 16 | 1 | 2 |
| active | 13 | 1 | 1 |
| fields | 8 | 2 | 4 |
| sampling | 12 | 4 | 0 |
| rare | 9 | 7 | 2 |
| thermo | 12 | 1 | 2 |
| inference | 4 | 11 | 1 |
| **Total** | **124** | **45** | **19** |

## Pick a starting point

| What do you observe? | Section | Entries |
|---|---|---:|
| Individual arrivals, switches or count trajectories | [Event clocks and discrete jumps](events.md) | 17 |
| Fluctuating populations, molecular motors or spike trains | [Statistical biology and biophysics](biology.md) | 22 |
| A continuous variable driven by random forces | [Diffusions and numerical integration](diffusion.md) | 19 |
| Anomalous spreading, delayed response or rare target hits | [Memory, anomalous transport and passage](memory.md) | 17 |
| Dephasing, frequency modulation, a thermal bath or counted transfers | [Classical noise in open systems](bath.md) | 19 |
| Directed motion, alignment, nonreciprocity or exclusion | [Active particles and collective order](active.md) | 15 |
| A fluctuating interface, field, density or order parameter | [Fluctuating fields and critical dynamics](fields.md) | 14 |
| Equilibrium averages with long autocorrelations | [Monte Carlo and equilibrium sampling](sampling.md) | 16 |
| Metastability, rare paths or free-energy barriers | [Free energies and rare transitions](rare.md) | 18 |
| Current, dissipation, work or rare fluctuations | [Nonequilibrium statistics and response](thermo.md) | 15 |
| Noisy measurements or uncertainty in estimates | [Filtering, trajectory analysis and accuracy](inference.md) | 16 |

## Three decisions that change the result

### 1. A stationary population can carry an irreversible current

For a three-state ring with clockwise rate 2 and counterclockwise rate 1, each state has probability 1/3. The net current along each clockwise edge is 1/3. In reduced units the total entropy production rate is ln 2. A symmetric ring with both rates set to 1 has the same probabilities and zero current. **State histograms cannot distinguish these cases.** Record directed events or use a justified rate model.

Use [master-equation propagation](../guide.md#continuous-time-master-equations) for a small finite system. Choose event simulation if you need individual jumps. If dwell times are nonexponential, compare a semi-Markov model with a larger Markov state that resolves hidden substates. For a population system with small counts, compare any continuous approximation against the discrete model near extinction. See [Schnoerr et al.](https://arxiv.org/abs/1608.06582), [Assaf and Meerson](https://arxiv.org/abs/1612.01470) and [Seifert](https://arxiv.org/abs/1205.4176).

### 2. Equal power spectra can give different dephasing

Take a symmetric telegraph process with values ±a and switching rate r in each direction. Compare it to a stationary Gaussian Ornstein–Uhlenbeck process with rate 2r and diffusion coefficient 2ra². Both have covariance $C(t)=a^2 e^{-2r|t|}$. For the random accumulated phase, define

$$W(t)=\mathbb{E}\left[\exp\left(i\int_0^t \xi(s)\,ds\right)\right].$$

The Gaussian result is $W(t)=\exp[-\int_0^t(t-s)C(s)\,ds]$. For the telegraph process, the exact answer is $p_0\exp[(Q+i\,\mathrm{diag}(-a,a))t]\mathbf{1}$ with the row generator Q and stationary row distribution. Here i is the imaginary unit in a characteristic function of a **classical** random variable. At a/r = 3 and rt = 1 the values are −0.30992 for the telegraph process and +0.07773 for Gaussian noise. The phase factor is signed.

![Weak and strong classical phase modulation at matched covariance](noise.png)

Run `python examples/classical_noise.py` with the plot extra to regenerate noise.pdf and noise.png. It also computes a signed transfer count on the ring. For that count the tilt multiplies selected jump rates by opposite complex phases and leaves the diagonal unchanged. This differs from adding a diagonal phase term for a time integral.

For open-system applications distinguish three cases.

- An externally specified classical field can be modeled by a telegraph process, colored Gaussian noise or a fluctuator ensemble. [Noise spectroscopy](https://arxiv.org/abs/1705.02262) and [higher cumulants](https://arxiv.org/abs/1512.01575) address different information in the field.
- A closed population equation with nonnegative rates can be analyzed as a classical jump process. [Counting statistics](https://arxiv.org/abs/cond-mat/0207624) then tracks transfers. Check the physical validity of the population reduction separately.
- Prescribed classical fields do not in general generate spontaneous emission or reproduce a quantum bath's back-action. See [Gu and Franco](https://doi.org/10.1063/1.5099499). Quantum-state diffusion, quantum jumps of a wavefunction, stochastic Schrödinger equations and quantum Monte Carlo are outside this atlas.

### 3. The same displacement exponent can arise from different processes

A subdiffusive MSD can result from trapping with broadly distributed waiting times or from negatively correlated increments. Compare waiting times, increment correlations, aging and the distribution of time-averaged MSD across trajectories. For persistent self-propulsion also measure orientation correlations and turning angles. For a target search, collect first-hit times before thinning trajectories. See [Lévy walks](https://arxiv.org/abs/1410.5100), [resetting](https://arxiv.org/abs/1910.07993) and [active motion](https://arxiv.org/abs/1602.00081).

## Search and provenance

Run these commands at the repository root. The search works offline with the Python standard library.

```sh
python tools/atlas.py --section biology
python tools/atlas.py --section bath noise
python tools/atlas.py --status API
python tools/atlas.py --strategy Core --status Literature
python tools/atlas.py --status Literature "rare event"
```

The selection draws on title, author and DOI searches in [Crossref](https://search.crossref.org/), topic and DOI queries in [Europe PMC](https://europepmc.org/) and selected [arXiv](https://arxiv.org/) abstracts. Search terms included Gillespie, stochastic population, switching noise, active particles, Kubo line shape, dephasing, first passage, large deviations, trajectory inference and rare-event sampling. Entries group close variants by physical or numerical purpose. The source is a representative paper, review or book chapter. Some source records are bibliographic matches only. This is a curated reading guide with selected abstract checks, not a systematic review or a claim of historical priority.

Edit [catalog.csv](catalog.csv) and run `python tools/atlas.py --build` to regenerate the topic pages and bibliography. Each row gives an application, an assumption or diagnostic, current coverage and a DOI. The API label can indicate a restricted implementation. In particular, the [memory solvers](../coupled_memory.md) support scalar equilibrium kernels, the spin solvers use a square-lattice geometry and `gillespie` accepts finite time-independent generators. For state-dependent hazards use `jump_process`.
