# dune-fastsim

A fully differentiable, fully on-device JAX simulation of the DUNE Near Detector's liquid-argon TPC (ND-LAr) for
light-dark-matter studies: dark-matter scatters from BdNMC's JAX port (via
[bdnmc-dune](https://github.com/RobMina/bdnmc-dune)), electron and photon transport in liquid argon on the device
(to be written), charge readout through [JAXTPC](https://github.com/DeepLearnPhysics/JAXTPC) and light through
[lumen](https://github.com/OmarAlterkait/lumen) and [lumen-tpc](https://github.com/OmarAlterkait/lumen-tpc). Geant4 is
not part of the chain: edep-sim output is used only as an offline validation reference.

This package **depends on** those projects and vendors none of them. What it adds is the glue between them:

- a **step record** (`dunefastsim.steps`): JAXTPC's input HDF5 layout, a writer, a checker, and a converter from
  stock edep-sim ROOT output;
- **one ND-LAr frame** (`dunefastsim.geometry`): JAXTPC's drift-volume configuration generated from the same GDML the
  events were simulated in, so charge and light agree on where the detector is;
- adapters for charge (`dunefastsim.charge`), light (`dunefastsim.light`) and LDM event generation
  (`dunefastsim.ldm`).

Public material only: no collaboration-internal geometry, configuration or results. Site paths come from
`site.env` (see `site.env.example`), never from the code.

## Status (v0.0.23)

| Piece | State |
|---|---|
| `dtype` / `profile` / `site` | done; `DUNE_DEVICE_FLOAT` = `float32` or `float64` (default), other values fail |
| `steps` schema, writer, checker | done; JAXTPC's own loader reads the files (test, with `JAXTPC_ROOT`) |
| `steps.edepsim.convert` (edep-sim ROOT, PyROOT) | validation only (Geant4 reference); run on a 2000-event edep-sim sample: summed deposits match edep-sim's own check exactly |
| `steps.validate`, `dunefastsim steps-validate` | energy sums and containment of steps in a JAXTPC config's drift volumes |
| `transport.parametric` (option A) | GFLASH parametric showers in liquid argon plus a leading track, a fluctuation ramp, a dE/dx spread and a photon conversion delay; differentiable, f32/f64; compared with Geant4 (below) |
| `transport.compare` | option A or B against a Geant4 reference in the step format: deposited fraction, longitudinal and radial profiles, dE/dx, dE/dx over fixed lengths (3.72 mm pixel pitch, 10 mm), per energy bin |
| `transport.emphysics` + `transport.cascade` (option B) | condensed-history electron/photon cascade in JAX: e± physics from [hep-simkernels](https://github.com/RobMina/hep-simkernels) (Moller/Bhabha, Seltzer-Berger up to 1 GeV and G4eBremsstrahlungRelModel with the LPM effect above (v0.0.20; Tsai bremsstrahlung above 1 GeV before), Mott-corrected transport cross section, Urban fluctuations; Geant4's option-0 G4UniversalFluctuation from v0.0.5), positron annihilation in flight (v0.0.8), Compton and conversion with Geant4 option 0's cross sections and final states (hepsimkernels.gammasec: G4KleinNishinaCompton, G4PairProductionRelModel with modified-Tsai directions, v0.0.19; option B's earlier Klein-Nishina and pair tables stay selectable), photoelectric effect, photonuclear absorption (v0.0.10) (Livermore EPICS2014, v0.0.6); mixed multiple scattering (soft Gaussian-like plus hard screened-Rutherford collisions with the Mott factor, v0.0.7) with lateral displacement, modified-Tsai emission angles; fixed-capacity particle and deposit buffers with overflow accounting; energy conserved per shower; many showers share one buffer (new primaries enter as lanes free up); extra `[transport]` |
| `transport.ndgeometry` (option B in the module columns) | v0.0.23: the 35 module columns of DUNE's hall GDML v2026.03.06 as option B's geometry (every volume, arrays as lattices, the outer nest through a 200 mm grid); on the hall GDML the checks pass in float32 and float64: the no-geometry program bitwise unchanged, the 70 active boxes, locate against the flat column, the grid against box-by-box search, and energy conservation on 20 reference events; the Geant4 comparison in the columns is next |
| `geometry` JAXTPC volumes from the GDML | done; on DUNE's hall GDML v2026.03.06 every Geant4 step in the active argon lands in exactly one generated drift volume |
| `charge` (JAXTPC) | option B showers and Geant4 step files into JAXTPC's `DetectorSimulator` (host-side volume split, JAXTPC in float32); `charge.compare` runs both through charge and light, and optionally the pixel response (v0.0.11, forward only); `charge.device` splits option B's buffer into JAXTPC's volumes on the device, differentiably, so option B reaches JAXTPC's charge and light with no host step (v0.0.12) |
| `light` (lumen 0.2 + lumen-tpc `dune_ndlar`) | `light.compat` runs lumen 0.2 on JAX 0.12 (v0.0.14); `light.steps` turns deposits into lumen scintillation steps on the ArCLight tiles, `light.compare` runs option B and Geant4 through lumen (v0.0.15, phase 6 forward); `light.gradcheck` checks lumen's derivatives in the optical and sensor parameters (v0.0.16); `--source jaxtpc` gives lumen JAXTPC's recombination-corrected photons per deposit, with gradients in recombination and field through to the light (v0.0.17; below) |
| `ldm` (bdnmc-dune, BdNMC's JAX port) | `ldm.chain`: BdNMC's port -> option B -> JAXTPC charge and light in one on-device chain, compared event by event with Geant4 (v0.0.13); `--light` carries the light on to the ArCLight tiles through lumen (v0.0.18, below) |
| `container/dune-fastsim-jax.def` | stub, not built |

### Option A against Geant4

(These numbers are v0.0.19's, at 1.396 g/cm3. v0.0.20 moved option A to the GDML's 1.400 g/cm3 and did not re-run
them or refit its two constants.)

Same 2000 dark-matter-scattered electrons (34 MeV to 22 GeV) in ND-LAr, same drift volumes, Geant4 (edep-sim) vs
option A: deposited fraction 0.740 vs 0.745 overall and within 0.02 in every energy bin; energy-weighted mean depth
within 0.26 X0 in every bin. Remaining: below 300 MeV the radial profile is too peaked on the axis (no multiple
scattering on the straight leading track), and radial containment is 1-4 % low at all energies. Two constants (the
dE/dx spread and the photon-delay energy scale) were fitted to the same sample: an independent check is pending.
About 4 ms per shower in float32 on 4 CPU cores.

### Option B against Geant4

Full samples (2000 electrons each, 34 MeV to 22 GeV; one from pi0 decays, one from eta decays), same drift volumes,
float64, v0.0.8 defaults: longest e± step 10 mm, Geant4's option-0 fluctuation model, delta rays from 0.22 MeV (all
three as in the Geant4 reference), mixed multiple scattering, positron annihilation in flight, Geant4's pair cross
section, photonuclear sink (v0.0.10).

| | pi0 sample, Geant4 | pi0 sample, option B | eta sample, Geant4 | eta sample, option B |
|---|---|---|---|---|
| deposited fraction | 0.740 | 0.744 | 0.714 | 0.715 |
| mean depth (X0) | 4.79 | 4.78 | 5.97 | 5.94 |
| within 1 Moliere radius | 0.865 | 0.862 | 0.867 | 0.863 |
| within 2 Moliere radii | 0.948 | 0.947 | 0.949 | 0.948 |

dE/dx summed over fixed lengths of e± track (pi0 sample; eta sample the same within 0.01 MeV/cm), in MeV/cm:

| segments | Geant4 MPV | Geant4 q10 / q50 / q90 | option B MPV | option B q10 / q50 / q90 |
|---|---|---|---|---|
| all tracks, 3.72 mm (pixel pitch) | 1.838 | 1.640 / 1.848 / 2.099 | 1.809 | 1.624 / 1.835 / 2.102 |
| all tracks, 10 mm | 1.840 | 1.677 / 1.847 / 2.035 | 1.822 | 1.669 / 1.842 / 2.048 |
| primary, first 5 cm, 3.72 mm | 1.884 | 1.743 / 1.904 / 2.112 | 1.871 | 1.725 / 1.900 / 2.145 |

**Step length.** Geant4 takes long steps for fast electrons in argon (the primary's: median 4.8 mm, energy-weighted
mean 13 mm) and a step's energy is spread evenly along it, so the reference has no energy-loss fluctuations below
about a centimetre. With 2 mm steps (v0.0.4) option B resolved them and its pixel-pitch MPV came out 5.6 % below
Geant4's; with 20 mm it reproduces Geant4 at every length, but steps that long cross active-volume edges whole
(deposited fraction 0.898 vs 0.937 for 1 GeV electrons); 10 mm (the default) leaves 1.6 %. Checked with Geant4
directly and ruled out on the way: the fluctuation model (the two-level G4UrbanFluctuation of hepsimkernels gives the
same dE/dx; `--fluct urban`), the Geant4 version (the model is identical in 11.3.2 and 11.4.0) and edep-sim's merging
of steps into 3 mm segments (turning it off changes nothing).

**Passive material.** Option B has no geometry: everything is liquid argon, and deposits outside the drift volumes
are dropped. Between modules along the beam the reference has 2 x 1.03 cm of ArCLight (plastic), 2 x 0.635 cm of G10
and 1 cm of inactive argon (0.19 X0, against 0.31 X0 of argon in option B). Measured with 500 electrons of 1 GeV whose
showers peak at a module wall or mid-module: the wall costs Geant4 2.70 points of deposited energy and option B 2.98,
and shortens option B's showers by a further 0.08 X0 (mean depth 4.26 vs 4.45 X0 at the wall, 4.10 vs 4.21
mid-module). Smaller than option B's other residuals (deposited fraction 0.6-1 point high and 1 Moliere radius
containment 1 point high at every energy); 2 mm steps do no better at the wall.

**Multiple scattering (v0.0.7).** Up to v0.0.6 each step drew one screened-Rutherford (Wentzel) deflection with its
mean matched to the transport mean free path: right tail, but in the many-collision regime a typical angle several
times below the Gaussian core, so showers came out 1-1.5 points too contained within 1 Moliere radius (outside the
0.3-point spread between Geant4's EM options 0, 3 and 4). Option B now uses the mixed scheme of hepsimkernels.emsc
(emsc_mixed from v0.0.22): collisions below a boundary angle summed into one Gaussian-like deflection, plus a Poisson
number of hard screened-Rutherford collisions above it (Mott factor, nuclear form factor above 100 MeV), at most 2
expected and 6 sampled per step. Per-step angles agree with hepsimkernels' own sampler within 6 % (median) and 10 %
(90 %) from 1 MeV to 1 GeV; containment within 1 Moliere radius went from 1-1.2 points high to within 0.5 points.

**Positron annihilation in flight (v0.0.8).** Positrons now also annihilate on atomic electrons before stopping
(Heitler cross section, two photons isotropic in the centre-of-mass frame: Geant4's G4eeToTwoGammaModel, from
hepsimkernels.eannihil). Their share of the deposited energy went from 26.8 % to 25.7 % (Geant4 25.8 %) on 1 GeV
electrons; deposited fraction from 1.4 / 0.7 points high to 1.0 / 0.55 (pi0 / eta samples), mean depth from 0.06 /
0.09 X0 short to 0.05 / 0.02.

**Pair production (v0.0.9).** Option B's screened Bethe-Heitler integral ran 2-3 % above Geant4's pair cross section
from 10 to 100 MeV. Below 30 GeV option B now uses Geant4's own total cross section (the parametrisation of
G4PairProductionRelModel, Geant4's option 0), keeping its own energy sharing. Mean depth now agrees within the samples'
statistics (0.02 X0 on 2000 showers; a 500-shower mean carries about 0.07 X0 of noise).

**Nuclear reactions (v0.0.10).** The Geant4 reference (QGSP_BERT) has photonuclear and electronuclear reactions: 16 %
of its showers make neutrons and other nuclear products. Rerun with them switched off (`/physics_lists/em/GammaNuclear
false`, `ElectroNuclear false`), Geant4 deposits 0.48 points more of 1 GeV showers' energy, two thirds of option B's
excess then. Option B now absorbs photons on argon nuclei with Geant4's evaluated cross section (G4PARTICLEXS 4.2
`gamma/inel18` below 130 MeV, giant dipole resonance 37 mb at 17 MeV; a rough curve above 150 MeV, where 5 % of the
reference's reactions are) and deposits 20 % of the absorbed photon's energy where it is absorbed; the other 80 % goes
to a per-shower `nuclear_mev` total, so deposits + `nuclear_mev` + `lost_mev` still equal the primary energy. The 80 %
is measured: Geant4's photons absorbed by nuclei carry 0.62 % of the energy, and switching the reactions off returns
0.48 points of visible energy. Electronuclear reactions (5 % of the reference's) are not modelled. Deposited fraction
now: mid-module 0.960 vs 0.958, at a wall 0.931 vs 0.931, full samples +0.5 / +0.07 points (pi0 / eta). Option B has the photoelectric effect (Geant4's option-0 Livermore
model, EPICS2014 data for argon) from v0.0.6; lowering its photon cut from 0.1 MeV to the reference's 4.4 keV
(`--kcut 0.00441638 --k-track 0.004`) changes none of these, so the default stays 0.1 MeV (30 % faster).

Speed, 64 showers per call in one buffer, no energy lost to buffer overflow:

| | pi0 sample | eta sample (higher energies) |
|---|---|---|
| 4 CPU cores, float64, 10 mm steps, v0.0.10 physics | 0.10 s per shower | 0.34 s |
| 4 CPU cores, float64, 10 mm steps, mixed scattering, annihilation in flight (v0.0.8) | 0.13 s | 0.40 s |
| 4 CPU cores, float64, 10 mm steps, mixed scattering (v0.0.7) | 0.18 s | 0.56 s |
| 4 CPU cores, float64, 10 mm steps, Wentzel scattering (v0.0.5) | 0.11 s | 0.34 s |
| 4 CPU cores, float64, 2 mm steps (8192 lanes, v0.0.4) | 0.37 s | 1.27 s |
| one RTX A6000, float32, 2 mm steps (v0.0.4) | 17 ms | 61 ms |

One shower at a time on CPU took 3-5 s. Float32 on the GPU gave the same physics as float64 on CPU (deposited
fraction 0.751 vs 0.752, within 1 Moliere radius 0.872 vs 0.873, dE/dx quantiles within 0.01 MeV/cm). With 10 mm
steps more of a shower's particles are alive at once: the buffer needs about 1.4 x as many lanes (peak 11245).

### Option B through JAXTPC (v0.0.11)

Same electrons, same JAXTPC ND-LAr configuration (generated from the hall GDML, EMB recombination), option B's
deposits and Geant4's steps each through JAXTPC's charge and light (`python -m dunefastsim.charge.compare`):

| | 1 GeV, mid-module (500) | pi0 sample (2000) |
|---|---|---|
| energy in drift volumes, option B / Geant4 | 1.002 | 1.007 |
| charge per MeV, Geant4 (e-) | 28,061 | 28,069 |
| charge per MeV, option B / Geant4 | 1.003 | 1.003 |
| scintillation photons per MeV, option B / Geant4 | 0.997 | 0.997 |
| per-event charge-per-MeV ratio, 10 / 50 / 90 % | 1.000 / 1.002 / 1.005 | 0.998 / 1.002 / 1.007 |

The charge per MeV is the recombination survival, which depends on each deposit's dE/dx, so it tests the deposit
lengths as well as the energies. Before v0.0.11 option B came out 1.4 % low: an electron that fell below the 0.1 MeV
tracking cut booked its remaining energy over its last step alone (often 0.1 mm), which recombination saw as very
high dE/dx (5.9 % of option B's energy above 10 MeV/cm). Each deposit's length now covers the energy it holds: a
stopping electron's step plus its residual range, an absorbed photon's photoelectron range, and the visible part of a
photonuclear absorption the range of an electron of that energy. Option B now has 0.08 % of its energy above
10 MeV/cm against Geant4's 1.6 % (Geant4 follows electrons to 1 keV and resolves their dense ends), with the same
charge per MeV overall. The fixed-length dE/dx and shower numbers above are unchanged by it.

Cost on 4 CPU cores: charge and light 0.6 s per event. The full pixel response of one ND-LAr event takes about 12 min
and 44 GB on CPU (sparse pixel hits), so a pixel-level comparison over many events is for a GPU.

**On the device (v0.0.12).** `charge.device.split_volumes` is JAXTPC's `build_deposit_data` in JAX: each deposit to
the drift volume that holds it, into that volume's frame, consecutive deposits of a track grouped, every volume padded
to `total_pad`, giving the stacked per-volume deposits JAXTPC's jitted calculators take. `make_event_split` applies it
to one primary of an option B buffer, so option B's output goes to JAXTPC's charge and light without leaving the
device (`charge.compare --device-split`). It is differentiable in the deposit values: the gradient of JAXTPC's total
charge with respect to the deposit energies matches finite differences (which volume a deposit lands in is piecewise
constant). A volume with more than `total_pad` deposits is truncated and the dropped energy reported, where
`build_deposit_data` raises. Checked against `build_deposit_data` field by field (tests) and on the 500 mid-module
events: per-event energy, charge and light equal to float32 rounding (3e-7), ratios to Geant4 unchanged. It takes 1.2 s
per event on CPU against 0.6 s for the host path's light step alone, because each event's split runs over the whole
1M-deposit buffer. Still open for a fully differentiable chain: JAXTPC's pixel response is not differentiable at the
pinned commit (its differentiable `forward_segments` is wire-only).

### The chain on the device (v0.0.13)

`python -m dunefastsim.ldm.chain card.dat --trials N --config ndlar.yaml` runs B3's chain without leaving the device:
BdNMC's JAX port ([RobMina/BdNMC](https://github.com/RobMina/BdNMC) `gpu/`, ef54a87) generates the dark-matter
scatters and keeps the accepted rows on the device; each recoil electron becomes an option B primary in ND-LAr's
frame (bdnmc-dune's `geometry.frame_from_card`); option B showers it; `charge.device` splits each shower into
JAXTPC's drift volumes, and JAXTPC computes charge and light. Only per-event totals return to the host, plus the
electrons' energies, which the host uses to pack showers into option B's buffer. A test checks the primaries against
the HEPEVT file bdnmc-dune writes from the same rows (position, time, energy, direction, with and without a GDML
offset).

With `--ref`, a Geant4 step file made from a run of the same card and seed, Geant4's steps go through the same JAXTPC
simulator. Eta card (m_chi 50 MeV, m_V 150 MeV), 1,048,576 trials on 4 CPU cores, the first 2000 events of each
(`total_pad` 200,000, no overflow):

| | 1457 paired events | all 2000 (different events) |
|---|---|---|
| energy in drift volumes, option B / Geant4 | 0.997 | 0.992 |
| charge per MeV, option B / Geant4 | 1.003 | 1.003 |
| scintillation photons per MeV, option B / Geant4 | 0.996 | 0.996 |

The paired ratios equal v0.0.11's and v0.0.12's (1.003 and 0.997). Pairing is by content (kinetic energy within
1e-5, vertex within 1 mm, direction within 1.4e-4 rad; the largest paired differences are 6e-7 and 0.18 mm), not by
index: the port reproduces a run event by event on GPUs, where it is batch-invariant, but on CPU its last bits differ
between machines, and a rejection step then draws a different event and shifts every later one. The reference was
generated on another node with the same port commit, JAX and batch size; 9690 of the run's events were accepted against
the reference's 9671, and 1457 of the first 2000 have a twin. Unpaired events are the same distribution, so the
sample ratios agree, except the energy in volumes, which depends on where the vertices fall.

Cost on 4 CPU cores: generation 0.3 ms per event, option B 0.39 s, split plus charge and light 1.12 s; 2000 events in
1 h 27 min and 7.0 GB. A volume with more than `total_pad` deposits is truncated and the dropped energy reported: at
`total_pad` 100,000, 6.7 GeV of 500 eta events was dropped.

**JAX version.** The port needs JAX >= 0.11 (it locks 0.12.0.1); on 0.6.2 it does not finish one 65,536-trial block
in 13 minutes. Two things changed for 0.12: `jax.experimental.disable_x64` is gone (`charge.jaxtpc_precision` uses
`jax.enable_x64(False)`, and raises if neither exists), and those contexts are thread-local, while the port dispatches
batches from a worker thread, so `ldm.chain.generator_precision` sets 64-bit mode globally for the generation step.
From v0.0.14 the whole package runs on 0.12.0.1 (below).

### JAX 0.12 (v0.0.14)

dune-fastsim now runs on JAX 0.12.0.1 and Python 3.12-3.13, the version BdNMC's port locks; before, `[jax]` was 0.6.2,
the version lumen 0.2 pins exactly. JAXTPC (declares `jax<0.7`) and lumen 0.2, lumen-tpc and tallymap are installed
without their dependencies. Their own test suites on 0.12.0.1, against 0.6.2 as the baseline (same pins; the
GPU rows ran with the same three changes as a source patch, the CPU rows also through `light.compat` on lumen as
released, with identical results):

| | JAX 0.6.2 | JAX 0.12.0.1 |
|---|---|---|
| this package's suite (JAXTPC, option B, `charge.device`, the chain) | pass | 93 / 93 |
| tallymap v0.8.0, full suite, CPU and RTX A6000 | pass | pass |
| lumen v0.2.0 unit tier (CPU) | 814 / 815 | 813 / 815 with `light.compat` |
| lumen slow unit tests, CPU photon-loop target | pass | pass with `light.compat` |
| lumen physics tier, 7 files incl. the persistent cache (A6000) | 44 / 44 | 43 / 44 with `light.compat` |
| lumen-tpc, incl. its 5 notebooks (A6000) | 51 / 51 | 51 / 51 |

lumen uses three names JAX 0.12 removed from its public modules (`jax.core.is_concrete`,
`jax.experimental.enable_x64`, `jax.interpreters.batching.BatchTracer`). `dunefastsim.light.compat` puts each back
from its 0.12 equivalent (two from `jax._src`, JAX's private modules: a stopgap until lumen moves to public API);
`import dunefastsim.light` applies it, so import it before lumen. The one failure common to both versions is a
`TypeError` in `lumen/build/spec.py`. What differs on 0.12:

- a placement-overlap count in `test_placement_check` (tallymap's kernel against `jax.vmap`) differs by 2 where the
  test allows 1 (a point on a face rounds either side);
- **JAX's persistent compilation cache misses intermittently on the GPU** (lumen's cache test fails under pytest). It
  is JAX's, not lumen's: from 0.12 every cache key includes the GPU topology fingerprint, which includes the PCIe
  bandwidth XLA reads at start-up (`GpuDeviceInfoProto.pcie_bandwidth`): 4 GiB/s when an idle A6000's link is in its
  power-saving state, 32 GiB/s otherwise. A process that starts at the other link speed gets new keys for every
  program and compiles them again. Nothing else in the key changes, and programs loaded from the cache are bitwise
  those of a fresh compile (on CPU and on the A6000), so the cache is safe; a miss only costs compile time. lumen's
  decisions.md (7) keeps its pin until its cache test passes.

### Light through lumen (v0.0.15, phase 6 forward)

`dunefastsim.light.steps` turns deposits (Geant4's step record or option B's, detector frame) into lumen's
`ScintillationSteps` on lumen-tpc's `dune_ndlar`: each deposit becomes a chord `mid -+ dir dx / 2` in lumen's world
frame. lumen-tpc converts ND-LAr from the TDR GDML v1.0.3, whose 70 active boxes sit exactly where DUNE's v2026.03.06
hall GDML puts them (centres and half-sizes equal to 0.0 mm), and its 1400 ArCLight tiles are centred on the same
point, so one offset, (0, -0.668713, 6.657559) m, maps the detector frame to lumen's. Every event is padded to one row
count with lumen's zero-energy padding steps, so one compiled `lumen.simulate` serves all of them.

`python -m dunefastsim.light.compare steps.h5 --detector dune_ndlar.lumen --config ndlar.yaml --out light.json` runs
each Geant4 event and option B's shower of the same electron through lumen, keeping deposits inside the config's
active boxes on both sides, at the same sample count and seed. On the 500 mid-module 1 GeV electrons, 2^16 Monte
Carlo photons per event:

| | Geant4 | option B | B / Geant4 |
|---|---|---|---|
| active energy / kinetic energy | 0.958 | 0.960 | 1.002 |
| expected arrivals at the tiles per active MeV | 7162 +- 2 | 7135 +- 2 | 0.996 |
| per event, 10 / 50 / 90 % | 6588 / 7118 / 7847 | 6581 / 7063 / 7748 | 0.891 / 0.997 / 1.110 |
| median arrival-weighted time | 1233 ns | 1232 ns | |
| median tiles lit | 102 | 103 | |

Summed over the events the two tile patterns agree to a cosine of 0.9997; over the 73 bright tiles option B's share
is 0.90 / 1.00 / 1.11 of Geant4's (10 / 50 / 90 %). The per-event spread is shower-to-shower (the two sides are
independent showers), the 0.4 % in the total is beyond the Monte Carlo error (0.04 %). Arrivals are before the sensor
model (the tiles' PDE). lumen's light is the material's yield times the deposited energy (Birks off, no drift field):
it tests where option B puts energy, not the light yield; JAXTPC's recombination-corrected photons as lumen's source
are next.

**Speed "exact".** lumen's default speed builds a clearance grid for its diffusion jump (a shortcut through many
Rayleigh scatters); on ND-LAr that build did not finish in 2 h on CPU, and the jump can only act in volumes about
2 x 4 Rayleigh lengths across, not in the 0.47 m-wide TPCs. `light.compare` runs at `speed="exact"`.

Cost on 4 CPU cores: 1.5-1.7 s per event per side at 2^16 photons (0.1 s at 2^12, 4.3 s at 2^18; the error on an
event's total is 0.63 % at 2^16 and falls as 1/sqrt(samples)), plus a 25 s first compile; 500 events in 29 min and
3.6 GB.

### Light gradients (v0.0.16)

Decision 6 (a) asks for gradients in the detector and response parameters with the deposits held fixed. On lumen-tpc's
`dune_ndlar` those are lumen's 17 parameters: 10 of liquid argon (scintillation yields and components, time constants,
absorption and Rayleigh lengths, refractive index) and 7 of the ArCLight sensors (efficiency, QE, gain, timing, dark
rate); the conversion carries no surface or other material values. `python -m dunefastsim.light.gradcheck steps.h5
--detector dune_ndlar.lumen --config ndlar.yaml --out grad.json` takes, on one event, d(total expected
photoelectrons)/d(scale of a key) with `jax.jvp`, compares it with central finite differences at the same seed with
the random choices held (`reference`, lumen's own check), and then takes one `jax.grad` over all the scales.

Geant4 mid-module event 0 (975 MeV in the active argon), 2^16 photons, 4 seeds, ArCLight efficiency at 0.847 (its
nominal 1 is the top of its range, so the check sits below it), 11,155 photoelectrons:

| key (lumen's method) | d(pe)/d(scale), mean +- s.e. over 4 seeds | finite difference at h = 1/128, worst seed |
|---|---|---|
| LAr SCINTILLATIONYIELD (reweight) | 11138 +- 12 | 1e-5 |
| LAr ABSLENGTH (reweight) | 292.5 +- 0.8 | 3e-4 |
| LAr RAYLEIGH (reweight) | 500 +- 93 | 6e-3 |
| ArCLight efficiency (after tracking) | 13149 +- 15 | 1e-5 |
| ArCLight QE (after tracking) | 11138 +- 12 | 3e-6 |

`jax.grad` over the five scales equals the five forward derivatives to 4e-7. The Rayleigh derivative is right for
each seed (the finite differences converge to it as h shrinks) but noisy: 37 % from seed to seed against 0.5 % for
the absorption length, and at h = 1/8 or 1/16 a finite difference can be far off (lumen reweights every Rayleigh
scatter of a photon, so the weights spread). Fitting it will need many more photons or events than the others.
`materials/LAr/RINDEX` has no derivative in lumen 0.2 (`GradientNotAvailable`), so `jax.grad` over a whole `Params`
refuses; take it over scale factors or the keys wanted. Cost on 4 CPU cores: a forward derivative 1.2 s and a
reverse pass over the five 1.2 s after compiling (4-30 s per new function), 1.6 GB; the default run 4 min.

### Light from JAXTPC's recombination (v0.0.17)

lumen's own scintillation is the argon yield times the energy, blind to the drift field. With `--source jaxtpc`
(`light.compare`, `light.gradcheck`) lumen emits JAXTPC's photons instead: `light.steps.jaxtpc_photon_fn` splits the
deposits into JAXTPC's drift volumes, runs JAXTPC's recombination (EMB for ND-LAr, at each deposit's dE/dx and angle to
the field; L = dE / W_ph - Q) and scatters each deposit's photons and electrons back to it; each lumen step's energy
becomes photons / lumen's nominal yield (24,000 per MeV). Light and charge then come from one model and anti-correlate
deposit by deposit, lumen's SCINTILLATIONYIELD scale becomes a light yield relative to JAXTPC's, and a derivative in
the recombination parameters or the field reaches the light through lumen's step energies. Build the simulator with
`light.steps.light_simulator` (a pixel detector forces JAXTPC's track hits on; the light path never runs them).

On the 500 mid-module 1 GeV electrons, 2^16 photons per event:

| | Geant4 | option B | B / Geant4 |
|---|---|---|---|
| JAXTPC photons per active MeV | 23,210 | 23,134 | 0.997 |
| JAXTPC electrons per active MeV | 28,061 | 28,138 | 1.003 |
| expected arrivals at the tiles per active MeV | 6928 +- 2 | 6879 +- 2 | 0.993 |
| per event, 10 / 50 / 90 % | | | 0.890 / 0.996 / 1.103 |
| arrivals per JAXTPC photon | 0.2985 | 0.2973 | 0.996 |

Tile patterns: cosine 0.9997. Option B's 0.3 % more charge and 0.3 % less light are one recombination effect (as JAXTPC's
own totals in B3), and the acceptance ratio, 0.996, is the one the yield source gave: so far option B's light differs
from Geant4's through where its energy lands and how its dE/dx splits it, both under 0.5 %. JAXTPC's light is 3 % below
lumen's 24,000 per MeV for these showers. Its box models give no charge where alpha + xi <= 1 (below ~0.3 MeV/cm at
0.5 kV/cm): all of such a step's quanta are light.

Gradients (`light.gradcheck --source jaxtpc`, Geant4 event 0, 4 seeds): on the JAXTPC side alone, d(photons)/d(scale)
of EMB alpha, beta_90 and the field matches finite differences to 2e-5, 3e-4 and 2e-4. Through lumen, d(pe)/d(scale)
is -19,033 +- 37 (alpha), +478 +- 4 (beta_90) and -478 +- 4 (field; equal and opposite to beta_90, as the model has
beta_90 / field), against the tile acceptance (4.80e-4 pe per JAXTPC photon on this event) times the photon
derivative: -19,190, +477, -477. Finite differences of the whole chain are noisy for these keys (lumen's `reference`
holds its parameters' random choices, not the source's step energies, so a step's chance of being drawn moves with
them). `jax.grad` over all eight scales equals the forward derivatives to 4e-7. Cost: as the yield source, 1.5-1.6 s
per event per side; 500 events in 29 min and 4.4 GB; the gradient check 6 min.

### The chain with light (v0.0.18)

`python -m dunefastsim.ldm.chain card.dat --trials N --config ndlar.yaml --light dune_ndlar.lumen` goes on from
JAXTPC's photons to lumen's ArCLight tiles without leaving the device: each event's photons are scattered back onto
option B's buffer rows (`SplitInfo.original_index`), and one `lumen.simulate(..., events=64)` per buffer traces all its
showers, each row labelled by its shower and carrying its JAXTPC photons (photons / lumen's nominal yield, as `--source
jaxtpc`). Tile times are relative to each shower's start. With `--ref`, each Geant4 event goes through the same
JAXTPC photons and lumen. (lumen copies a source's labels to the host before padding them: one small transfer per
buffer.)

Eta card (m_chi 50 MeV, m_V 150 MeV), 200 events against the Geant4 reference generated from the same card and seed;
78 pair by content on this node (the port's CPU last bits differ between machines):

| | B / Geant4, paired (78) | B / Geant4, whole sample (200) |
|---|---|---|
| energy in the volumes / KE | 0.991 | 0.990 |
| JAXTPC electrons per MeV | 1.003 | 1.003 |
| JAXTPC photons per MeV | 0.997 | 0.996 |
| tile arrivals per MeV | **0.991** | 0.983 |
| per event (paired), 10 / 50 / 90 % | 0.909 / 1.001 / 1.098 | |

Option B gives 6801 tile arrivals per MeV in the volumes, 2^16 photons per shower; no volume overflow. Summed tile
patterns of the two samples differ (cosine 0.75) because their unpaired events sit at other vertices: the pattern
check is the mid-module one above. Cost on 4 CPU cores per event: option B 0.57 s, split, charge and photons 1.5 s,
tiles 2.1 s (the buffer's rows, up to 2^20, enter every photon chunk's step choice: on CPU a batched call is no
faster than one event per call; the GPU is where it should pay); the Geant4 side 3.2 s. 200 events in 26 min and
8.9 GB.

### Keyed random streams in option B (v0.0.19)

Option B's random numbers are keyed per particle (hepsimkernels.device.rng): each particle draws from a uint64 stream
key and its own step count, a secondary's key follows from its parent's, and a primary's key comes from its content
(kinetic energy, vertex, direction) and a seed (`transport.cascade.primary_keys`). A primary's shower is therefore the
same whatever shares the buffer with it and in whatever order primaries enter (unless a buffer overflows, which
`lost_mev` reports), so batch packing no longer changes which shower an electron gets, and runs that differ only in
batching are paired event by event. That holds bit for bit within one compiled program (the same `n_cap` and device):
another buffer size or device compiles the per-lane arithmetic differently, which can change last bits and, through a
rejection test or a threshold, a shower; such runs agree statistically, not shower by shower. The "urban" fluctuation model (not the default) still
draws per call. The angle sampling (1 - cos throughout, v0.0.19 too) keeps GeV emission angles in float32.

Photons (v0.0.19) follow Geant4's option 0 through hepsimkernels.gammasec: Compton (G4KleinNishinaCompton, Storm-Israel
per-atom cross section, Butcher-Messel energy) and conversion (G4PairProductionRelModel, Butcher-Messel energy sharing,
G4ModifiedTsai directions); option B's own tables (free-electron Klein-Nishina, its pair table) stay selectable as
`Config(photon_model="tables")` with `build_tables(photon_xs="legacy")`. The photoelectric effect and photonuclear
absorption are still option B's (argon EPICS2014 and its photonuclear table). The photon samplers draw their own
uniforms from the lane's key at the working precision, so float32 and float64 runs share their keys but not these draws:
from the first Compton scattering or conversion on, the two precisions give different showers of the same primaries
(statistically equivalent, not paired shower by shower).

### Materials and the high-energy bremsstrahlung in option B (v0.0.20)

Option B's liquid argon is now the reference's: the ND hall GDML's `LAr`, 1.400 g/cm3, with the mean excitation
energy and Sternheimer parameters Geant4 11.4.0 computes for it (`transport.ndmaterials`, registered with
hep-simkernels as `DUNE_ND:LAr`; option A uses the same density). Up to v0.0.19 it was G4_lAr (1.396 g/cm3), 0.3 %
less matter per mm. `build_tables(material=..., photoelectric=...)` builds the tables for any of the GDML's module
materials (`ndmaterials.get(<GDML name>)`) or another hep-simkernels `Material`; one outside `ndmaterials` is
registered with hep-simkernels under its own name, which the tables carry to the device (so a name holds one set
of constants per process: give a variant its own name).

Above 1 GeV, electron and positron bremsstrahlung is Geant4's second model, G4eBremsstrahlungRelModel with the LPM
effect (hepsimkernels.ebrem); `build_tables(brem_high="tsai")` (and `transport.compare --brem-high tsai`) keeps the
v0.0.19 Tsai cross section.

Compton and conversion final states run on their own lanes, `Config.gam_slots` (default 1024) photons at a time,
through hepsimkernels' masked-lane helper, instead of on every lane each step; on CPU that made a shower about 6.5
times faster than the all-lane form (`gam_slots=0`), in float32 and float64. The two forms compile to different
programs, so last bits differ and, through a rejection test or a threshold, a shower can differ: they agree
statistically, not shower by shower.

`transport.compare` reports depths in units of X0 = 19.55 g/cm2 and radii in R_M = 12.62 g/cm2 at 1.400 g/cm3
(139.64 mm, 90.14 mm; earlier reports used 140.0 and 90.43 mm), and adds a per-event block (`per_event`) and
`--skip-events`.

Against the ND-hall Geant4 reference 2 (2000 events, float32), option B's deposited fraction is consistent with
Geant4's (-0.39 +- 0.38 %). Its energy-weighted mean depth is 1.52 +- 0.66 % short (-2.3 sigma), which fails the
consistency criterion declared before the run (|D| <= 2.24 sigma) and passes the +-3 % band. A Geant4 reference in
infinite liquid argon with the same primaries splits that deficit:
- physics, option B against Geant4 in the same infinite argon: -0.70 +- 0.70 %;
- geometry, the hall's passive structure, which option B does not model yet: -0.83 +- 0.72 %.
Neither part is significant on its own. The reference's photon cuts and the photon attenuation were ruled out as causes.

### hep-simkernels at d271c20 (v0.0.21)

The `[transport]` extra pins hep-simkernels at `d271c20` (was `cc52add`). It brings the muon dE/dx corrections
(hep-simkernels #57) and the exact nested navigator's box parameters and box lattice (#50, #51); option B does not
use them yet. Every hep-simkernels function option B calls is unchanged between the two commits, and option B's
tables for the eight ND module materials and a set of fixed-seed showers came out bitwise equal on both pins, in
float32 and float64. The next merge on hep-simkernels main (#64) replaces `emsc`'s mixed multiple scattering with EM
option 4's Goudsmit-Saunderson model; option B would have to be ported to it and revalidated, so the pin stops
before it.

### hep-simkernels at main with emsc_mixed (v0.0.22)

The `[transport]` extra pins hep-simkernels at `ae36d93` (was `d271c20`): its main of 2026-12-25, which adds
`emsc_mixed` (hep-simkernels #82). On main, `emsc` is EM option 4's Goudsmit-Saunderson and WentzelVI multiple
scattering; the mixed model option B samples (a class II scheme on the screened-Rutherford cross section with the Mott
factor) is now `emsc_mixed`, the same functions and values as `emsc` had at `d271c20`, and option B imports it. Option
B's physics does not change: its tables for the eight ND module materials and eight fixed-seed electron showers (20
MeV to 5 GeV) came out bitwise equal on both pins, in float32 and float64 (351 and 79 arrays, about 49,000 deposits
each; checked at #82's head 5b8dd97, whose modules option B uses are the same at ae36d93).

### Option B in the module columns (v0.0.23)

Option B can run in ND-LAr's module columns instead of infinite liquid argon (`transport.ndgeometry`, `showers(...,
geometry=)`, `transport.compare --gdml`). One column of DUNE's hall GDML (`volArgonColumn`: the argon, G10 field cage
and backplates, FR4 pixel boards, ArCLight light detectors) is read with hep-simkernels' exact nested navigator and
repeated on a box lattice for the 35 columns, so a particle pays for one column's volumes. Each step ends at the next
volume boundary: a charged step that reaches one has no discrete interaction and no lateral displacement there (nor does
a step whose displaced chord would leave its volume: a second navigator query along the chord), and a photon's free path
is cut at it and drawn again in the next material. Particles carry their volume's material: the tables gain a material
axis (`device_tables` of a list), and the photoelectric effect of elements other than argon is
hepsimkernels.photoelectric's (Livermore, EPICS2017). Argon keeps the 0.22 MeV delta cut; every other material takes its
reference electron production cut; the bremsstrahlung photon cut (0.1 MeV) is the same in every material. Deposits carry
their volume (`vol`), and energy leaving the columns is `escaped_mev`; so is the energy of a particle that enters a
volume without a material (a void daughter, read as no material), which ends there.

Every volume of a column is kept, its 4000 pixel ASICs and 480 SiPM silicon pieces included. Their regular arrays (pixel
planes on each anode, ASICs on each pixel plane, SiPM masks in each ArCLight, the two SiPMs in each mask:
`ndgeometry.ARRAYS`) are box lattices in their mothers (hep-simkernels' `lattice.nested_arrays`), so a particle pays for
one element of each array, not for all 4480. The volumes and labels are those of the column read flat; steps in an
array's lattice box also stop at its cell faces. On the device the rest of the column, about 600 boxes, is searched
through a uniform grid of 200 mm cells (hep-simkernels' `csg_jax.GridNestedNavigator`, `ndgeometry.GRID_MM`;
`grid_mm=None` turns it off): a particle tests the boxes listed for its grid cell, not all of them, with the same
labels. The lists reach 12 mm beyond each grid cell (`ndgeometry.GRID_MARGIN_MM`), so no step up to 11 mm
(`Geometry.uncut_mm`; every charged step, `s_max` 10 mm) ends on a grid face; only longer photon free paths also stop
there, and are drawn again (exponential). The cascade refuses an `s_max` above `uncut_mm`. The `[transport]`
extra pins hep-simkernels at `1516843`, its main with the grid's step reach (hep-simkernels #91), next_boundary's
rule that a face within push of a point, along the face's normal, counts as reached (#94), and the box lattice's
reach of at least push / 10 across a face (#95): a grazing particle no longer crawls along a volume or array face it
cannot resolve. The cell is rewritten in mm with inline placements (`gdml.in_mm`), and the GDML's materials, which have no MEE, get Geant4's
I. Left out: everything outside the columns (gratings, cryostat, hall); a particle that leaves the columns is gone.
Without a geometry, option B runs as in v0.0.22.

### Known issue: two ND-LAr layouts

JAXTPC's `config/dune_ndlar_config.yaml` puts 5 modules across x and 7 along the beam (z). DUNE's ND hall geometry
(`nd_hall_with_lar_tms_sand_stt1_v2026.03.06.gdml`, ND_Production) has 7 across and 5 along, as the ND CDR. Use
`dunefastsim ndlar-config` to generate the volumes from the GDML the events came from instead of the shipped config.

## Install

Python 3.12 or 3.13 (JAX 0.12.0.1 needs 3.12; lumen 0.2 has no 3.14 support).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[test,jax]'
.venv/bin/python -m pytest -q
.venv/bin/dunefastsim describe
```

Extras: `[ldm]` (bdnmc-dune, also the GDML reader; it brings BdNMC's JAX port from its `gpu-port` branch, and
`ldm.chain` was validated at `ef54a87`: `pip install --no-deps 'git+https://github.com/RobMina/BdNMC.git@ef54a876477b022f0410dc79bc14527077de7cdf#subdirectory=gpu'`),
`[transport]` (option B; install hep-simlib first).

**Light** (lumen 0.2, lumen-tpc, tallymap; Linux, CUDA 12 for full detectors) is not an extra: lumen pins
`jax==0.6.2`, so pip cannot resolve it with `[jax]`. Install it without dependencies at the pins in
`dunefastsim.light` and run it through `light.compat` (above):

```bash
.venv/bin/pip install scipy pyyaml
.venv/bin/pip install --no-deps \
    "tallymap @ git+https://github.com/OmarAlterkait/tallymap.git@f8331df353d97c1f98cc67401b2fe2025c8071f7" \
    "lumen @ git+https://github.com/OmarAlterkait/lumen.git@604f26e4896e3d68c1f75047e820d38918745ef7" \
    "lumen-tpc @ git+https://github.com/OmarAlterkait/lumen-tpc.git@66032a0a71b4369f07661427f8d2fc4d2d81267d"
```

**JAXTPC** has no licence file yet, so it is not an extra and nothing of it is redistributed here. It supports only
an editable install from a checkout:

```bash
git clone https://github.com/DeepLearnPhysics/JAXTPC.git "$JAXTPC_ROOT"
git -C "$JAXTPC_ROOT" checkout 50ed555ec69adf1c5a7fdf67af81c544a751dd2e
.venv/bin/pip install scipy matplotlib h5py hdf5plugin pyyaml pillow
.venv/bin/pip install --no-deps -e "$JAXTPC_ROOT"   # it declares jax<0.7; it passes its tests on 0.12.0.1
```

With `JAXTPC_ROOT` set, the tests also run JAXTPC's loader on a written step file and compare the generated volumes
with JAXTPC's own ND-LAr config.

## Use

```bash
# edep-sim ROOT -> step record, in the detector frame (where PyROOT and edep-sim's I/O library are)
dunefastsim steps-convert events.edepsim.root events.steps.h5 --offset-m 0,-0.668713,6.657559
dunefastsim steps-check events.steps.h5

# JAXTPC ND-LAr config whose volumes come from the GDML the events were simulated in
dunefastsim ndlar-config nd_hall_with_lar_tms_sand_stt1_v2026.03.06.gdml \
    --template "$JAXTPC_ROOT/config/dune_ndlar_config.yaml" --out ndlar_v2026.03.06.yaml
```

The offset is the centre of ND-LAr's active argon in that GDML's world frame (bdnmc-dune's
`python -m bdnmc_dune gdml-frame <gdml>` reads it).

## Layout

```text
src/dunefastsim/
  dtype.py profile.py site.py   device float mode, experiment profile, site.env loader
  steps/      schema.py write.py edepsim.py validate.py
  transport/  parametric.py (option A) emphysics.py cascade.py (option B) compare.py
  geometry/   ndlar.py
  charge/     JAXTPC adapter, device.py (on-device volume split), compare.py (B vs Geant4 through JAXTPC)
  light/      lumen adapter, compat.py (lumen 0.2 on JAX 0.12), steps.py (deposits -> lumen), compare.py (B vs Geant4), gradcheck.py
  ldm/        bdnmc-dune adapter, chain.py (BdNMC port -> option B -> JAXTPC -> lumen on the device)
  cli.py
tests/        synthetic pytest (JAXTPC tests skip without JAXTPC_ROOT)
container/    Apptainer def for the JAX host (stub)
```

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
