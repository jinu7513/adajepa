# C7 contact diagnosis — 2026-11-29

Entry point: `python -m scripts.diagnose_c7_contact`. Existing training, planning,
and simulator modules are unchanged. Uses the selected C7 epoch5 checkpoint.

## Data and contact measurement

Sample up to48 distinct training episodes (seed20261129) and up to21 validation
episodes (seed20261130), each with at least101 frames. Replay100 stored controls
from a seeded initial frame in real T physics. These are new simulator replays,
not assumed pixel/state-identical to original stored trajectories. Train and val
remain separate. Episodes too short for100 controls are excluded before scoring.

Observe the simulator's post-solve callback for the unordered pair of bodies
{pusher, block}, excluding walls. Record actual contact occurrence, impulse norm
sum and signed pusher-to-block gap at control frequency. Use stride5 chunks for
the existing model; a chunk is contact-positive if any substep in its five controls
has pusher-block contact. Label free, onset, sustained and release from successive
chunk flags. This is a contact-presence classification, not a sticking/sliding mode
classifier. A transient-contact flag captures chunks with contact but gap>0.5px
at both observed endpoints.

Render identical physical states in default, blue and green for auxiliary fitting,
and default/red for validation. Colors match the registered dataset colors. Red
and validation data are never used to fit diagnostic heads or choose settings.

## Readouts and predictions

Fit a standardized ridge readout (lambda1) from frozen C7 encoder features to
block x/512,y/512,sin(angle),cos(angle). Report position and angle readout errors.
The readout evaluates the observed frame before the predicted transition. Contact
labels refer to the subsequent five-control interval, so event offset0's readout
precedes the first contact interval; offset1 is the next observed frame.

Measure latent one-, two- and three-step predictions at each position with three
observed history frames. After the initial history, rollouts use predicted latents
and only the prescribed future actions, never future visual/proprio states.
Report current-latent persistence as reference, and physical displacement errors
after applying the imperfect linear readout to current/predicted features.

ON/OFF use identical observed trajectories and actions. OFF remains frozen. ON
resets per trajectory and performs one Adam step at lr0.0005 on the predictor's
last block and final normalization after observing each new stride5 transition.
It uses the latest five contiguous segments and production optimizer reset behavior.
The next transition is predicted before entering its observations into the replay
buffer. Encoder/proprio/action encoders remain unchanged. This is causal fixed-action
adaptation, not a closed-loop policy comparison or a control success measurement.

## Auxiliary dynamics controls

Train separate two-hidden-layer128-unit ReLU MLPs,400 Adam steps at lr0.001,
standardized inputs/targets, same replay training windows and seed. Both predict
block position and sin/cos-angle changes. One sees physical state history (agent
position/velocity, block position/angle) and actions. The other sees frozen visual
features, agent proprioception and actions. Their input dimensions and parameter
counts differ. These small newly supervised diagnostics are not oracle bounds and
do not share the JEPA model's pretraining history or objective. Validation differences
help localize possible bottlenecks but cannot establish a unique cause.

If available, apply the previously fitted post-hoc linear RGB decoder and record
foreground reconstruction MSE. Foreground mask includes every nonwhite pixel,
including the pusher and target, and is not a block-only segmentation.

## Reporting and limits

Artifacts under `C7/contact_diagnostics/`: raw replay archives, immutable run
protocol, auxiliary heads, per-window records, phase/horizon summary, report and
first-contact plots with sample counts. The smoke output is separate and excluded.
First-contact event curves exclude replays already touching at initialization;
three-frame history requirements cause unequal available samples at offsets.

Phase-level errors are descriptive: motion magnitude, action magnitude, contact
impulse and sample composition differ across phases. Adjacent windows are correlated.
Compare with the recorded persistence, action and motion diagnostics rather than
inferring a contact effect solely from raw MSE. No causal claim of contour reliance,
contact failure, or successful control follows from a blurry reconstruction alone.
