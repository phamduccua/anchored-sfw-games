# Matched anchor × update experiment (fixed before seeing results)

Date: 2026-12-07. The original v3 attribution study is complete but compares
independently tuned methods. This additional study uses identical settings for
each paired FW versus projected normalized Adam comparison.

The grid, fresh seeds, primary cells and estimand were fixed before the first
matched run. The wording clarifying divergent sampled actions and the fact
that the FW update includes convex pull to the centre was added during the
manuscript audit; it did not change a job or an analysis choice.

- One-shot A_beta with beta 1, 2, 5; last-layer gain 0.01 and 2.
- Radius R in {0.5, 2, 5}; centre in {0, initial weights}; update in {FW,
  projected normalized Adam}; gamma_t in {1/(t+1), 1/t}.
- Ten fresh seeds 21–30, 2000 updates, four sampled opponent actions per step.
- No hyperparameter tuning or post hoc selection. Primary cells: gain 0.01,
  R=2, gamma_t=1/(t+1), all beta values. All other cells are sensitivity checks.
- Both updates use the same rule for computing Adam-preconditioned loss-gradient
  directions, radius,
  centre, schedule, network and random seed. Both first project
  the common initial weights to the selected ball, as in the original SGFW
  implementation. The projected update then takes a normalized step of length
  gamma_t R and projects back; FW contracts toward the LMO point with gamma_t.
  The sampled actions, gradients and Adam moments can diverge after the
  trajectories split because the policies change.
- Record NashConv before and after the initial projection, at steps 1, 10, 100,
  500, 2000. The anchor contrast includes the effect of initial projection;
  it is not interpreted as an isolated decay coefficient. The within-anchor
  update contrast is matched. For gamma_t=1/t, the first FW step erases the
  post-projection iterate; gamma_t=1/(t+1) checks this mechanism.
- Primary estimand: paired per-seed difference in final exact NashConv, FW minus
  projected update, for each centre and beta. Report IQM and percentile bootstrap
  confidence interval of the paired differences; negative favours FW. Report
  anchor differences descriptively and inspect the update × centre interaction.
- No superiority, equivalence or causal mediation claim from CI overlap alone.
  The update factor includes FW's convex pull to the centre as well as its
  linear-oracle geometry; this experiment does not separate those two pieces.
  The study is one-shot and has no direct MAPPO or Kuhn factorial counterpart.

The output JSONL is append-only, and the script resumes missing jobs.
