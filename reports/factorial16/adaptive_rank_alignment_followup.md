# Adaptive and transition representation followup

User requested2026-11-30:

1. C5/C7 adaptive OFF in CEM default/red with matched ON.
2. C4/C6 adaptive OFF in CEM default/red to compare direct predictors and adaptation gain.
3. D5/D7 rank under the same validation protocol.
4. Rank implementation audit: centering,spectrum definition,sample counts.
5. State/observed-transition/predicted-transition spectra and effective ranks.
6. Physical probes k1,4,8,16,32,64,128,full latent.
7. Cross-color principal angles and paired transition cosine.

Execution mapping:

- `scripts.eval_c4567_adaptive_cem.py` is an extension of the active priority controller `scripts.eval_c5_c7_adaptive_ood.py`. It runs after the user's already-prioritized C5/C7 red,SNP5,L comparisons and before restoring paused general deployment/C6 queues. No active plan.py or training was killed. The controller was restarted while waiting for its predecessor evaluation,with existing evaluation preserved. C7 default OFF is reused from shape_L_study/T/off; C5/C7 red OFF is reused from the OOD priority worker. Only five additional OFF cells are required: C5 default,C4 default/red,C6 default/red. All ON cells already exist.16cells total. Report and paired gain contrasts in `c4567_adaptive_cem/`. All4models cross-window+SIGReg; C4/C6 direct,C5/C7 residual,C6/C7 inverse.
- `scripts.probe_transition_subspaces.py` already completed C4,C5,C6,C7,D6,D7 and waits for D4/D5 epoch5. No different epoch is silently substituted. Existing physical probes include all requested k,plus2/256; the followup CSV selects exactly requested k and full384.
- `scripts.audit_transition_subspaces.py --watch` independently recomputes spectrum entropy from covariance eigvalsh,not original SVD; checks centered/uncentered covariance-rank and singular-rank,actual matrix dimensions,unique physical keys,paired color labels,observed-delta subtraction and train-PCA orthonormality.6available models passed; D4/D5 will be audited after extraction. CPU4threads,nice10. Source features are hashed in each audit result.

Rank audit definitions: state Z=z_t; observed transition=encoded z_(t+1)-z_t; predicted transition=predicted z_(t+1)-z_t,even for direct predictors. These are not prediction errors. Rank summary centers each matrix over samples. Covariance spectrum probability sigma_i²/sum sigma²; erank=exp(-sum p log p). Also provide singular-value probabilities sigma_i/sum sigma_i and uncentered counterparts.270val rows per color,384features => maximum centered empirical matrix rank269.48train trajectories*18windows=864;15val trajectories*18=270. Windows within trajectory share history and are not independent. Readout/PCA fit on train/default only. Previous per-PC-whitening artifact was corrected using common train RMS scaling; original numerical checks and superseded readout outputs remain documented. No new model parameter training.

Alignment: fit a centered validation PCA separately to default and red for state,observed delta,predicted delta. This red fit is diagnostic only,never used for physical probes or planning. At k1,4,8,16,32,64,128,principal angles are arccos(singular values of U_default.T@U_red); save every angle,mean,max,mean cos² affinity and relative boundary eigengaps. Restrict to supported numerical rank (singular > max*1e-6). Full ambient-span angles are trivial and omitted. Same model and same latent coordinates only; no cross-model raw PC comparison. Degenerate eigenvalues can make small-k spans unstable. Paired transition cosine separately compares matched physical transitions; save raw and color-centered versions with zero-norm exclusions. Similar spans do not guarantee same action-dependent trajectories.

Outputs: `transition_subspace_audit/report.md`,per-model results.json,`topk_physical_probes.csv`,`state_transition_spectra.png`; source rank/energy results in `transition_subspaces/`. Model identities and physical-cohort fingerprints are checked. Top-k CSV includes observed/predicted movement,rotation,action R² and contact AUROC. Contact observed-delta readout is retrospective,not a causal forecast. Results are exploratory,one model seed,no top-PC planning.

Validation:8deployment configuration tests (existing OOD6 + new CEM2),9rank/alignment math tests (existing6 + new3). Six actual feature caches passed independent eigenspectrum audits and cross-model cohort equality. Low rank alone cannot explain success: C5 has lower observed rank than C7 but worse physical prediction. Color alignment and retained physical/action information must be considered jointly.
