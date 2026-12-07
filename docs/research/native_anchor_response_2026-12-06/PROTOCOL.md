> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Native goal-cost anchor/response diagnostic protocol

Existing joint seed0/epoch5 D7/S7/C7; H1/H3; default/red;15 matched starts and32 candidate branches. Reuse only hashed live-shape-color-v2 banks and audited endpoint caches. No inference, training, GPU admission, queue changes or deployment. D0 remains the deployment baseline but lacks this audited candidate cache.

Primary costs: visual squared distance (384-coordinate mean); proprio squared distance (10-coordinate mean); full native endpoint cost = visual mean + proprio mean. Action embeddings are excluded. Same-appearance encoded goal stays fixed. These are native endpoint rescoring diagnostics, not the full CEM rollout objective/deployment.

For reference b, actual endpoint y_b and prediction p_b, A=p_i; B=y_b+(p_i-p_b); C=p_b+(y_i-y_b); D=y_i. Evaluate all32 reference candidates, plus candidate centroid as a reference-free sensitivity. H1 ranks32 candidates. H3 ranks candidates1–31, excluding exact-goal candidate0; the main reference-average also excludes0. Report reference0 separately because it is exceptionally privileged in H3. A and D must be invariant to reference choice. B/C/D use actual outcomes and are oracle diagnostics.

Report native-cost regret (normalized by actual candidate cost range), physical combined-pose regret and strict pairwise inversions, with predicted ties receiving half-disagreement in a separate metric. Top1 and top5 selection distribute weights uniformly across threshold ties. D has zero native regret by construction; it need not have zero physical regret.

For r_i=y_i-y_b, q_i=p_i-p_b, e=p_b-y_b: pairwise cost error decomposes into anchor2 e·(r_i-r_j), response from cost(B)-cost(D), and interaction2 e·[(q_i-r_i)-(q_j-r_j)]. Check the signed sum equals A-D pairwise error. Report each term RMS normalized by actual pairwise-cost RMS, separately from weighted anchor norm. RMS terms are not additive causal shares.

First average reference sensitivities within each start, then bootstrap15 starts with10000 shared resamples; candidates/references are not independent samples. Main contrasts are B-A and C-A, lower regret better, and factorial interaction A-B-C+D. No significance screening or red-selected references/hyperparameters.

Goal geometry compares g-source across matched default/red states, using cosine, norm ratio, symmetric relative error and actual endpoint-to-goal cost ordering. An auxiliary fixed ridge canonicalization maps paired TRAIN(default,blue,green) features toward default features, alpha1 with one default-RMS scale; apply the same fitted map to both appearance relations. This is a potentially rank-deficient projection, not a proven invertible red alignment or a native-cost correction. No red fitting/selection. Raw native costs remain the primary analysis.
