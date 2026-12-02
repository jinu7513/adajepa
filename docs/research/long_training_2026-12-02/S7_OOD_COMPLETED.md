# D7 / S7 / C7 — matched SNP and real L deployment

Updated: 2026-12-02T13:36:24.416307-05:00

Epoch5, CEM200 candidates/top30/10 iterations, adaptive ON (predictor last block+LN; frozen encoder),50 paired tasks, seed100, horizon25,max20 replans. SNP1/SNP5 settings apply to salt and pepper separately. L changes actual geometry and dynamics.

|Model|SNP1|SNP5|Real L|
|---|---:|---:|---:|
|D7|40/50 (80%)|38/50 (76%)|39/50 (78%)|
|S7|41/50 (82%)|34/50 (68%)|39/50 (78%)|
|C7|41/50 (82%)|37/50 (74%)|37/50 (74%)|

S7 completed: 3/3. References are reused only after checkpoint/target completion checks. One encoder training seed; these tasks are not seed replication.
