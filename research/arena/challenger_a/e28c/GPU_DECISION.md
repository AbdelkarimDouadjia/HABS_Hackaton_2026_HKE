# GPU decision (PROJECT OMEGA, 2026-12-05): stop GPU work

**Decision:** no GPU job will be launched. GPU work stops here.

## Why

The mission allows a GPU job only for a question that is genuinely distinct, frozen and compact, *and* whose CUDA
execution can be verified. No current question meets all four conditions.

| Candidate question | Distinct? | Needs a GPU? | Verdict |
|---|---|---|---|
| E28C nested evidence-use policy | yes (decision-level, nested) | no: ridge-logistic builds and weighted ridge value models; E27C's whole analysis took 12.3 s on CPU | CPU job |
| Larger learned temporal encoders (CBraMod or EEGNet variants) on body physiology | no: E24C, E26C and E27C already exclude a ≥1-pt ordering gain for static, temporal and order-sensitive physiology at this horizon | would need a GPU | rejected: an outcome-driven search over architectures after three exclusions |
| GPU re-run of an earlier campaign "to verify CUDA" | no new scientific question | yes | rejected: "Do not launch solely to increase workflow counts" |

## Facts

- **Budget:** 2.1 of 40 team GPU-hours used, as reported after the E27C run. No GPU-hours are needed for E28C.
- **Hardware:** every receipt so far records `device: cpu`. The E27C probe saw an NVIDIA H100 NVL with CUDA visible,
  but the computation ran on CPU. **No CUDA or H100 usage is claimed** for any result.
- **Reopening:** a future GPU question would need its own freeze, a CUDA-execution proof (a device-side computation
  recorded in the receipt), independent acceptance, and fresh owner approval.
