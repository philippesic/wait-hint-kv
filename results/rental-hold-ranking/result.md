# Hold ranking barely mattered on vLLM's CPU offload tier: remaining time to return, a fixed priority and oldest-first stayed within 0.4 points

2026-12-07 · current · negative

With exact per-hold return times, a 2 GiB CPU pool and the 40% long-wait agent mix, changing only which held session loses protection first moved recompute on hinting sessions' returns by at most 0.4 points: seed 33003 recomputed 15.48% with remaining time to return, 15.48% with a priority fixed from the wait and 15.33% oldest-first; seed 33001 recomputed 9.81%, 10.05% and 10.21%. The rankings made different choices (27-93 displacements and 393-824 lost-protection evictions per cell) but lost about the same returns. The pre-registered early gate (stop if every difference is under 1 point on both seeds) stopped the run before seeds 33002, 33004 and 33005. The earlier candidate result also never used per-hold timing: it sent one median per wait type, so every CPU hold carried 135 s and its expected-return ranking reduced to keep-oldest until overdue. Together this does not support asking for a separate expected-return field to order retained KV; the earlier gain came from skipping short waits, early release and the bounded hold, not from ranking.

![Recomputed share of reusable prefix, hinting sessions (%)](chart.svg)

2 GiB CPU pool, long-wait mix, exact return times, one observation per point, no intervals. Lower is better. Remaining = time left to expected return; priority = fixed from the wait; oldest = oldest finish loses protection first.

## Scope

Rented RTX 2080 Ti (vast.ai, driver 595.112.07, Ubuntu 24.04 container), Qwen2.5-7B-Instruct-AWQ fp16 KV with weights byte-identical to the native host, 55,296 GPU KV tokens, vLLM 0.34.0rc1.dev465+ge9281bd93 with the post-response patch, 6 running requests, 9 sessions, 2 GiB CPU pool, long-wait mix, oracle information, LRU base. Arms oracle-gpu-lru, oracle-gpu-priority-lru and oracle-gpu-age-lru differ only in the ranking used for displacement, yield and re-admission (CPU fixtures pass). Admission a4 verified byte-identical restore and the same cached boundary. Six cells, all complete, no failures, no material interference, every advice message accepted.

## Limits

Two seeds with single observations, no intervals; the early gate was designed to stop on small differences, so a difference below about 1 point on other seeds is not excluded. One model, one GPU type, LRU base, one pool size, exact information only; tool-type information makes all long holds equal, so ranking cannot differ there. Rental host not pooled with native runs (rental 15.5% versus native 13.7% for the same arm and seed 33003). Host swappiness was 60 (container read-only); no swap growth occurred. GPU-tier retention and very different hold sizes were not tested.

## Decision

Discard the expected-return field as a ranking requirement for the CPU tier; keep the ranking variants (AdvisedGpuPriorityLRU, AdvisedGpuAgeLRU) and the rental campaign for reproduction. Upstream framing: one retained class under LRU (#69888) loses little to timing-aware ranking here; what mattered in our earlier result was skipping waits the GPU keeps, releasing finished, one-off and compacted KV, and bounding holds. Correct the #69888 and #52113 comments accordingly.

## Sources

- [results/rental-hold-ranking/evidence.json](../sources/482ae35b8554b47ac6c847413542c5cd7efad4b753c98248e634a0135688ec59.json)

Exact source hashes and figure inputs: [result.json](result.json).
