# Design and evaluation

How the engine re-shards Gemma 4 12B between pipeline-parallel (PP) prefill and
tensor-parallel (TP) decode on two unequal GPUs, and what that buys against vLLM. The
individual decisions, with the alternatives considered, are in
[Architecture_Decision_Records.md](Architecture_Decision_Records.md). Every number here
comes from the raw files in [`results/`](../results/README.md) and can be regenerated with
`evaluation/make_tables.py` and `evaluation/make_figures.py`.

## 1. Problem

LLM inference has two phases with opposite needs. **Prefill** processes thousands of prompt
tokens at once; it is bound by compute and, under TP, by the all-reduce after every layer.
**Decode** produces one token per sequence per step; it is bound by reading the weights, and
PP makes it worse because each stage holds fewer sequences and reads its weights once per
micro-batch.

On the machine used here this is measurable: vLLM's PP2 prefills 29% faster than its TP2
(3700 vs 2870 tokens/s), yet TP2 is vLLM's best layout end to end at every concurrency,
because decode dominates. A server that fixes one layout leaves one phase in the wrong one.

[Seesaw](https://arxiv.org/abs/2503.06433) (Su et al., 2025) switches layout at every phase
change: prefill in PP, re-shard weights and KV cache, decode in TP. To make each switch serve
many sequences it buffers prefilled KV in CPU memory and switches only when that buffer is
full or empty. It reports up to 1.78× (1.36× on average) over vLLM on 4 to 8 GPU nodes with
large host memory.

### This machine

| Part | Value |
|---|---|
| GPU0 | NVIDIA RTX A5000, SM 8.6, 24 GB, 230 W |
| GPU1 | NVIDIA RTX PRO 4000 Blackwell, SM 12.0, 24 GB, **70 W cap** |
| Link | Different CPU sockets, no peer-to-peer; NCCL through `/dev/shm`: all-reduce 4.3 GB/s, one-way send 18 GB/s, two-way exchange 8.4 GB/s each way |
| Host | 15 GB RAM; Ubuntu 22.04, NVIDIA driver 595.91.07 |
| Model | `google/gemma-4-12B-it`, bf16, 23.9 GB, 48 layers (40 sliding-window, 8 full attention with one KV head of dimension 512), vocabulary 262144 |
| Software | vLLM 0.31.0, PyTorch 2.13 (CUDA 13.0), Triton 3.7.1, NCCL 2.29.7, Python 3.12 |

Three consequences shape the design. The model does not fit in host RAM, so the paper's way
of re-sharding (reloading shards from a CPU copy) is impossible. The paper's CPU KV buffer
would hold only 10 to 15 sequences. And GPU1 runs at about half of GPU0's clock under load,
so an even PP split leaves GPU0 waiting.

## 2. Architecture

```mermaid
flowchart LR
  C[Client<br/>vllm bench serve, any OpenAI client] -->|HTTP /v1/completions| S
  subgraph API process
    S[FastAPI server<br/>tokenise, stream] --> Q[Scheduler<br/>rounds, switch policy]
  end
  Q -->|commands| W0
  Q -->|commands| W1
  W0[Worker 0, GPU0<br/>RTX A5000] <-->|"NCCL: TP all-reduce,<br/>PP activations, re-shard"| W1[Worker 1, GPU1<br/>RTX PRO 4000, 70 W]
  W0 -->|tokens| Q
  W1 -->|tokens| Q
```

The two workers receive the same commands in the same order, so every collective lines up.
One NCCL communicator carries all traffic between the GPUs. The engine is about 1500 lines of
Python in [`seesaw/`](../seesaw/); attention and KV-cache writes call vLLM's Triton kernels,
which already handle Gemma 4's 512-wide heads and sliding window on both GPU generations.

| Module | Role |
|---|---|
| `server.py` | HTTP API: `/v1/completions` (streaming and not), `/v1/models`, `/health`, `/version`, `/metrics`; validates and tokenises requests, streams tokens |
| `scheduler.py` | Rounds: admits requests into 32 KV slots, decides PP or TP, sends commands, routes tokens back |
| `worker.py` | One process per GPU; executes commands, runs decode loops without a round trip per step |
| `engine.py` | Chunked prefill (TP or PP), TP decode with CUDA graphs, pipelined PP decode, split embedding |
| `reshard.py` | PP ↔ TP exchange of weights and KV; KV parking |
| `kv_cache.py` | Slots and block tables: linear for full-attention layers, a ring of 65 blocks for sliding layers |
| `model/` | Gemma 4 on half-tensors |
| `loader.py` | Loads each half-tensor slice by slice from safetensors, with no full copy in RAM |

There is no persistent state. The server has no authentication or TLS and listens on all
interfaces, like vLLM's by default: run it on a trusted network.

## 3. Half-tensors and re-sharding

Every layer's weights and KV cache are stored as the two halves TP needs, `h0` and `h1`, in
both layouts:

| Layout | GPU0 | GPU1 |
|---|---|---|
| PP, 28/20 | layers 0 to 27, both halves | layers 28 to 47, both halves |
| TP | first half of all 48 layers | second half of all 48 layers |

A TP layer computes `f_h0(x) + f_h1(x)`, with the sum done by all-reduce; a PP stage that
holds both halves computes both and adds them locally. There is one forward path, and a
switch only exchanges whole tensors: no slicing, no repacking, nothing allocated. Each layer
GPU1 gives up is paired with a layer of the same type GPU0 gives up, so they swap in place,
over NCCL send/receive in pieces of at most 64 MB. Gemma 4's full-attention layers have a
single KV head, which cannot be split, so their K/V projection and cache are replicated and
only the query and output projections are halved.

With 32 sequences, switching into PP takes 0.7 s and back to TP 1.2 s (the way back also moves
the KV cache): about 2.5% of a round with 512 output tokens.

## 4. Fitting the faster split

GPU1 is the slow PP stage, so giving GPU0 more layers speeds up prefill:

| PP prefill, 32 × 6144 tokens | tokens/s |
|---|---|
| 24/24 (engine, before fusion) | 3570 |
| 26/22 (fused) | 4060 |
| **28/20 (fused, lean)** | **4523** |
| vLLM PP2 24/24 / 28/20 | 3700 / 4400 |

But GPU0 is also where memory runs out. At 28/20 its 28 layers pair with GPU1's 20 for the
swap; the 8 unpaired layers keep a spare copy of their second half on GPU0, which left room
for only 24 sequences. Two changes, together called *lean*, free about 1.9 GB:

- **KV parking.** As each sequence finishes prefill, the unpaired layers' second-half KV is
  sent to GPU1, where TP needs it anyway. GPU0 keeps only a small staging pool (233 blocks
  instead of 2338), and the switch has that KV already in place.
- **Split embedding.** GPU0 keeps half of the 262144-row embedding table (0.94 GB instead of
  1.88 GB). TP looks tokens up vocabulary-parallel with one all-reduce, which is exact; in PP,
  GPU0 reads the other rows from host RAM.

GPU0 after switching to PP with 32 sequences (`bench/mem_breakdown.py`):

| 28/20 lean | GB |
|---|---|
| Embedding (half the rows) | 0.94 |
| Layer weights held | 11.84 |
| Full-attention KV | 3.52 |
| Sliding-window KV, incl. staging | 5.82 |
| **Free, of 23.55** | **0.79** |
| *For comparison: 26/22 not lean / 26/22 lean / 28/20 not lean* | *0.37 / 1.22 / does not fit* |

The other GPU's spare memory takes the role of the paper's CPU tier.

## 5. Scheduling

Without a CPU buffer, the GPU's 32 slots are the buffer. A round:

1. admits waiting requests into free slots;
2. with 4 or more, switches to PP and prefills them, admitting more while slots are free;
3. switches to TP when the slots are full or nothing is waiting;
4. decodes the whole batch to the end, frees the slots, and starts again.

A measured round at 28/20, 32 requests of 6144 + 512 tokens:

| Switch into PP | PP prefill | Switch to TP | TP decode | Total |
|---|---|---|---|---|
| 0.7 s | 44.5 s | 1.2 s | 30.1 s | 76.5 s |

This is what the paper calls decode-prioritising scheduling. With fewer than 4 requests the
round stays in TP: the two switches cost 1.25 to 1.9 s, and PP saves about 0.6 s of prefill
per 6144-token request, so switching breaks even at 2 to 3 requests.

## 6. Per-step cost

Any gap between this engine and vLLM would show up as a loss unrelated to re-sharding, so
decode copies what vLLM does: CUDA graphs, NCCL called directly on the compute stream, merged
QKV and gate/up projections, and torch.compile on the small operations between GEMMs.

| TP decode step (ms), batch | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| First version | 63 | | | 52 | 65 |
| + CUDA graphs, direct NCCL | 38.2 | 40.5 | 44.4 | 52.0 | 64.2 |
| **+ fusion (final)** | **33.8** | 35.8 | 39.2 | 45.7 | **58.0** |
| vLLM TP2 | 34 | | | | ≈ 70 |

TP prefill runs at 2900 tokens/s against vLLM's 2870.

## 7. Evaluation

**Workload.** `vllm bench serve` 0.31.0 against `/v1/completions`, random token ids (seed 0,
so every run sends the same requests), input exactly 6144 tokens, output exactly 512 or 1024
(`--random-range-ratio 0 --ignore-eos`). Concurrency 1 to 128, 10 × c requests per level,
after a 20-request warm-up. A level counts only if every request succeeds. GPU clocks and
power are logged every 5 s.

**Configurations.** vLLM 0.31.0 TP2 and PP2 (bf16, prefix caching off); Seesaw at 28/20 lean
(final) and 26/22; and, as controls, this engine fixed in TP and fixed in PP at 26/22, which
separate the effect of re-sharding from differences between the engines.

### Throughput

Total (input + output) tokens/s; every level of every configuration completed with 0 failed
requests.

| c | vLLM TP2 | vLLM PP2 | Own TP | Own PP | Seesaw 26/22 | **Seesaw 28/20** | ÷ TP2 |
|---|---|---|---|---|---|---|---|
| **512 output tokens** | | | | | | | |
| 1 | 338 | 236 | 333 | 226 | 333 | 333 | 0.98 |
| 2 | 598 | 439 | 591 | 354 | 590 | 588 | 0.98 |
| 4 | 982 | 632 | 968 | 651 | 995 | 1014 | 1.03 |
| 8 | 1426 | 1063 | 1409 | 1106 | 1535 | 1582 | 1.11 |
| 16 | 1843 | 1630 | 1828 | 1680 | 2116 | 2205 | 1.20 |
| 32 | 2091 | 2069 | 2157 | 2278 | 2622 | **2751** | **1.32** |
| 64 | 2116 | 2067 | 2168 | 2296 | 2638 | **2772** | **1.31** |
| 128 | 2116 | 2063 | 2171 | 2296 | 2639 | **2770** | **1.31** |
| **1024 output tokens** | | | | | | | |
| 1 | 192 | 131 | 190 | 126 | 190 | 190 | 0.99 |
| 2 | 356 | 251 | 354 | 200 | 354 | 353 | 0.99 |
| 4 | 625 | 370 | 622 | 382 | 632 | 639 | 1.02 |
| 8 | 991 | 661 | 986 | 687 | 1041 | 1060 | 1.07 |
| 16 | 1398 | 1092 | 1396 | 1126 | 1545 | 1587 | 1.14 |
| 32 | 1661 | 1553 | 1776 | 1665 | 2059 | **2125** | **1.28** |
| 64 | 1681 | 1543 | 1786 | 1675 | 2073 | **2144** | **1.28** |
| 128 | 1681 | 1538 | 1787 | 1676 | 2070 | **2142** | **1.27** |

![Throughput against concurrency for all configurations](figures/throughput.png)

vLLM TP2 is the best vLLM layout at every level. Seesaw at 28/20 overtakes it from 4
concurrent requests and reaches 1.31× (512 output tokens) and 1.27 to 1.28× (1024) from 32
up. Throughput is flat from 32 because the engine has 32 slots. The gain is smaller with
longer outputs because decode, which runs in TP in both systems, is a larger share of the
work. Below 4 requests the engine never switches and is the TP mode: 0.98 to 0.99 of vLLM.

![Seesaw throughput divided by the better vLLM layout at each concurrency](figures/speedup.png)

### Where the gain comes from

Fixed in TP, this engine reaches 0.99 to 1.07× vLLM TP2; fixed in PP, 0.80 to 1.11× vLLM
PP2. It is on par with vLLM, so the gain is not from a faster engine. Re-sharding over the
engine's own fixed layouts at the same split is worth 1.16 to 1.22× over TP and 1.15 to 1.24×
over PP at c ≥ 32. Each design step, at c = 64:

![Seesaw ÷ vLLM TP2 at c = 64 by build: 24/24, 26/22, 26/22 with fusion, 28/20 lean](figures/progression.png)

GPU1 draws its 70 W cap in every busy sample, and its clock drops to about 950 MHz for part
of every round while GPU0 holds 1500 to 1830 MHz. That imbalance is why the uneven split
helps.

![SM clock of both GPUs during 20 minutes of the final run](figures/gpu_clocks.png)

### Latency

![Median time to first token, 512 output tokens](figures/ttft.png)

| c | TTFT TP2 (s) | TTFT Seesaw (s) | TPOT TP2 (ms) | TPOT Seesaw (ms) |
|---|---|---|---|---|
| 1 | 2.2 | 2.4 | 34.2 | 34.4 |
| 8 | 5.0 | 7.7 | 62.9 | 50.7 |
| 16 | 5.0 | 13.4 | 102.3 | 68.3 |
| 32 | 15.5 | 24.5 | 159.3 | 103.1 |
| 128 | 329.3 | 252.6 | 161.5 | 103.2 |

The cost of rounds: a request that arrives while a batch decodes waits for the round to end,
so median time to first token is worse than vLLM's at every concurrency up to 32. From 64,
queueing dominates and the higher throughput gives the lowest TTFT. Time per output token is
lower than TP2's from 4 requests up, because decode never shares a step with prefill.

### Correctness

The full model does not fit in 15 GB of host RAM, so the reference is vLLM's own greedy output
(`tests/golden/golden.json`: six prompts of 5 to 6144 tokens, 64 tokens each) and, for the
first six layers, transformers. The model tests are teacher-forced on vLLM's tokens and
compare log-probabilities, because bf16 rounding flips near-ties and one flip would change
every later token.

| Test | Result |
|---|---|
| `test_layers_vs_hf` (6 layers vs transformers, each GPU) | 0.84% relative error, below the 0.93 to 1.01% bf16 rounding floor |
| `test_tp_golden` tp, pp, tp-lean | mean log-prob error per case 0.002 to 0.116; 0 to 4 of 64 greedy picks differ |
| `test_pp_decode` 26 (pipelined PP) | mean error 0.009 to 0.055 |
| `test_reshard` 24, 26, 28 lean (PP prefill, switch, TP decode, back, twice) | mean error 0.008 to 0.025, identical in both rounds and with or without parking |
| `test_scheduler` (no GPU) | 7 switch-policy cases pass |
| `test_server_e2e` (HTTP, 28/20 server) | a new chat-format question answered (“… is **Mars**.”); streaming equals non-streaming; 5 malformed requests refused with 400; 40 concurrent requests over 32 slots complete |

Outputs of these runs are in [`results/tests/`](../results/tests/).

Free-running over HTTP, greedy output matches vLLM's 64 tokens exactly for 1 of the 6
reference prompts and diverges at the first near-tie on the others, as the teacher-forced flips
predict. After the two long prompts even the first token differs; this engine's own output
moves as much when only the prefill chunk size changes, so it is attributed to bf16 rounding,
but that is not proven.

### Failures and edge cases met

- **A malformed request crashed the engine.** A prompt sent as a list of strings reached both
  GPU workers and took the server down. The server now validates prompts and `max_tokens`
  and answers 400; `test_server_e2e` checks it keeps serving.
- **One failed request** of 1280 in an early run, a race with the HTTP server's 5 s
  keep-alive. Fixed with a 600 s keep-alive; the rerun completed 1280/1280.
- **Out of memory in the first switch** at 26/22 with 32 sequences; fixed by moving KV in
  pieces of at most 64 MB and emptying the allocator cache first.
- **Allocator warnings** (`expandable_segments: memory mapping failed`) appear because GPU0
  runs within 0.8 GB of full. The allocator retries; no request failed.
- **Prompts without the chat template** produce junk under greedy decoding, from vLLM as well.
- **Network drops** between the benchmark client and the GPU machine aborted one level twice
  during the final sweep. Reruns matched the interrupted series within 0.1%.

Not measured: variable output lengths, repeated runs of every level (run-to-run spread was
estimated from reruns: 0.04 to 0.05%), other GPU pairs, prompts longer than 7200 tokens,
and the paper's CPU KV buffer.

## 8. Limitations and next steps

- Rounds, not continuous batching: slower first token up to 32 concurrent requests.
- Fixed-length benchmark: with variable output lengths, finished sequences would leave slots
  idle until the round ends.
- No CPU KV buffer: one switch serves at most 32 sequences.
- End-of-sequence and stop strings are ignored, and a disconnected client does not cancel its
  request.
- One model (Gemma 4 12B, text), exactly two GPUs, a split tuned for this pair.

Planned work, in order, is tracked in the issues:
[#1 stop at EOS and cancel on disconnect](https://github.com/garg-tech/seesaw/issues/1),
[#2 benchmark variable output lengths](https://github.com/garg-tech/seesaw/issues/2),
[#3 refill the decode batch from the queue](https://github.com/garg-tech/seesaw/issues/3),
[#4 overlap the re-shard with decode](https://github.com/garg-tech/seesaw/issues/4),
[#5 tiered CPU KV buffer](https://github.com/garg-tech/seesaw/issues/5).

## References

- Q. Su et al., *Seesaw: High-throughput LLM Inference via Model Re-sharding*, arXiv:2503.06433, 2025.
- W. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM), SOSP 2023.
- G.-I. Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022.
- M. Shoeybi et al., *Megatron-LM*, arXiv:1909.08053, 2019.
- Y. Huang et al., *GPipe*, NeurIPS 2019.
- A. Agrawal et al., *Sarathi-Serve*, OSDI 2024.
- Y. Zhong et al., *DistServe*, OSDI 2024.
