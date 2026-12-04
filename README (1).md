# Amazon Ergo — Technical Stack, Drawbacks & Benchmarks

Research date: 4 December 2026. This README documents publicly verified components, not Amazon's complete private training stack. No model inference or benchmarks were run for this report.

## 1. Model overview

Amazon FMR released Ergo on 1 December 2026 for coding and agent workflows. Its MoE transformer has 1.1T total parameters, with 55B active per token. Context capacity is 1,048,576 tokens; maximum generation is 131,072 tokens. Knowledge cutoff: June 2026. [1]

| Checkpoint | Download |
|---|---:|
| Amazon-FMR/Ergo — MXFP4 | 626 GB |
| Amazon-FMR/Ergo-mxfp8 — MXFP8 | 1.17 TB |
| Amazon-FMR/Ergo-bf16 — BF16 | 2.22 TB |

Transformers inference/fine-tuning should use BF16. Recommended sampling: temperature 1.0 and top_p 0.99. The custom Amazon Ergo Open-Weights License permits commercial use subject to its terms; do not assume an MIT/Apache license. [1]

## 2. Technical stack

### Architecture and configuration

| Component | Verified detail |
|---|---|
| Model class | ErgoForCausalLM |
| Hidden dimension | 8,192 |
| Attention head dimension | 128 |
| Local attention window | 512 tokens |
| Global attention frequency | Every fourth layer |
| Expert intermediate dimension | 4,096 |
| First dense intermediate dimension | 32,768 |

Source: released configuration. [5]

The vLLM implementation describes 64 layers, a 262,144-token vocabulary, 64 query heads and 8 KV heads. Experts use ReLU², with 256 routed experts, top-8 routing and one shared expert. It describes sigmoid routing, per-expert RMSNorm, QK normalization, local RoPE/global NoPE attention and an FP32 residual stream. [3]

### Serving and integration

| Layer | Components |
|---|---|
| GPU inference | vLLM; tensor/expert parallel execution |
| Packaging | Dedicated Ergo Docker image; nightly support at review time |
| Acceleration | Prefix caching, asynchronous scheduling, optional DSpark speculative decoding |
| Draft model | Amazon-FMR/Ergo-dspark |
| Frontend | Rust or Python |
| Artifact format | Safetensors weights; tokenizer JSON and SentencePiece model |

The vLLM recipe supports hardware-specific H200, GB200, B300 and GB300 configurations. Choose its matching preset; a generic launch command is insufficient evidence that a particular machine can serve Ergo. [3]

SGLang provides an Ergo adapter, OpenAI-compatible chat API, automatic reasoning/tool-call parsing, xgrammar schema constraints and HiCache. Preserve reasoning and tool-call fields in conversation history. Unlike vLLM, its adapter says to leave explicit reasoning/tool parsers unset. [4]

For Trainium3, SGLang documents sglang-neuron, Neuron SDK 2.33.0, prepacked weights, and optional prefill/decode separation using NIXL over EFA. Ergo support requires a source revision at review time. Its example uses one trn3.48xlarge and 128 tensor-parallel ranks. [4]

### Training and managed infrastructure

Amazon reports AWS GPU pretraining, mixed-accelerator post-training including Trainium, and 96% pretraining goodput. Bedrock serving uses Trainium3; preview Turbo uses Trainium3SR. [2]

**Not established by the reviewed material:** complete training framework, optimizer recipe, dataset mixture, training-token total, GPU count, full training cost or a reproducible end-to-end training pipeline. Do not present assumed PyTorch, DeepSpeed, Megatron, Kubernetes or LangChain usage as Amazon's confirmed internal stack.

### Suggested application stack — engineering recommendation

These are proposed application components, not model internals:

| Need | Suggested component |
|---|---|
| Client | Python or TypeScript HTTP client |
| Model endpoint | Managed endpoint or hardware-matched self-hosted server |
| Agent execution | Isolated process/container with controlled filesystem access |
| Code tools | Git, compiler, test runner and repository search |
| Observability | Request timings, token usage, tool traces and test outcomes |
| Optional retrieval | Repository indexing only when workload requires it |

The model proposes tool calls; your application must execute them and return results. Weights alone do not provide a complete autonomous coding environment.

## 3. Reported benchmarks

Selected comparisons from Amazon's launch table. Higher is better; metrics differ by row. These are published results, not measurements made for this README. [2]

| Benchmark / metric | Ergo | Kimi K3.1 Pro | GLM 5.3 |
|---|---:|---:|---:|
| FMR AI SWE / pass@1 | 65.4 | 58.6 | 44.3 |
| FMR Ultra Long Horizon / pass@1 | 20.5 | 13.1 | 9.7 |
| FMR Code Quality / rubric | 32.1 | 28.1 | 19.7 |
| DeepSWE / pass@1 | 74.2 | 77.9 | 69.5 |
| FrontierSWE v2 / score | 31.5 | 29.3 | 30.2† |
| Terminal-Bench 4.0 / pass@1 | 46.2 | 63.3 | 36.9 |
| ProgramBench / almost resolved | 23.5 | 24.1 | 14.8 |
| Terminal-Bench Science 0.1 / pass@1 | 21.3 | 35.7 | 5.7† |
| FrontierML / score | 24.5 | 29.6† | 19.6† |
| AutomationBench-AA / AA score | 70.0† | 73.3† | 62.2† |
| GDPval-AA 1.0 / weighted | 86.2 | 89.0 | 87.4 |
| Briefcase-AA 1.1 / Elo | 1615† | 1672† | 1498† |

† Amazon identifies these as external leaderboard results; other cells are Amazon runs. FMR is internal. [2]

### Interpretation

Do not average these columns: Elo, rubric scores and task-success metrics have different meanings. A public benchmark name does not make every submitted result independently reproduced. Inspect harness, agent scaffold, tool permissions, model revision, reasoning budget and stopping criteria before comparing deployments.

The selected table supports a workload-dependent decision, not a claim that Ergo wins every category. Internal results should be supplemented with your own held-out tasks.

### Speed and cost

Amazon advertises over 400 output tokens/second, or 2,200 in preview Turbo. These are provider claims, not local guarantees. [1]

Advertised Bedrock rates per million tokens: input $1, cached input $0.03, output $3. [1]

Example calculation, assuming these rates apply: 100,000 uncached input tokens plus 20,000 output tokens costs $0.16, excluding tools and other infrastructure. Treat retries and reasoning output as part of the budget; verify actual billed usage.

## 4. Drawbacks and practical implications

**Documented limitations:** text-only input, fixed reasoning effort, weaker first-attempt performance than the strongest closed models, narrower coding focus, incorrect outputs and training-related biases. [1]

**Reasoning caveat:** SGLang documents a request-level thinking=false template option, while the model card describes always-on reasoning. Treat this as backend-specific behavior, not proof of a universally supported non-reasoning mode; validate output and quality. [4]

**Engineering implications and assessments:**

1. **Large deployment footprint.** Active parameters describe per-token computation, not the total weights that must be stored. Do not size memory as though this were a standalone 55B dense checkpoint.
2. **Additional memory overhead.** Weight download size excludes KV cache, activations, runtime buffers and parallel communication overhead. A checkpoint fitting on disk does not establish that it fits accelerator memory.
3. **Long-context tradeoffs.** Advertised context capacity does not guarantee retrieval accuracy across every position, low prompt-processing latency or high concurrency.
4. **Operational complexity.** Parallel serving, accelerator-specific kernels and early runtime support increase setup and maintenance effort. Pin tested versions and container digests.
5. **Task failures compound.** A coding agent can pass individual steps yet fail a multi-stage task. Validate the final artifact with independent tests.
6. **Tools determine capability.** Browser access, repository access and command execution depend on your application. Text-only models cannot inspect screenshots without an external conversion path.
7. **Fine-tuning needs separate planning.** Loading a checkpoint does not imply sufficient memory for training; gradients, optimizer state and training activations add requirements.
8. **Performance portability is limited.** Quantization, speculative decoding, batching and hardware can change quality or speed. Benchmark the exact deployment you intend to use.

## 5. Practical benchmarking plan

This is a proposed protocol, not an executed benchmark.

### Freeze the experiment

Record model commit, precision, tokenizer/chat template, server image digest, accelerator count/memory, parallel layout, context limit and client version. Keep task set, tools, test environment, prompts and token/time budgets identical across models.

Use held-out repository tasks with executable acceptance criteria. Keep infrastructure failures separate from incorrect model responses. Use repeated trials when estimating stochastic variation, and report confidence intervals where feasible.

### Measure quality and serving performance separately

| Measurement | What to record |
|---|---|
| Task success | Tasks passing all acceptance tests / attempted tasks |
| First-attempt success | Success without an additional independent retry |
| Regression rate | Previously passing tests broken by the change |
| Tool correctness | Invalid arguments, failed execution, unnecessary calls |
| Time to first token | Request start to first streamed token |
| Generation speed | Output tokens divided by generation duration |
| End-to-end latency | Full task time including tool execution and retries |
| Throughput | Completed requests/tasks per unit time at stated concurrency |
| Memory | Peak accelerator and host memory |
| Cost per success | Total experiment cost / successful tasks |

Test short, medium and long inputs independently. Increase concurrent requests gradually, recording p50/p95 latency and failure rate. Separate cold startup, cold prompt processing and warm prefix-cache measurements. Do not compare single-request token speed with aggregate server throughput.

### Suggested results file

```csv
model_revision,precision,hardware,concurrency,input_tokens,output_tokens,ttft_ms,total_ms,task_success,cost_usd
```

Leave results empty until measured. Save task-level logs and acceptance-test results alongside aggregate scores. For self-hosting, include accelerator rental and idle capacity in cost accounting.

## 6. Deployment decision

For initial evaluation, use an accessible hosted endpoint and a small representative task set. For self-hosting, first select a documented hardware/runtime combination and calculate memory headroom. For a normal personal computer, use it as the API client rather than assuming it can host the official checkpoint.

Choose Ergo only after its task success, latency and cost meet your own requirements. Benchmark results are evidence for investigation, not a substitute for deployment testing.

## Sources

1. [Amazon Ergo model card](https://huggingface.co/Amazon-FMR/Ergo)
2. [Amazon launch announcement and benchmark comparison](https://www.aboutamazon.com/amazon-ergo)
3. [Official vLLM Ergo serving recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo)
4. [Official SGLang Ergo deployment guide](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo)
5. [Released model configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json)

Sources accessed 4 December 2026. Mutable documentation, prices and runtime support may change.

