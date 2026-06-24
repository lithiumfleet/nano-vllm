import os
import time
import json
import statistics as stats
from random import randint, seed

import torch
from nanovllm import LLM, SamplingParams


def run_once(llm, prompt_token_ids, sampling_params):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    try:
        outputs = llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    except (IndexError, RuntimeError, torch.OutOfMemoryError) as e:
        # OOM handling: block manager runs out of memory or CUDA OOM
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        return {
            "status": "OOM",
            "error": str(e),
            "time_s": t1 - t0,
            "peak_alloc_gb": -1,
            "peak_reserved_gb": -1,
            "throughput_tok_s": -1,
        }
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    # 统计实际生成 token 数
    total_tokens = 0
    for out in outputs:
        if isinstance(out, list):
            for cand in out:
                total_tokens += len(cand.split())  # 如果你能拿到 token ids，改成 token 数更准
        else:
            total_tokens += len(out.split())

    return {
        "status": "success",
        "time_s": t1 - t0,
        "peak_alloc_gb": peak_alloc / 1024**3,
        "peak_reserved_gb": peak_reserved / 1024**3,
        "throughput_tok_s": total_tokens / (t1 - t0),
    }


def main():
    seed(0)

    path = os.path.expanduser("~/huggingface/Qwen3-8B/")

    num_seqs = 64
    max_input_len = 1024
    max_output_len = 1024

    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, max_input_len))]
        for _ in range(num_seqs)
    ]

    results = []

    # Run experiments for both int8 and fp16 (quant_type=None)
    for quant_type in [None]:
        quant_label = quant_type if quant_type else "fp16"
        print(f"\n{'='*50}")
        print(f"Running with quant_type={quant_label}")
        print(f"{'='*50}\n")

        # Try to create LLM, handle OOM during initialization
        try:
            llm = LLM(path, enforce_eager=False, max_model_len=4096, quant_type=quant_type)
        except Exception as e:
            # OOM during model initialization
            print(f"  OOM during LLM initialization for {quant_label}: {e}")
            # Record OOM for all parallel_sampling values
            for ps in [1, 2, 4, 8]:
                results.append({
                    "quant_type": quant_label,
                    "parallel_sampling": ps,
                    "status": "OOM",
                    "error": str(e),
                    "time_s": -1,
                    "peak_alloc_gb": -1,
                    "peak_reserved_gb": -1,
                    "throughput_tok_s": -1,
                })
            print(f"  OOM detected during init, skipping all tests for {quant_label}")
            continue

        oom_occurred = False
        for parallel_sampling in [1, 2, 4, 8]:
            sampling_params = [
                SamplingParams(
                    temperature=0.6,
                    ignore_eos=True,
                    max_tokens=max_output_len,
                    parallel_sampling=parallel_sampling,
                )
                for _ in range(num_seqs)
            ]
            # warmup
            try:
                llm.generate(["Benchmark: "], SamplingParams())
            except (IndexError, RuntimeError, torch.OutOfMemoryError) as e:
                # OOM during warmup
                result = {
                    "status": "OOM",
                    "error": str(e),
                    "time_s": -1,
                    "peak_alloc_gb": -1,
                    "peak_reserved_gb": -1,
                    "throughput_tok_s": -1,
                }
                result["parallel_sampling"] = parallel_sampling
                result["quant_type"] = quant_label
                results.append(result)
                print(f"  parallel_sampling={parallel_sampling}: {result}")
                oom_occurred = True
                break

            result = run_once(llm, prompt_token_ids, sampling_params)
            result["parallel_sampling"] = parallel_sampling
            result["quant_type"] = quant_label
            results.append(result)
            print(f"  parallel_sampling={parallel_sampling}: {result}")

            # If OOM occurred, skip remaining larger parallel_sampling values
            if result["status"] == "OOM":
                print(f"  OOM detected, skipping remaining tests for {quant_label}")
                oom_occurred = True
                break

        # Clean up the LLM instance and destroy the process group before creating a new one
        try:
            llm.exit()
        except Exception:
            # Ignore errors during cleanup (e.g., if model_runner was not fully initialized)
            pass
        del llm

    with open("bench_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to bench_results.json")


if __name__ == "__main__":
    main()