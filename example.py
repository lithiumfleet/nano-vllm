import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-8B/")
    # path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1, quant_type="int8")

    sampling_params_1 = SamplingParams(temperature=0.6, max_tokens=256)
    sampling_params_2 = SamplingParams(temperature=0.6, max_tokens=256, parallel_sampling=3)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, [sampling_params_1, sampling_params_2])

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print("\n")
        for i, text in enumerate(output):
            print(f"Completion{i}: {text!r}\n")

if __name__ == "__main__":
    main()