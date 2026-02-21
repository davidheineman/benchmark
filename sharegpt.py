import json
import time
from pathlib import Path

import pydra
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

import megakernels
from megakernels.dispatch import (
    make_mk_interpreter,
    make_schedule_builder,
)
from megakernels.generators import MK_Generator, PyTorchGenerator
from megakernels.llama import LlamaForCausalLM
from megakernels.model_types import BatchState, ExtraModelConfig
from megakernels.scheduler import (
    assign_to_sms,
    tensorize_instructions,
)


class ScriptConfig(pydra.Config):
    model: str = "meta-llama/Llama-3.2-1B-Instruct"
    device: str = "cuda:0"
    max_new_tokens: int = 2048
    max_prompt_len: int = 4096
    mk_dir: Path = Path(__file__).parent.parent / "Megakernels" / "demos" / "low-latency-llama"
    mode: str = "mk"
    sched: str = "rr"
    setting: str = "latency"
    memory_fraction: float | None = None
    max_len_override: int | None = None
    limit: int | None = 100
    seed: int = 42
    save_path: Path | None = None
    num_warmup: int = 1
    print_completions: bool = False


def load_sharegpt(seed: int = 42):
    dataset = load_dataset(
        "anon8231489123/ShareGPT_Vicuna_unfiltered",
        data_files="ShareGPT_V3_unfiltered_cleaned_split.json",
    )["train"]
    dataset = dataset.filter(
        lambda x: len(x["conversations"]) > 2
        and len(x["conversations"]) % 2 == 0
        and x["conversations"][0]["from"] == "human"
    )
    dataset = dataset.map(
        lambda x: {**x, "conversations": x["conversations"][0]["value"]}
    )
    dataset = dataset.shuffle(seed=seed)
    return dataset


@torch.inference_mode()
def main(config: ScriptConfig):
    torch.cuda.set_device(config.device)

    tokenizer = AutoTokenizer.from_pretrained(config.model)
    generation_config = GenerationConfig.from_pretrained(config.model)
    eos_token_ids = generation_config.eos_token_id
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]

    extra_config = ExtraModelConfig(
        interleave_rope=True,
        max_batch_size=1,
        max_len_override=config.max_len_override,
    )
    model = LlamaForCausalLM.from_pretrained(
        config.model, device=config.device, extra_config=extra_config
    )

    schedule_builder = make_schedule_builder(config.setting)
    schedule = schedule_builder.build(model)
    assigned_to_sms = assign_to_sms(
        config.sched, schedule=schedule, memory_fraction=config.memory_fraction
    )
    tensorize_instructions(schedule.globs, assigned_to_sms)

    match config.mode:
        case "mk":
            interpreter = make_mk_interpreter(config.setting, config.mk_dir)
            gen = MK_Generator(
                model,
                interpreter,
                schedule,
                barrier_fill_val=0,
                skip_mk=False,
                skip_rest=False,
            )
        case "torch":
            gen = PyTorchGenerator(model)
        case _:
            raise ValueError(f"Invalid mode: {config.mode}")

    output_tokens = torch.zeros(
        1, config.max_new_tokens, device=model.device, dtype=torch.long
    )
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    def generate_one(messages):
        tok_inp = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = tokenizer(
            tok_inp, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(model.device)
        prompt_len = input_ids.shape[-1]

        if prompt_len > config.max_prompt_len:
            return None, prompt_len, 0, 0.0

        position_ids = torch.arange(prompt_len).to(model.device)
        prefill_inp = BatchState(input_ids=input_ids, position_ids=position_ids)

        prefill_output = model(prefill_inp)
        assert prefill_output.output_ids is not None
        output_tokens[:, 0] = prefill_output.output_ids[:, -1:]

        start_event.record()
        until_eos, num_generated = gen.generate_with_eos(
            output_tokens=output_tokens,
            prompt_len=prompt_len,
            ntok=config.max_new_tokens,
            eos_token_ids=eos_token_ids,
            eos_token_check_interval=16,
        )
        end_event.record()
        torch.cuda.synchronize()

        elapsed = start_event.elapsed_time(end_event) / 1000
        completion = tokenizer.decode(
            output_tokens[0, :until_eos].cpu(), skip_special_tokens=True
        )
        return completion, prompt_len, num_generated, elapsed

    for _ in range(config.num_warmup):
        generate_one([{"role": "user", "content": "hi"}])
    print("Warmup complete.")

    print("Loading ShareGPT dataset...")
    dataset = list(load_sharegpt(seed=config.seed))
    print(f"Loaded {len(dataset)} items")

    if config.limit is not None:
        dataset = dataset[: config.limit]
    print(f"Using {len(dataset)} items")

    results = []
    total_generated = 0
    skipped = 0

    overall_start = time.time()

    for i, item in enumerate(tqdm(dataset, desc="ShareGPT")):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": item["conversations"]},
        ]

        completion, prompt_len, num_gen, elapsed = generate_one(messages)

        if completion is None:
            skipped += 1
            continue

        tps = num_gen / elapsed if elapsed > 0 else 0
        total_generated += num_gen

        results.append({
            "prompt": item["conversations"][:200],
            "completion": completion,
            "prompt_len": prompt_len,
            "num_generated": num_gen,
            "elapsed": elapsed,
            "tokens_per_second": tps,
        })

        if config.print_completions:
            print(
                f"\n[{i}] prompt_len={prompt_len} gen={num_gen} {tps:.1f} tok/s"
            )
            print(f"Prompt: {item['conversations'][:200]}...")
            print(f"Completion: {completion[:200]}...")

    overall_elapsed = time.time() - overall_start

    avg_tps = (
        sum(r["tokens_per_second"] for r in results) / len(results)
        if results
        else 0
    )

    print(f"\n{'=' * 60}")
    print(f"Processed: {len(results)} prompts ({skipped} skipped)")
    print(f"Total wall time: {overall_elapsed:.2f}s")
    print(f"Total generated tokens: {total_generated}")
    print(f"Avg decode tokens/s per request: {avg_tps:.1f}")
    print(f"Overall throughput: {total_generated / overall_elapsed:.1f} tok/s")

    if config.save_path is not None:
        config.save_path.parent.mkdir(parents=True, exist_ok=True)
        save_data = {
            "overall_elapsed": overall_elapsed,
            "total_generated_tokens": total_generated,
            "num_processed": len(results),
            "num_skipped": skipped,
            "avg_tokens_per_second": avg_tps,
            "overall_throughput": total_generated / overall_elapsed,
            "results": results,
        }
        with open(config.save_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"Results saved to {config.save_path}")


if __name__ == "__main__":
    pydra.run(main)
