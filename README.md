Run https://github.com/HazyResearch/Megakernels using the ShareGPT benchmark from https://github.com/ScalingIntelligence/tokasaurus

### setup

```sh
cd Megakernels
export LD_LIBRARY_PATH="/oe-eval-default/davidh/megakernel/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH"
python megakernels/scripts/llama_repl.py
```

### ShareGPT benchmark

```sh
# With megakernel mode (default), 50 prompts, save results
python sharegpt.py mode=mk limit=50 save_path=results/sharegpt.json

# With PyTorch baseline for comparison
python sharegpt.py mode=torch limit=50 save_path=results/sharegpt_torch.json

# See completions as they're generated
python sharegpt.py limit=10 print_completions=T

# Adjust generation length and prompt length filtering
python sharegpt.py max_new_tokens=4096 max_prompt_len=8192 limit=200
```