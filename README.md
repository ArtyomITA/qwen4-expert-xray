<p align="center">
  <img src="assets/hero.svg" alt="An X-ray of Qwen4-35B-A3B: 88 experts per layer to write code, 1114 code specialists, thinking and writing code use the same experts, 27.8 tok/s on an 8 GB card" width="100%">
</p>

# An X-ray of Qwen4-35B-A3B: the experts that write your code

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391)

Qwen4-35B-A3B picks 8 of its 256 experts in each of its 40 layers for every token. On a card with 8 GB only a part of the 12 GB of experts fits, so the question that decides the speed is simple: which experts should sit in VRAM? I could not find a per-task answer for this model anywhere, so I recorded the router on my GTX 1080 while the model writes code, chats and does math, layer by layer, and checked every difference against the noise of the measurement itself.

What came out: the model does not have one set of "hot" experts, it has one per task. Code is the hungriest task of all, every layer keeps a few dozen experts mostly for code, and the experts that think about code are the same ones that write it. Using this map on a 2016 card with 8 GB, the model now writes code at **27.8 tok/s**.

<p align="center">
  <img src="assets/task-distance.svg" alt="Qwen4-35B-A3B routing per layer: coding, chat and math use different experts, well above the noise floor" width="100%">
</p>

**Contents:** [Results](#results) · [Coding vs chat vs math](#coding-chat-and-math-use-different-experts) · [Thinking vs writing code](#thinking-about-code-and-writing-it-use-the-same-experts) · [How many experts a layer needs](#how-many-experts-a-layer-needs) · [Code specialists](#every-layer-has-code-specialists) · [What it means for an 8 GB card](#what-it-means-for-an-8-gb-card) · [Method](#method) · [Reproduce](#reproduce) · [Files](#files)

## Results

| | |
|---|---|
| **Tasks use different experts** | distance between tasks 0.61 to 0.70, between two prompt sets of the same task 0.20 to 0.33: **2 to 3 times the noise floor** in every layer |
| **Thinking about code = writing code** | 0.30 between the two modes, the same as the noise: one coding profile serves both |
| **Code needs the most experts** | to cover 80% of the router's picks: **88** experts per layer when writing code, 76 when reasoning about code, 65 in chat, 56 in math (of 256) |
| **Every layer has code specialists** | **1114** experts, about 28 per layer, used 3x more by coding than by chat and math and still 2x more on prompts they were not picked from (85% confirmed) |
| **The map holds for the smaller IQ2_S file** | coding on IQ3_XXS against coding on IQ2_S: distance 0.215, below the noise floor of 0.29 to 0.31; a hot set built on one file catches 89 to 90% of the coding picks on the other |
| **A cache tuned on the wrong task loses a third of its hits or more** | the 5 GB of experts that fit on an 8 GB card, chosen on coding, catch 83% of the picks on new coding prompts and 48 to 55% on chat and math |

## Coding, chat and math use different experts

The chart above is the distance between the routing of two tasks in each layer (0 = the same experts in the same proportions, 1 = nothing in common). The grey dashed line is the distance between two different sets of prompts of the same task: everything above it is a real difference between tasks, not sampling noise. All three pairs stay well above it in every one of the 40 layers. The largest distance is at layer 19: 0.92 between chat and math.

## Thinking about code and writing it use the same experts

<p align="center">
  <img src="assets/thinking-vs-writing.svg" alt="Coding with reasoning on and with reasoning off use the same experts: the distance sits on the noise floor" width="100%">
</p>

Same six coding prompts, once with reasoning on (the model plans the solution in its thinking) and once with reasoning off (it writes the code at once). The distance between the two modes stays in the band of the noise line across the model, with a small margin only in the last four layers: the experts that reason about code are the ones that write it. A hot set built on written code catches 58.7% of the picks when the model reasons about code, the same as on written code itself (58.2%).

## How many experts a layer needs

<p align="center">
  <img src="assets/concentration.svg" alt="Experts that cover 80% of the routing picks, per layer and task" width="100%">
</p>

| Task | 50% of picks | 80% | 90% | 95% |
|---|---:|---:|---:|---:|
| math | 17 | 56 | 88 | 117 |
| chat | 28 | 65 | 90 | 113 |
| coding, thinking | 30 | 76 | 108 | 137 |
| coding, writing | 33 | 88 | 123 | 152 |

Experts per layer (of 256), mean over the 40 layers. Layers 0, 14 and 18 are the widest in every task (82 to 123 experts for 80%). Layers 19, 20 and 24 are the narrowest for coding and math, down to 22 experts in math at layer 19; chat spreads more evenly. Code is the widest task: a coding cache needs more room than a chat cache for the same hit rate.

## Every layer has code specialists

<p align="center">
  <img src="assets/heatmap-coding-vs-rest.svg" alt="Every layer has experts that work mostly for code" width="100%">
</p>

Each row is a layer, with its 256 experts sorted from the most code-leaning (green) to the most chat and math leaning (blue). Every layer has a block of each, and a wide shared middle.

<p align="center">
  <img src="assets/code-specialists.svg" alt="Code specialists per layer, found on one half of the prompts and confirmed on the other" width="100%">
</p>

A code specialist here is an expert that takes at least its fair share of the coding picks (1 in 256) and is used at least 3 times more by coding than by chat and math on the first half of the prompts. 1318 qualify. On the second half, different prompts, 1114 of them are still used at least 2 times more by coding: 85%. Layers 20 and 21 have the most (37 to 38), layer 29 the fewest (15).

## What it means for an 8 GB card

On my GTX 1080 the dense part of the model (attention, Gated DeltaNet, shared experts, output head: 1.83 GB in VRAM for the IQ3_XXS file), the KV cache for 16k tokens (0.4 GB) and the compute buffer (0.2 GB) leave about 5 GB for experts. That budget, filled with the hottest experts of one half of the prompts and scored on the other half (rows: where the hot set was built; columns: where it is used):

| Hot set built on | coding | writing code | chat | math |
|---|---:|---:|---:|---:|
| coding | **82.7%** | 74.3% | 54.5% | 47.6% |
| writing code | 77.1% | **75.1%** | 47.8% | 43.7% |
| chat | 45.8% | 39.7% | **85.1%** | 35.1% |
| math | 46.5% | 42.2% | 53.3% | **90.8%** |
| all four tasks | | | | 73.6% on average |

With less room (2.9 GB, a 6 GB card or a long context) the gap grows: a coding hot set catches 66% on coding and 27 to 34% on chat and math.

Practical points:

1. **Warm the cache on your own work.** llama.cpp's MoE cache (`--moe-cache-mib`) and Strata both fill the VRAM at run time from what the model actually routes, so they follow the task by themselves. A fixed list of hot experts made from someone else's workload, or from generic text, loses a large part of the hits.
2. **Code needs a bigger cache.** For the same hit rate a coding session needs room for 88 experts per layer where chat needs 65, and math 56.
3. **It shows in the speed.** While I recorded these traces, the same server on the GTX 1080 (all experts in RAM, 3.5 GB expert cache, nothing else tuned) generated chat at 14.6 tok/s, math at 13.1, coding with reasoning at 12.2 and code without reasoning at 10.0.
4. **Give coding all the VRAM you have.** Same card, coding prompt, cache warmed with another coding request, llama.cpp's MoE cache growing:

| Expert cache | 3.0 GB | 3.5 GB | 4.0 GB | 4.5 GB | 5.0 GB | 5.3 GB |
|---|---:|---:|---:|---:|---:|---:|
| tok/s | 8.7 | 10.1 | 11.5 | 12.8 | **16.4** | **17.5** |

Speed doubles between 3 and 5.3 GB, and the step from 4.5 to 5 GB is the largest: that is where the cache starts to hold most of the experts a coding session keeps coming back to. Reading the experts that still miss from RAM instead of the SSD took the same card to 27.8 tok/s ([recipe](https://github.com/ArtyomITA/nvidia-gtx1080-sm61-ai-full-guide/blob/main/qwen4-35b-a3b/README.md)).

5. **CUDA graphs pay off once the hot experts are in VRAM.** With every expert computed on the GPU, the hot ones in the 5.2 GB cache and the misses uploaded from pinned RAM, the [one line that enables CUDA graphs on sm_61](https://github.com/ggml-org/llama.cpp/pull/27721) gives a clear gain on both files I run. Same build, graphs off with `GGML_CUDA_DISABLE_GRAPHS=1`, runs alternated on and off, 256 tokens of coding:

| File | Graphs on (tok/s) | Graphs off (tok/s) | Gain |
|---|---|---|---:|
| IQ3_XXS | 24.0, 26.9, 27.0 | 22.1, 22.7, 21.3 | **+21%** (median 26.9 against 22.1) |
| IQ2_S | 31.3, 31.6 | 26.9, 27.0 | **+17%** |

The size of the gain changes with the file and the layout, but it is there on both quantizations. It needs the experts the model picks to be on the GPU: while the misses were read from the SSD the gain was zero, and with most experts computed on the CPU (`--n-cpu-moe`) the graph covers only a small part of each token. After an 8.5k token prompt attention takes over and the gain goes back to zero.

The per-layer profiles in [data/](data) can seed a static hot set if your runtime takes one.

## The smaller file routes the same way

I repeated the coding traces with ISTA's smaller IQ2_S file (13.39 GB instead of 15.54) to see whether the map belongs to one quantization. It does not. Distance averaged over the 40 layers (0 = the same experts, 1 = nothing in common):

| | Distance |
|---|---:|
| two halves of the coding prompts, IQ3_XXS | 0.287 |
| two halves of the coding prompts, IQ2_S | 0.306 |
| coding on IQ3_XXS against coding on IQ2_S | **0.215** |

The two files differ less from each other than two sets of prompts differ on one file. A hot set of 5.3 GB built on IQ3_XXS catches 89.7% of the coding picks on IQ2_S (88.9% on IQ3_XXS itself), and one built on IQ2_S catches 89.1% on IQ3_XXS, so the profiles in [data/](data) built on IQ3_XXS work for the smaller file too. On the GTX 1080 IQ2_S runs at 33 tok/s, and holds 150k tokens of context ([recipe and long context](https://github.com/ArtyomITA/nvidia-gtx1080-sm61-ai-full-guide/blob/main/qwen4-35b-a3b/README.md#the-smaller-file-iq2_s-and-long-context)).

## Method

| | |
|---|---|
| Model | [ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), n-gram table at Q8_0 |
| Runtime | llama.cpp master `ee3a819` with CUDA graphs enabled on sm_61; the router's choices are recorded with `LLAMA_MOE_CACHE_TRACE`, the trace of llama.cpp's MoE expert cache |
| Hardware | GeForce GTX 1080 8 GB, Ryzen 3 4300GE, 16 GB DDR4-3200, Windows 11 |
| Workload | four sets of six prompts, half in English and half in Italian, in [prompts/](prompts): coding (Python, TypeScript and React, a Go concurrency bug, a refactor for testability, an agent emitting tool calls, a CUDA kernel), the same coding prompts with reasoning off, chat, math |
| Sampling | temperature 1.0, top-p 0.95, top-k 20, seed 42, reasoning effort low (off for "writing code"), 700 tokens per prompt |
| Counted | decode steps only, about 4,100 tokens per task, 8 picks per token in each of 40 layers |

Two rules keep the comparison honest:

1. **Noise floor.** Each task is traced in two halves (prompts 1 to 3 and 4 to 6). A difference between tasks counts only against the difference between the two halves of one task, with the same number of tokens on both sides.
2. **Out of sample.** A hot set or a list of specialists is always built on one half and scored on the other.

The distance is the total variation distance between the routing distributions of a layer. With reasoning effort low the model spends its 700 tokens mostly thinking, so "coding" is the model working out code in its reasoning and "writing code" is the code itself; the result above says the difference does not matter for the experts.

## Reproduce

```bash
python tools/gguf_layers.py Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --csv layers.csv
bash tools/trace_task.sh coding-A prompts/coding/0[1-3]-*.txt            # then coding-B with 0[4-6], chat, math
EFFORT=off bash tools/trace_task.sh code-A prompts/coding/0[1-3]-*.txt   # writing code, reasoning off
MOE_TUNE=/path/to/llama.cpp/scripts/moe-cache-tune.py python tools/expert_map.py traces/ layers.csv out/ 5000
```

`tools/trace_task.sh` starts `llama-server` with every expert in RAM (`-cmoe`) so that all 40 layers are traced, and saves every answer next to its trace. `tools/expert_map.py` uses only the Python standard library and reads the trace with the parser of llama.cpp's `scripts/moe-cache-tune.py`.

## Files

| File | What |
|---|---|
| `data/profile-coding.json`, `profile-code.json`, `profile-chat.json`, `profile-math.json` | per layer, every expert used, sorted by share of decode picks |
| `data/metrics.csv` | per layer and task: experts covering 50, 80, 90 and 95% of the picks |
| `data/distance.csv` | per layer: distance between tasks and between the halves of each task |
| `data/cache_hit.csv` | hit rate of a static hot set built on one task and measured on another |
| `data/specialists.csv` | code specialists per layer, found on half A and confirmed on half B |
| `data/traces/` | the eight raw router traces (`MCT1` format of llama.cpp) |
| `tools/` | trace runner, analysis, GGUF layer map |

The speed recipe built on this map, 27.8 tok/s for coding on the same card with every flag measured, is in my GTX 1080 guide: [Qwen4-35B-A3B at 27.8 tok/s for coding](https://github.com/ArtyomITA/nvidia-gtx1080-sm61-ai-full-guide/blob/main/qwen4-35b-a3b/README.md).

```bibtex
@misc{iancu2026qwen4expertxray,
  author       = {Iancu, Adrian Ciprian},
  title        = {An X-ray of Qwen4-35B-A3B: the experts that write your code},
  year         = {2026},
  howpublished = {\url{https://github.com/ArtyomITA/qwen4-expert-xray}}
}
```

Code: MIT. Data and text: CC BY 4.0. I am not affiliated with Qwen, ISTA or the llama.cpp authors.
