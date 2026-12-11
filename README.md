# parallel-llama2c

Parallel inference for tiny LLaMA-2-architecture models (TinyStories 15M/42M/110M),
built on Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c) (MIT).
Term project for COMP_SCI 5802 (Intro to Parallel Programming & Algorithms), Missouri S&T, Fall 2026.

Implementations: sequential baseline, persistent `std::thread` pool, AVX2/FMA SIMD,
with a speedup, efficiency, roofline, and Amdahl study on the Mill HPC cluster.

*Work in progress.*

## Credit

The model and tokenizer formats, and the reference `run.c`, come from
[karpathy/llama2.c](https://github.com/karpathy/llama2.c) (MIT License, Copyright (c) 2023 Andrej).
