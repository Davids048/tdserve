# TODO: 
1. Focus on D3LLM - Dream model. 


# Code locations: 
- CLLM2 
    - Inference: 
        - vanilla: 
            - script:    random_init_kv_opencode_acc_humaneval_evalchemy_output_greedy_improved.py
            - inference: cllm2_qwen2_modeling_kv_terminate_on_eos_improved.py
                - method: jacobi_forward_greedy()
        - improved:
            - script:    random_init_kv_opencode_acc_humaneval_evalchemy_output_greedy_improved_multiblock_lookahead_unified.py
            - inference: cllm2_qwen2_modeling_kv_terminate_on_eos_improved_multiblock_lookahead_unified.py
                - method: jacobi_forward_greedy_multiblock()

- D3LLM 
    - inference: 
        - Llada:
            - text-diffusion/d3llm_LLaDA/d3llm_llada_generate_util.py
                - method: generate_multi_block_kv_cache()
        - Dream: 
            - text-diffusion/d3llm_DREAM/d3llm_dream_generate_util.py
                - method: _sample_multi_block_kv_cache()
    - Eval: 
        - Dream: text-diffusion/dparallel_train_Dream/eval_instruct/lm_eval/models/diffllm.py


# dInfer:
- Benchmark that we cannot reproduce: 
    - python benchmarks/benchmark_dataset.py 
    - dataset: gsm8k 
    - received benchmark: 100-200 tps, not 1000+ tps.
```
python benchmarks/benchmark_dataset.py \
  --model_name LLaDA-MoE-7B-A1B-Instruct-fused \
  --model_type llada_moe \
  --dataset data/gsm8k_prepared.json \
  --gen_len 1024 \
  --block_length 64 \
  --gpu 0,1,2,3 \
  --output_dir runs/llada_moe_hierarchy \
  --use_tp \
  --parallel_decoding hierarchy_faster \
  --threshold 0.92 \
  --low_threshold 0.62 \
  --cache dual \
  --prefix_look 16 \
  --after_look 16 \
  --warmup_times 4 \
  --cont_weight 0.3 \
  --use_credit \
  --batch_size 4 \
  2>&1 | tee debug.log
```


