"""Custom 24 GB VRAM fixes for Muse Glimmer 1.5 + DFlash-2 in vLLM:

1. Eliminate 5.02 GiB transient GPU OOM during DFlash-2 initialization:
   Upstream DFlashQwen3Model.__init__ and DFlashQwen3ForCausalLM.__init__
   unconditionally allocate a 2.51 GiB BF16 embed_tokens and a 2.51 GiB BF16
   lm_head on GPU (total 5.02 GiB) even when the drafter shares the target
   model's embeddings and lm_head, immediately deleting both milliseconds later
   in load_dflash_model(). On 24 GB GPUs (RTX 5090M / 4090 / 3090), this peak
   spike causes an instant CUDA OOM before weight loading even completes.
   Deferring creation to None (with lazy fallback if a checkpoint actually
   ships its own embed_tokens/lm_head) saves 5.02 GiB peak init VRAM with
   zero runtime or quality impact.

2. Honor speculative_config.kv_cache_dtype on SWA drafters when target uses
   a hybrid KV recipe (e.g. nvfp4_swa_fp8):
   Upstream load_dflash_model() replaces cache_config.cache_dtype with
   speculative_config.kv_cache_dtype but leaves the non-init field
   sliding_window_cache_dtype set to "fp8", keeping the 8-KV-head DFlash-2
   drafter at 131,072 B/page (43.75% padding waste on all 13 target global
   NVFP4 layers). Clearing sliding_window_cache_dtype on the draft copy allows
   DFlash-2 to use nvfp4 (73,728 B/page = exact 4x target global 18,432 B/page
   -> 0.00% global padding waste, +77.8% GPU KV capacity) while keeping all
   39 target SWA layers in FP8.
"""
from pathlib import Path
import vllm

root = Path(vllm.__file__).resolve().parent

# --- Patch 1a: qwen3_dflash.py ---
df_path = root / "model_executor/models/qwen3_dflash.py"
df_text = df_path.read_text()

old_embed = """        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )"""

new_embed = """        self._embed_prefix = maybe_prefix(prefix, "embed_tokens")
        if getattr(self.config, "has_own_embed_tokens", False):
            self.embed_tokens = VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=self._embed_prefix,
            )
        else:
            self.embed_tokens = None"""

assert df_text.count(old_embed) == 1
df_text = df_text.replace(old_embed, new_embed, 1)

old_lm = """        self.lm_head = ParallelLMHead(
            self.config.draft_vocab_size,
            self.config.hidden_size,
            quant_config=(
                get_draft_quant_config(vllm_config)
                if getattr(self.config, "has_own_lm_head", False)
                else None
            ),
            prefix=maybe_prefix(prefix, "lm_head"),
        )"""

new_lm = """        self._lm_head_prefix = maybe_prefix(prefix, "lm_head")
        self._draft_vllm_config = vllm_config
        target_vocab_for_lm = vllm_config.model_config.get_vocab_size()
        if (
            getattr(self.config, "has_own_lm_head", False)
            or self.config.draft_vocab_size != target_vocab_for_lm
        ):
            self.lm_head = ParallelLMHead(
                self.config.draft_vocab_size,
                self.config.hidden_size,
                quant_config=(
                    get_draft_quant_config(vllm_config)
                    if getattr(self.config, "has_own_lm_head", False)
                    else None
                ),
                prefix=self._lm_head_prefix,
            )
        else:
            self.lm_head = None"""

assert df_text.count(old_lm) == 1
df_text = df_text.replace(old_lm, new_lm, 1)

old_load_check = """        if not includes_embed_tokens:
            orig_to_new_substr["embed_tokens"] = None"""

new_load_check = """        if includes_embed_tokens and self.model.embed_tokens is None:
            self.model.embed_tokens = VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=self.model._embed_prefix,
            )
        if any("lm_head" in k for k in model_weights) and self.lm_head is None:
            self.lm_head = ParallelLMHead(
                self.config.draft_vocab_size,
                self.config.hidden_size,
                quant_config=None,
                prefix=self._lm_head_prefix,
            )
        if not includes_embed_tokens:
            orig_to_new_substr["embed_tokens"] = None"""

assert df_text.count(old_load_check) == 1
df_text = df_text.replace(old_load_check, new_load_check, 1)
df_path.write_text(df_text)
print(f"Patched {df_path}")

# --- Patch 1b: dflash/utils.py ---
du_path = root / "v1/worker/gpu/spec_decode/dflash/utils.py"
du_text = du_path.read_text()

old_cache = """        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),"""

new_cache = """        cache_config=(
            (lambda cc: (setattr(cc, "sliding_window_cache_dtype", None), cc)[1])(
                replace(
                    vllm_config.cache_config,
                    cache_dtype=speculative_config.kv_cache_dtype,
                )
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),"""

assert du_text.count(old_cache) == 1
du_text = du_text.replace(old_cache, new_cache, 1)
du_path.write_text(du_text)
print(f"Patched {du_path}")
