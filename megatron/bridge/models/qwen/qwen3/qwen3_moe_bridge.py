# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/qwen/qwen3_moe_bridge.py
# Source license: Apache-2.0.

from typing import Any

import torch
from transformers import PretrainedConfig, Qwen3MoeForCausalLM

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    GatedMLPMapping,
    QKVMapping,
)
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.core.models.gpt.gpt_model import GPTModel


@MegatronModelBridge.register_bridge(
    source=Qwen3MoeForCausalLM, target=GPTModel, model_type="qwen3_moe"
)
class Qwen3MoEBridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3 MoE Causal LM.

    This bridge handles the conversion between HuggingFace Qwen3MoeForCausalLM
    and Megatron-Core GPTModel formats. Qwen3 MoE models use mixture of experts
    architecture with QK layernorm.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3-235B-A22B")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = BridgeGPTModelConfig

    @classmethod
    def megatron_to_hf_config(cls, model_config: BridgeGPTModelConfig) -> dict[str, Any]:
        """Convert Megatron model config to HuggingFace Qwen3MoeConfig dict."""
        hf_config = super().megatron_to_hf_config(model_config)
        moe_layer_freq = getattr(model_config, "moe_layer_freq", 1)
        if isinstance(moe_layer_freq, int):
            hf_config["decoder_sparse_step"] = moe_layer_freq
            hf_config["mlp_only_layers"] = []
        elif isinstance(moe_layer_freq, (list, tuple)):
            hf_config["decoder_sparse_step"] = 1
            hf_config["mlp_only_layers"] = [
                idx for idx, flag in enumerate(moe_layer_freq) if not flag
            ]
        else:
            hf_config["decoder_sparse_step"] = 1
        hf_config["norm_topk_prob"] = not model_config.moe_router_pre_softmax
        return hf_config

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen3 MoE config to builder config kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        num_layers = hf_config.num_hidden_layers
        decoder_sparse_step = getattr(hf_config, "decoder_sparse_step", 1) or 1
        mlp_only_layers = set(getattr(hf_config, "mlp_only_layers", None) or [])
        if mlp_only_layers:
            moe_layer_freq: int | list[int] = [
                0 if (i in mlp_only_layers or (i + 1) % decoder_sparse_step != 0) else 1
                for i in range(num_layers)
            ]
        else:
            moe_layer_freq = decoder_sparse_step
        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,  # Qwen3 MoE does NOT have QKV bias
            hidden_dropout=0.0,
            qk_layernorm=True,  # Qwen3 MoE uses QK layernorm
            autocast_dtype=torch.bfloat16,
            masked_softmax_fusion=True,
            rope_scaling=False,
            rope_scaling_factor=1.0,
            moe_layer_freq=moe_layer_freq,
            moe_grouped_gemm=True,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=1e-3,
            moe_router_pre_softmax=not hf_config.norm_topk_prob,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
        )
        # The shared mapping already selects "yarn" for YaRN-scaled checkpoints.
        config_kwargs.setdefault("position_embedding_type", "rope")
        return config_kwargs

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return the MegatronMappingRegistry for Qwen3 MoE parameter conversion."""
        param_mappings = {
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            "output_layer.weight": "lm_head.weight",
            "decoder.final_layernorm.weight": "model.norm.weight",
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.mlp.router.weight": "model.layers.*.mlp.gate.weight",
            "decoder.layers.*.pre_mlp_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.self_attn.q_norm.weight",
            "decoder.layers.*.self_attention.k_layernorm.weight": "model.layers.*.self_attn.k_norm.weight",
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=megatron_param, hf_param=hf_param)
            for megatron_param, hf_param in param_mappings.items()
        ]

        mapping_list.extend(
            [
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.layers.*.self_attn.q_proj.weight",
                    k="model.layers.*.self_attn.k_proj.weight",
                    v="model.layers.*.self_attn.v_proj.weight",
                ),
                # Dense MLP layers (when mlp_only_layers / decoder_sparse_step > 1)
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.layers.*.mlp.gate_proj.weight",
                    up="model.layers.*.mlp.up_proj.weight",
                ),
                # Expert mappings for TEGroupedMLP
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                    up="model.layers.*.mlp.experts.*.up_proj.weight",
                ),
                AutoMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param="model.layers.*.mlp.experts.*.down_proj.weight",
                ),
                # Expert mappings for SequentialMLP (used by quantization)
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight",
                    gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                    up="model.layers.*.mlp.experts.*.up_proj.weight",
                ),
                AutoMapping(
                    megatron_param="decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight",
                    hf_param="model.layers.*.mlp.experts.*.down_proj.weight",
                ),
            ]
        )

        return MegatronMappingRegistry(*mapping_list)
