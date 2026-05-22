"""
Gemma backbone with optional 4-bit loading and LoRA adapters.

We feed Gemma soft tokens from the Q-Former (audio summary), optionally followed
by a text prompt or system instruction. Gemma processes everything and gives us
back its hidden states. We grab the hidden states at the response positions and
hand them to the output projector, which then conditions VITS.

Why LoRA: Gemma has billions of parameters. Updating them all needs huge GPUs.
LoRA freezes the original weights and learns small low-rank update matrices on
top. Way fewer trainable parameters, much smaller checkpoints, and you can
swap LoRA adapters in and out.

Why 4-bit: bitsandbytes can store the frozen Gemma weights as 4-bit integers
instead of 16-bit floats. The model becomes 4x smaller in memory, so a 9B model
fits on a 24GB consumer GPU. Inference quality stays close to full precision.

Input:  inputs_embeds (B, T_seq, D_gemma) where T_seq includes audio soft tokens
Output: last_hidden_state (B, T_seq, D_gemma)
"""
from typing import Optional
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class GemmaBackbone(nn.Module):
    def __init__(
        self,
        model_id: str = "google/gemma-3-4b-pt",
        load_in_4bit: bool = True,
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: tuple = (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ),
        freeze_base: bool = True,
    ):
        super().__init__()
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.use_lora = use_lora

        # Load Gemma. Optionally with 4-bit quantization.
        load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["quantization_config"] = bnb_config

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Pull dims off the loaded checkpoint so we never disagree with it.
        # Gemma 3's multimodal checkpoints (4B / 12B / 27B) nest the text-model
        # settings inside config.text_config; the text-only 1B keeps them at the
        # top level. getattr falls back to the config itself when there is no
        # nested text_config, so this handles both layouts.
        model_cfg = self.model.config
        text_cfg = getattr(model_cfg, "text_config", model_cfg)
        self.hidden_size = text_cfg.hidden_size
        self.vocab_size = text_cfg.vocab_size

        # Freeze base. LoRA will reintroduce trainable params on top.
        if freeze_base:
            for p in self.model.parameters():
                p.requires_grad = False

        if load_in_4bit and use_lora:
            assert PEFT_AVAILABLE, "Install peft to use LoRA. pip install peft"
            self.model = prepare_model_for_kbit_training(self.model)

        if use_lora:
            assert PEFT_AVAILABLE, "Install peft to use LoRA. pip install peft"
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(self.model, lora_cfg)

    def get_input_embeddings(self) -> nn.Module:
        """Useful when we want to mix audio soft tokens with text token embeddings."""
        return self.model.get_input_embeddings()

    def embed_text(self, text: str, device: torch.device) -> torch.Tensor:
        """Tokenize a text prompt and return its embedding tensor (1, T_text, D)."""
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(device)
        return self.get_input_embeddings()(ids)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ) -> torch.Tensor:
        """
        inputs_embeds: (B, T_seq, D_gemma). This sequence usually looks like
                       [audio_soft_tokens] + [optional system text embeds]
        attention_mask: (B, T_seq), 1 for real tokens, 0 for padding
        returns: last_hidden_state (B, T_seq, D_gemma)
        """
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        # Gemma returns logits and hidden_states. We want the last hidden states
        # because they will condition the TTS, not the next-token logits.
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            return out.hidden_states[-1]
        # Fallback: derive from logits via the embedding-tied head is not safe;
        # so we return what the model gave us.
        return out.logits  # only as a last resort

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
