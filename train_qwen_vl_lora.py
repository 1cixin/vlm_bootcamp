import os, json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps

from transformers import (
    AutoConfig,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

MODEL_ID = "/gz-data/models/Qwen2.5-VL-7B-Instruct"

# 4090 练手建议：OCR/图表优先 512；如果 OOM 再降到 448/384
IMAGE_SIZE = 512

def resolve_model_class(model_id: str):
    """通过 config.architectures 自动找到正确的模型类（避免手写类名踩坑）"""
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    arch = (cfg.architectures or [None])[0]
    if not arch:
        raise RuntimeError("AutoConfig 没给 architectures，无法自动解析模型类。")
    import transformers
    if not hasattr(transformers, arch):
        raise RuntimeError(f"transformers 里找不到类 {arch}，请升级 transformers 或检查模型/remote_code。")
    return getattr(transformers, arch)

class LlavaStyleJsonDataset(Dataset):
    def __init__(self, json_path: Path):
        self.items = json.loads(json_path.read_text(encoding="utf-8"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

@dataclass
class DataCollatorQwenVL:
    processor: Any
    image_size: int

    def _load_image(self, rel_path: str) -> Image.Image:
        img_path = DATA / rel_path
        img = Image.open(img_path).convert("RGB")
        # 等比缩放到 (image_size, image_size)，避免拉伸
        img = ImageOps.contain(img, (self.image_size, self.image_size))
        return img

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # 逐条构造 full/prefix，再打包成 tensor
        images = []
        prompts_full = []
        prompts_prefix = []

        for s in batch:
            img = self._load_image(s["image"])
            conv = s["conversations"]
            user_text = conv[0]["value"]
            assistant_text = conv[1]["value"]
            user_text_clean = user_text.replace("<image>\n", "").replace("<image>", "").strip()

            # full messages（含答案）
            messages_full = [
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": user_text_clean},
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": assistant_text}
                ]}
            ]
            # prefix messages（只到 assistant 开头）
            messages_prefix = [
                {"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": user_text_clean},
                ]}
            ]

            prompt_full = self.processor.apply_chat_template(
                messages_full, tokenize=False, add_generation_prompt=False
            )
            prompt_prefix = self.processor.apply_chat_template(
                messages_prefix, tokenize=False, add_generation_prompt=True
            )

            images.append(img)
            prompts_full.append(prompt_full)
            prompts_prefix.append(prompt_prefix)

        # full 打包
        inputs_full = self.processor(
            text=prompts_full,
            images=images,
            return_tensors="pt",
            padding=True,
        )
        # prefix 打包（只为求 prefix_len）
        inputs_prefix = self.processor(
            text=prompts_prefix,
            images=images,
            return_tensors="pt",
            padding=True,
        )

        input_ids = inputs_full["input_ids"]
        labels = input_ids.clone()

        # 对每个样本单独 mask 到 prefix_len
        # prefix_len 取每条 prefix 的真实长度（attention_mask 求和）
        prefix_lens = inputs_prefix["attention_mask"].sum(dim=1).tolist()
        for i, plen in enumerate(prefix_lens):
            labels[i, :plen] = -100

        inputs_full["labels"] = labels
        return inputs_full

def main():
    # 选择数据：先 OCR 冒烟，再切 chart
    train_json = DATA / "ocr_train.json"
    val_json   = DATA / "ocr_val.json"
    # json_path = DATA / "synth_chartqa.json"

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    ModelCls = resolve_model_class(MODEL_ID)
    model = ModelCls.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.config.use_cache = False

    # 开启 gradient checkpointing（省显存）
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # LoRA：只改注意力/MLP 的线性层（通用写法）
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    )
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()

    ds_train = LlavaStyleJsonDataset(train_json)
    ds_val   = LlavaStyleJsonDataset(val_json)
    collator = DataCollatorQwenVL(processor=processor, image_size=IMAGE_SIZE)

    args = TrainingArguments(
        output_dir=str(ROOT / "outputs_qwen_vl_lora_ocr"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-4,
        warmup_steps=20,
        max_steps=2000,                 # 先冒烟；后续可改 2000+
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=200,                  # 你现在 max_steps=2000 时，每 200 step 看一次趋势刚好
        save_strategy="steps",
        save_steps=200,                  # 与 eval 对齐：每次评估都有 checkpoint
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,         # 
        save_total_limit=5,              # 防止 checkpoint 太多占空间（按需改）
        bf16=True,
        fp16=False,
        optim="adamw_torch",
        remove_unused_columns=False,   # 多模态必须 False
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model()  # 保存 LoRA adapter 到 output_dir
    print("✅ Training done. Saved to:", args.output_dir)

if __name__ == "__main__":
    main()
