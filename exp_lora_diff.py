import json, random
from pathlib import Path
from PIL import Image, ImageOps
import torch

from transformers import AutoProcessor, AutoConfig
from peft import PeftModel

MODEL_BASE = "/gz-data/models/Qwen2.5-VL-7B-Instruct"
ADAPTER = "/root/vlm_bootcamp/outputs_qwen_vl_lora"
DATA_JSON = "/root/vlm_bootcamp/data/synth_ocr.json"
DATA_ROOT = "/root/vlm_bootcamp/data"
IMAGE_SIZE = 512
N_SAMPLES = 5

def load_image(rel):
    img = Image.open(Path(DATA_ROOT) / rel).convert("RGB")
    return ImageOps.contain(img, (IMAGE_SIZE, IMAGE_SIZE))

def build_messages(img, user_text):
    user_text = user_text.replace("<image>\n", "").replace("<image>", "").strip()
    return [{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":user_text}]}]

def decode_answer(processor, out_ids):
    text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    return text.split("\n")[-1].strip()

def find_one_lora_module(peft_model):
    # 找到一个带 lora_A/lora_B 的模块，打印形状
    for name, m in peft_model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B") and len(getattr(m, "lora_A", {})) > 0:
            return name, m
    return None, None

def main():
    items = json.loads(Path(DATA_JSON).read_text(encoding="utf-8"))
    samples = random.sample(items, min(N_SAMPLES, len(items)))

    processor = AutoProcessor.from_pretrained(MODEL_BASE, local_files_only=True, trust_remote_code=True)

    import transformers # 动态加载模型类，目的是让代码更通用
    cfg = AutoConfig.from_pretrained(MODEL_BASE, local_files_only=True, trust_remote_code=True) # 只加载配置文件，目的是拿到 architectures（架构，模型的类名，这里是"Qwen2VLForConditionalGeneration"）
    ModelCls = getattr(transformers, cfg.architectures[0])  # 等于 ModelCls = transformers.BertForSequenceClassification

    # 1) base
    base = ModelCls.from_pretrained(    # 加载基础模型（Base Model）到显存中。
        MODEL_BASE,
        torch_dtype=torch.bfloat16,
        device_map="auto",  # 自动分配显存到各个 GPU（如果有多卡的话）
        local_files_only=True,  # 断网保护，只从本地加载模型
        trust_remote_code=True, # 允许加载模型自定义代码。像 Qwen 这种新模型，结构代码（modeling_qwen.py）通常不在 transformers 里，需要远程加载。
    )
    base.config.use_cache = False   # 关闭KV Cache，省显存，兼容性更好。但会降低推理时生成速度。
    base.eval() # 

    # 2) base + adapter
    peft = PeftModel.from_pretrained(base, ADAPTER) # 第一个参数要求必须是一个 已经加载到内存中的模型实例 (Model Object)，而不是硬盘上的模型路径字符串。
    peft.eval()

    # 打印一个 LoRA 注入点的维度（W, A, B, BA）
    lname, lm = find_one_lora_module(peft)
    if lm is not None:
        # 取当前激活 adapter 名
        adapter_name = list(lm.lora_A.keys())[0]
        A = lm.lora_A[adapter_name].weight
        B = lm.lora_B[adapter_name].weight
        W = lm.weight
        print(f"[LoRA module] {lname}")
        print("W shape:", tuple(W.shape))
        print("A shape:", tuple(A.shape))
        print("B shape:", tuple(B.shape))
        print("B@A shape:", tuple((B @ A).shape))
        # 是否同形（必须同形）
        print("match W?:", (B @ A).shape == W.shape)
        print("-"*60)

    # 3) merge 后模型（把 ΔW 合并到 W 里）
    merged = peft.merge_and_unload()
    merged.eval()

    for s in samples:
        img = load_image(s["image"])
        user = s["conversations"][0]["value"]
        gt = s["conversations"][1]["value"]

        messages = build_messages(img, user)
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, images=img, return_tensors="pt").to(base.device)
        
        # 模型对比测试
        with torch.no_grad():   # 关闭梯度计算，因为这是推理阶段
            out_base = base.generate(**inputs, max_new_tokens=32, do_sample=False)
            out_peft = peft.generate(**inputs, max_new_tokens=32, do_sample=False)
            out_merge = merged.generate(**inputs, max_new_tokens=32, do_sample=False)

        print("="*70)
        print("ID:", s["id"])
        print("GT:    ", gt)
        print("BASE:  ", decode_answer(processor, out_base))
        print("ADAPT: ", decode_answer(processor, out_peft))
        print("MERGE: ", decode_answer(processor, out_merge))

if __name__ == "__main__":
    main()
