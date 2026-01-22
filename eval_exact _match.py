import json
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
MAX_N = 50  # 先评估 50 条，明天再全量

def load_image(rel):
    img = Image.open(Path(DATA_ROOT) / rel).convert("RGB")
    return ImageOps.contain(img, (IMAGE_SIZE, IMAGE_SIZE))

def build_messages(img, user_text):
    user_text = user_text.replace("<image>\n", "").replace("<image>", "").strip()
    return [{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":user_text}]}]

def decode_answer(processor, out_ids):
    text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    return text.split("\n")[-1].strip()

def main():
    items = json.loads(Path(DATA_JSON).read_text(encoding="utf-8"))[:MAX_N]

    processor = AutoProcessor.from_pretrained(MODEL_BASE, local_files_only=True, trust_remote_code=True)

    import transformers
    cfg = AutoConfig.from_pretrained(MODEL_BASE, local_files_only=True, trust_remote_code=True)
    ModelCls = getattr(transformers, cfg.architectures[0])

    base = ModelCls.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    correct = 0
    for s in items:
        img = load_image(s["image"])
        user = s["conversations"][0]["value"]
        gt = s["conversations"][1]["value"].strip()

        messages = build_messages(img, user)
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, images=img, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        pred = decode_answer(processor, out)

        if pred == gt:
            correct += 1

    print(f"ExactMatch@{len(items)}: {correct}/{len(items)} = {correct/len(items):.3f}")

if __name__ == "__main__":
    main()
