import json
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
JSON_PATH = DATA / "tiny.json"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

def main():
    sample = json.loads(JSON_PATH.read_text(encoding="utf-8"))[0]
    img_path = IMG_DIR / sample["image"]
    img = Image.open(img_path).convert("RGB")

    user_text = sample["conversations"][0]["value"]
    assistant_text = sample["conversations"][1]["value"]

    # 把 <image> 作为图片输入，而不是留在纯文本里
    user_text_clean = user_text.replace("<image>\n", "").replace("<image>", "").strip()

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    # Qwen-VL 的“消息格式”
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text_clean},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": assistant_text}
        ]}
    ]

    # 生成带角色/模板的文本（更贴近训练/推理）
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    print("\n--- Chat template text (preview) ---")
    print(prompt[:500])
    print("...")

    # 由 processor 统一打包
    inputs = processor(text=prompt, images=[img], return_tensors="pt")

    print("\n--- Keys ---")
    print(list(inputs.keys()))
    if "input_ids" in inputs:
        print("input_ids shape:", tuple(inputs["input_ids"].shape))
    if "attention_mask" in inputs:
        print("attention_mask shape:", tuple(inputs["attention_mask"].shape))
    if "pixel_values" in inputs:
        print("pixel_values shape:", tuple(inputs["pixel_values"].shape), "dtype:", inputs["pixel_values"].dtype)
    if "image_grid_thw" in inputs:
        print("image_grid_thw:", inputs["image_grid_thw"])

    print("\n✅ chat_template 打包完成。")

if __name__ == "__main__":
    main()
