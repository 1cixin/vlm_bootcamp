import json
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
JSON_PATH = DATA / "tiny.json"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

def build_prompt(processor, img, user_text_clean, assistant_text, add_answer: bool):
    if add_answer:
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_text_clean},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": assistant_text}
            ]}
        ]
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    else:
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_text_clean},
            ]}
        ]
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def main():
    sample = json.loads(JSON_PATH.read_text(encoding="utf-8"))[0]
    img_path = IMG_DIR / sample["image"]
    img0 = Image.open(img_path).convert("RGB")

    user_text = sample["conversations"][0]["value"]
    assistant_text = sample["conversations"][1]["value"]
    user_text_clean = user_text.replace("<image>\n", "").replace("<image>", "").strip()

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    sizes = [224, 256, 288, 336, 384, 448, 512]
    print("MODEL:", MODEL_ID)
    print("Scanning image sizes:", sizes)
    print("-" * 70)

    for s in sizes:
        img = img0.resize((s, s))
        prompt = build_prompt(processor, img, user_text_clean, assistant_text, add_answer=True)
        inputs = processor(text=prompt, images=[img], return_tensors="pt")
        seq_len = inputs["input_ids"].shape[1]
        grid = inputs.get("image_grid_thw", None)
        grid_str = grid.tolist() if grid is not None else None
        print(f"image_size={s:>3}  seq_len={seq_len:>6}  image_grid_thw={grid_str}")

    print("-" * 70)
    print("✅ 选一个 seq_len 更小的 image_size，作为 4090 的默认训练尺寸。")

if __name__ == "__main__":
    main()
