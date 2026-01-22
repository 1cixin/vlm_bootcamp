import json
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
JSON_PATH = DATA / "tiny.json"

# 先用一个最稳的 Qwen-VL 系列模型名做 processor 冒烟
# 如果你本机下不动/太大，我们再换更轻量的选项（但先按这个跑）
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

def main():
    sample = json.loads(JSON_PATH.read_text(encoding="utf-8"))[0]
    img_path = IMG_DIR / sample["image"]
    img = Image.open(img_path).convert("RGB")

    user_text = sample["conversations"][0]["value"]
    assistant_text = sample["conversations"][1]["value"]

    print("Loading processor:", MODEL_ID)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    # Qwen 多模态普遍用“消息格式”，但为了最小化，我们先做最简单的 text+image 打包
    # 如果某模型必须用 apply_chat_template，我们下一步再切到那种方式（不影响你整体节奏）
    text = user_text.replace("<image>\n", "").replace("<image>", "").strip()

    inputs = processor(
        images=img,
        text=text,
        return_tensors="pt"
    )

    print("\n--- Keys ---")
    print(list(inputs.keys()))

    if "pixel_values" in inputs:
        print("pixel_values shape:", tuple(inputs["pixel_values"].shape), "dtype:", inputs["pixel_values"].dtype)
    if "input_ids" in inputs:
        print("input_ids shape:", tuple(inputs["input_ids"].shape), "dtype:", inputs["input_ids"].dtype)
    if "attention_mask" in inputs:
        print("attention_mask shape:", tuple(inputs["attention_mask"].shape), "dtype:", inputs["attention_mask"].dtype)

    # 再把 assistant 拼进去，模拟训练时的“输入文本总长度”
    # 注意：训练时真正的 labels mask 由 collator/脚本做，这里只验证 tokenization 能正常工作
    full_text = f"{text}\n{assistant_text}"
    inputs2 = processor(
        images=img,
        text=full_text,
        return_tensors="pt"
    )
    print("\n--- With assistant appended ---")
    if "input_ids" in inputs2:
        print("input_ids shape:", tuple(inputs2["input_ids"].shape))

    print("\n✅ Processor/Tokenizer 冒烟测试完成（输入打包 OK）。")

if __name__ == "__main__":
    main()
