import json
import random
from pathlib import Path
from PIL import Image, ImageOps
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# 你生成的 OCR 数据
JSON_PATH = DATA / "synth_chartqa.json"

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

# 4090 练手推荐：等比缩放、不拉伸
IMAGE_SIZE = 512

def load_image(img_rel_path: str) -> Image.Image:
    img_path = DATA / img_rel_path
    img = Image.open(img_path).convert("RGB")
    # 等比缩放到最大边=IMAGE_SIZE，避免变形
    img = ImageOps.contain(img, (IMAGE_SIZE, IMAGE_SIZE))
    return img

def build_prompts(processor, img, user_text_clean, assistant_text):
    # full: 含答案
    messages_full = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text_clean},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": assistant_text}
        ]}
    ]
    # prefix: 只到 assistant 开头（用于 mask 前缀）
    messages_prefix = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text_clean},
        ]}
    ]
    prompt_full = processor.apply_chat_template(messages_full, tokenize=False, add_generation_prompt=False)
    prompt_prefix = processor.apply_chat_template(messages_prefix, tokenize=False, add_generation_prompt=True)
    return prompt_full, prompt_prefix

def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(data)} samples from {JSON_PATH}")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok = processor.tokenizer

    # 统计 seq_len
    seq_lens = []
    bad = 0

    # 抽样做 decode 验证
    sample_indices = random.sample(range(len(data)), k=min(5, len(data)))

    for idx, s in enumerate(data):
        try:
            img = load_image(s["image"])

            user_text = s["conversations"][0]["value"]
            assistant_text = s["conversations"][1]["value"]
            user_text_clean = user_text.replace("<image>\n", "").replace("<image>", "").strip()

            prompt_full, prompt_prefix = build_prompts(processor, img, user_text_clean, assistant_text)

            inputs_full = processor(text=prompt_full, images=[img], return_tensors="pt")
            inputs_prefix = processor(text=prompt_prefix, images=[img], return_tensors="pt")

            input_ids = inputs_full["input_ids"]
            prefix_len = inputs_prefix["input_ids"].shape[1]
            seq_len = input_ids.shape[1]
            seq_lens.append(seq_len)

            # 抽样验证 labels mask 解码
            if idx in sample_indices:
                labels = input_ids.clone()
                labels[:, :prefix_len] = -100
                train_ids = input_ids[labels != -100].tolist()
                decoded = tok.decode(train_ids, skip_special_tokens=False)

                print("\n--- Sample check ---")
                print("id:", s.get("id"))
                print("image:", s.get("image"))
                print("seq_len:", seq_len, "prefix_len:", prefix_len, "train_tokens:", len(train_ids))
                print("expected answer:", assistant_text)
                print("decoded loss part:", decoded[:200])

                # 粗检：答案字符串应出现在 decoded 中
                if assistant_text.strip() not in decoded:
                    print("⚠️  decoded 中未直接包含完整答案（可能被 special tokens 打断），但只要主要内容一致一般没问题。")

        except Exception as e:
            bad += 1
            print(f"[BAD] idx={idx} id={s.get('id')} error={e}")

    # 打印统计
    if seq_lens:
        seq_lens_sorted = sorted(seq_lens)
        n = len(seq_lens_sorted)
        def pct(p):
            return seq_lens_sorted[int(p*(n-1))]
        print("\n====== seq_len stats ======")
        print("min:", seq_lens_sorted[0])
        print("p50:", pct(0.50))
        print("p90:", pct(0.90))
        print("max:", seq_lens_sorted[-1])
        print("===========================")

    print(f"\nBad samples: {bad}/{len(data)}")
    print("✅ 批量验证完成：如果 seq_len 在几百级别，4090 LoRA 训练基本稳。")

if __name__ == "__main__":
    main()
