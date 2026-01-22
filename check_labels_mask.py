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
    user_text_clean = user_text.replace("<image>\n", "").replace("<image>", "").strip()

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok = processor.tokenizer  # 用于 decode

    # full messages: 含 assistant 答案
    messages_full = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text_clean},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": assistant_text}
        ]}
    ]

    # prefix messages: 只有 user，并且 add_generation_prompt=True 让模板补上 “assistant 开头”
    messages_prefix = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": user_text_clean},
        ]}
    ]

    prompt_full = processor.apply_chat_template(
        messages_full, tokenize=False, add_generation_prompt=False
    )
    prompt_prefix = processor.apply_chat_template(
        messages_prefix, tokenize=False, add_generation_prompt=True
    )

    inputs_full = processor(text=prompt_full, images=[img], return_tensors="pt")    # 这是一个 PyTorch Tensor（张量），形状是 [1, N]，Batch size 是 1，N 是序列长度。
    inputs_prefix = processor(text=prompt_prefix, images=[img], return_tensors="pt")

    input_ids = inputs_full["input_ids"]
    prefix_len = inputs_prefix["input_ids"].shape[1]    # .shape[1] 是 Sequence Length（序列长度），.shape[0] 是 Batch Size（这里是 1）

    # labels：只让 assistant 的后半段参与 loss
    labels = input_ids.clone()
    labels[:, :prefix_len] = -100

    # 统计一下参与 loss 的 token 数量
    n_total = input_ids.numel() # .numel() 计算张量中所有格子加起来的总个数，不管形状是几维。
    n_train = (labels != -100).sum().item() # labels 是张量，.sum() 会返回一个张量，.item() 把张量转换成普通的 Python 数值。
    print("seq_len:", input_ids.shape[1])
    print("prefix_len:", prefix_len)
    print("train_tokens:", n_train, f"({n_train/n_total*100:.2f}%)")

    # 解码：看看“参与 loss 的部分”到底是什么文本
    train_token_ids = input_ids[labels != -100].tolist()
    decoded = tok.decode(train_token_ids, skip_special_tokens=False)

    print("\n--- Decoded tokens that contribute to loss ---")
    # 只打印前 400 字符避免太长
    print(decoded[:400])
    print("...")

    # sanity check: 应该能在 decoded 里看到 assistant_text（以及可能的 <|im_end|>）
    if assistant_text.strip() in decoded:
        print("\n✅ labels mask 逻辑正确：loss 覆盖了 assistant 答案。")
    else:
        print("\n⚠️ 没在 decoded 中直接匹配到完整答案文本（可能被 special tokens/空格打断）。")
        print("   但只要 decoded 主要是 assistant 段落内容，一般仍然是正确的。")

if __name__ == "__main__":
    main()
