import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
JSON_PATH = DATA / "tiny.json"

def main():
    assert JSON_PATH.exists(), f"找不到 {JSON_PATH}"
    samples = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    print(f"Loaded {len(samples)} samples from {JSON_PATH}")
    s = samples[0]

    # 1) 字段检查
    for k in ["id", "image", "conversations"]:
        assert k in s, f"样本缺字段: {k}"

    conv = s["conversations"]
    assert isinstance(conv, list) and len(conv) >= 2, "conversations 必须是 list 且至少两轮"

    assert conv[0]["from"] == "user", "第一轮应为 user"
    assert conv[1]["from"] == "assistant", "第二轮应为 assistant"

    user_text = conv[0]["value"]
    assert "<image>" in user_text, "user 文本必须包含 <image>"
    assert "\n" in user_text, "建议 <image> 后换行（你已满足）"

    # 2) 图片路径检查
    img_path = IMG_DIR / s["image"]
    assert img_path.exists(), f"图片不存在: {img_path}"
    print(f"Image OK: {img_path} ({img_path.stat().st_size/1024:.1f} KB)")

    # 3) 打印预览（面试时你也会这么展示）
    print("\n--- Preview ---")
    print("USER:\n", conv[0]["value"])
    print("ASSISTANT:\n", conv[1]["value"])
    print("--------------")

    print("\n✅ 数据最小格式检查通过：可以进入下一步（processor+tokenizer 冒烟测试）。")

if __name__ == "__main__":
    main()
