import json, random, string
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
OUT_IMG = ROOT / "data" / "images_ocr"
OUT_JSON = ROOT / "data" / "synth_ocr.json"
OUT_IMG.mkdir(parents=True, exist_ok=True)

def rand_text():
    # 练手：字母数字混合；后续你可换成中文/日期/金额等更贴近业务的格式
    n = random.randint(4, 10)
    return "".join(random.choice(string.ascii_uppercase + string.digits) for _ in range(n))

def make_one(i: int):
    W, H = 512, 256
    bg = (random.randint(220,255), random.randint(220,255), random.randint(220,255))
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)

    text = rand_text()

    # 用默认字体也能跑；如果你想更真实，可放一个 ttf 在同目录并用 ImageFont.truetype
    font = ImageFont.load_default()

    # 随机位置
    x, y = random.randint(20, 80), random.randint(60, 120)
    d.text((x, y), text, fill=(0,0,0), font=font)

    # 轻微扰动：模糊/噪声（练手足够）
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 1.2)))

    name = f"ocr_{i:04d}.jpg"
    img.save(OUT_IMG / name, quality=95)

    sample = {
        "id": f"synth-ocr-{i:04d}",
        "image": str((Path("images_ocr") / name).as_posix()),
        "conversations": [
            {"from": "user", "value": "<image>\n请读出图片中的文字，只输出文字本身。"},
            {"from": "assistant", "value": text}
        ]
    }
    return sample

def main():
    n = 50
    data = [make_one(i) for i in range(n)]
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", OUT_JSON, "images:", n)

if __name__ == "__main__":
    main()
