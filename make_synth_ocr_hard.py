import os, json, random, string
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

OUT_ROOT = Path(__file__).parent / "data"
FONTS_DIR = Path(__file__).parent / "fonts"
random.seed(42)

def rand_text():
    # 混合数字/大写字母，长度 4~12
    L = random.randint(4, 12)
    alphabet = string.ascii_uppercase + string.digits
    return "".join(random.choice(alphabet) for _ in range(L))

def pick_font(size):
    fonts = []
    if FONTS_DIR.exists():
        fonts = [p for p in FONTS_DIR.glob("**/*") if p.suffix.lower() in [".ttf", ".otf"]]
    if fonts:
        return ImageFont.truetype(str(random.choice(fonts)), size=size)
    # fallback
    return ImageFont.load_default()

def synth_image(text, mode="train"):
    # 画布大小随机
    W = random.randint(220, 420)
    H = random.randint(80, 160)

    # 背景：train/val 用较干净背景；hard 用更复杂背景
    if mode == "hard":
        bg = Image.effect_noise((W, H), random.uniform(20, 60)).convert("L")
        bg = ImageOps.colorize(bg, black=(random.randint(0,60),)*3, white=(random.randint(150,255),)*3)
    else:
        bg_color = tuple(random.randint(220, 255) for _ in range(3))
        bg = Image.new("RGB", (W, H), bg_color)

    img = bg
    draw = ImageDraw.Draw(img)

    # 字体
    font_size = random.randint(28, 64) if mode != "hard" else random.randint(24, 72)
    font = pick_font(font_size)

    # 文字颜色
    fg = tuple(random.randint(0, 50) for _ in range(3))
    # 位置
    x = random.randint(10, 30)
    y = random.randint(10, max(10, H - font_size - 10))

    # 画字
    draw.text((x, y), text, font=font, fill=fg)

    # 增强：旋转/透视/模糊/噪声/压缩伪影
    if mode == "hard":
        # 旋转更大
        angle = random.uniform(-12, 12)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255,255,255))
        # 轻微模糊
        if random.random() < 0.6:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.8)))
        # 对比度/亮度扰动
        if random.random() < 0.7:
            img = ImageOps.autocontrast(img)
        # 再加一点噪声
        noise = Image.effect_noise(img.size, random.uniform(10, 30)).convert("L")
        noise = ImageOps.colorize(noise, black=(0,0,0), white=(50,50,50))
        img = Image.blend(img, noise, alpha=random.uniform(0.05, 0.18))
    else:
        angle = random.uniform(-6, 6)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(255,255,255))
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))

    # 裁回一个合理尺寸
    img = ImageOps.contain(img, (512, 256))

    # 模拟 jpeg 压缩（hard 更强）
    # 用内存转码的方式制造伪影
    from io import BytesIO
    buf = BytesIO()
    q = random.randint(35, 70) if mode == "hard" else random.randint(60, 90)
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    return img

def gen_split(name, n, mode):
    img_dir = OUT_ROOT / f"images_ocr_{name}"
    img_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for i in range(n):
        t = rand_text()
        img = synth_image(t, mode=mode)
        img_name = f"{name}_{i:05d}.jpg"
        img_path = img_dir / img_name
        img.save(img_path)

        samples.append({
            "id": f"{name}-{i:05d}",
            "image": f"images_ocr_{name}/{img_name}",
            "conversations": [
                {"from": "user", "value": "<image>\n请读出图片中的文字，只输出文字本身。"},
                {"from": "assistant", "value": t}
            ]
        })
    out_json = OUT_ROOT / f"ocr_{name}.json"
    out_json.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} samples={len(samples)} images_dir={img_dir}")

def main():
    gen_split("train", n=2000, mode="train")
    gen_split("val",   n=200,  mode="train")
    gen_split("hard_val", n=200, mode="hard")

if __name__ == "__main__":
    main()