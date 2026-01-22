import argparse, json, re
from pathlib import Path
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, AutoConfig
from peft import PeftModel

def load_image(data_root: Path, rel: str, image_size: int):
    img = Image.open(data_root / rel).convert("RGB")
    return ImageOps.contain(img, (image_size, image_size))

def build_messages(img, user_text: str):
    user_text = user_text.replace("<image>\n", "").replace("<image>", "").strip()
    return [{"role":"user","content":[{"type":"image","image":img},{"type":"text","text":user_text}]}]

def decode_answer(processor, out_ids):
    text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
    return text.split("\n")[-1].strip()

def exact_match_for_adapter(model_base, adapter_dir, data_json, data_root, image_size, max_n):
    items = json.loads(Path(data_json).read_text(encoding="utf-8"))[:max_n]

    processor = AutoProcessor.from_pretrained(model_base, local_files_only=True, trust_remote_code=True)

    import transformers
    cfg = AutoConfig.from_pretrained(model_base, local_files_only=True, trust_remote_code=True)
    ModelCls = getattr(transformers, cfg.architectures[0])

    base = ModelCls.from_pretrained(
        model_base,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()

    correct = 0
    for s in items:
        img = load_image(Path(data_root), s["image"], image_size)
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

    return correct, len(items), correct / max(1, len(items))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, help="训练输出目录，里面有 checkpoint-*")
    ap.add_argument("--model_base", default="/gz-data/models/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--data_json", default="/root/vlm_bootcamp/data/ocr_val.json")
    ap.add_argument("--data_root", default="/root/vlm_bootcamp/data")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--max_n", type=int, default=200)
    ap.add_argument("--export_best_to", default="", help="可选：把最佳 adapter 复制到该目录")
    args = ap.parse_args()

    out = Path(args.output_dir)
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda p: int(re.findall(r"checkpoint-(\d+)", p.name)[0]))

    if not ckpts:
        raise SystemExit(f"No checkpoints found in {out}")

    results = []
    for ck in ckpts:
        c, n, em = exact_match_for_adapter(args.model_base, str(ck), args.data_json, args.data_root, args.image_size, args.max_n)
        results.append((em, c, n, ck))
        print(f"[{ck.name}] EM@{n}: {c}/{n} = {em:.3f}")

    results.sort(key=lambda x: x[0], reverse=True)
    best_em, best_c, best_n, best_ck = results[0]
    print("="*70)
    print(f"BEST: {best_ck.name}  EM@{best_n}: {best_c}/{best_n} = {best_em:.3f}")

    if args.export_best_to:
        dst = Path(args.export_best_to)
        dst.mkdir(parents=True, exist_ok=True)
        # 复制 adapter 关键文件（如果 checkpoint 内含这些）
        for fn in ["adapter_model.safetensors","adapter_config.json","README.md","training_args.bin"]:
            src = best_ck / fn
            if src.exists():
                (dst / fn).write_bytes(src.read_bytes())
        print(f"Exported best adapter to: {dst}")

if __name__ == "__main__":
    main()

# python /root/vlm_bootcamp/sweep_em_checkpoints.py \
#   --output_dir /root/vlm_bootcamp/outputs_qwen_vl_lora_ocr \
#   --data_json /root/vlm_bootcamp/data/ocr_hard_val.json \
#   --max_n 200 \
#   --export_best_to /gz-data/vlm_bootcamp/best_adapter_ocr_hard
