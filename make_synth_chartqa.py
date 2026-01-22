import json, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT_IMG = ROOT / "data" / "images_chart"
OUT_JSON = ROOT / "data" / "synth_chartqa.json"
OUT_IMG.mkdir(parents=True, exist_ok=True)

# 为了稳定：固定类别名池
CATS = ["A", "B", "C", "D", "E", "F", "G"]

def gen_bar_chart(i: int):
    k = random.randint(4, 6)
    cats = random.sample(CATS, k)
    vals = [random.randint(5, 50) for _ in range(k)]

    fig = plt.figure(figsize=(6, 3.5), dpi=120)
    ax = fig.add_subplot(111)
    ax.bar(cats, vals)
    ax.set_title("Sales by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Sales")
    ax.grid(axis="y", alpha=0.25)

    name = f"bar_{i:04d}.png"
    fig.tight_layout()
    fig.savefig(OUT_IMG / name)
    plt.close(fig)

    return name, cats, vals

def gen_line_chart(i: int):
    k = random.randint(5, 8)
    x = list(range(1, k + 1))
    vals = [random.randint(10, 60)]
    for _ in range(k - 1):
        vals.append(max(0, vals[-1] + random.randint(-10, 10)))

    fig = plt.figure(figsize=(6, 3.5), dpi=120)
    ax = fig.add_subplot(111)
    ax.plot(x, vals, marker="o")
    ax.set_title("Trend Over Time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.set_xticks(x)
    ax.grid(alpha=0.25)

    name = f"line_{i:04d}.png"
    fig.tight_layout()
    fig.savefig(OUT_IMG / name)
    plt.close(fig)

    return name, x, vals

def qa_for_bar(cats, vals):
    # 生成多种问法，答案都是可计算的
    k = len(cats)
    idx_max = max(range(k), key=lambda i: vals[i])
    idx_min = min(range(k), key=lambda i: vals[i])

    # 为比较题挑两个不同类别
    a, b = random.sample(range(k), 2)

    qas = []

    # 最大/最小
    qas.append((
        "这张柱状图中，哪个类别的数值最大？只输出类别名。",
        cats[idx_max]
    ))
    qas.append((
        "这张柱状图中，哪个类别的数值最小？只输出类别名。",
        cats[idx_min]
    ))

    # 读数
    t = random.randrange(k)
    qas.append((
        f"这张柱状图中，类别 {cats[t]} 的数值是多少？只输出数字。",
        str(vals[t])
    ))

    # 比较
    qas.append((
        f"比较类别 {cats[a]} 和 {cats[b]}，哪个更大？只输出类别名。",
        cats[a] if vals[a] > vals[b] else cats[b]
    ))

    # 求和（可选，稍微难一点）
    if random.random() < 0.5:
        qas.append((
            f"这张柱状图中，类别 {cats[a]} 与 {cats[b]} 的数值之和是多少？只输出数字。",
            str(vals[a] + vals[b])
        ))

    return qas

def qa_for_line(x, vals):
    k = len(x)
    idx_max = max(range(k), key=lambda i: vals[i])
    idx_min = min(range(k), key=lambda i: vals[i])

    a, b = random.sample(range(k), 2)

    qas = []
    qas.append((
        "这张折线图中，数值最高出现在第几个时间点？只输出时间点编号。",
        str(x[idx_max])
    ))
    qas.append((
        "这张折线图中，数值最低出现在第几个时间点？只输出时间点编号。",
        str(x[idx_min])
    ))

    t = random.randrange(k)
    qas.append((
        f"这张折线图中，第 {x[t]} 个时间点的数值是多少？只输出数字。",
        str(vals[t])
    ))

    qas.append((
        f"比较第 {x[a]} 个和第 {x[b]} 个时间点，哪个时间点的数值更大？只输出时间点编号。",
        str(x[a]) if vals[a] > vals[b] else str(x[b])
    ))

    if random.random() < 0.5:
        qas.append((
            f"第 {x[a]} 个和第 {x[b]} 个时间点的数值差是多少（大减小）？只输出数字。",
            str(abs(vals[a] - vals[b]))
        ))

    return qas

def make_sample(sample_id: str, img_rel: str, q: str, a: str):
    return {
        "id": sample_id,
        "image": img_rel,
        "conversations": [
            {"from": "user", "value": f"<image>\n{q}"},
            {"from": "assistant", "value": a}
        ]
    }

def main():
    random.seed(42)
    n_images = 50         # 生成 50 张图
    max_qas_per_image = 3 # 每张图抽 3 个 QA（总样本 ~150，够练手）

    all_samples = []
    sid = 0

    for i in range(n_images):
        if random.random() < 0.5:
            name, cats, vals = gen_bar_chart(i)
            qas = qa_for_bar(cats, vals)
        else:
            name, x, vals = gen_line_chart(i)
            qas = qa_for_line(x, vals)

        # 抽取固定数量 QA，控制数据规模
        random.shuffle(qas)
        qas = qas[:max_qas_per_image]

        for (q, a) in qas:
            sample_id = f"synth-chart-{sid:06d}"
            img_rel = str((Path("images_chart") / name).as_posix())
            all_samples.append(make_sample(sample_id, img_rel, q, a))
            sid += 1

    OUT_JSON.write_text(json.dumps(all_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", OUT_JSON, "samples:", len(all_samples), "images:", n_images)

if __name__ == "__main__":
    main()
