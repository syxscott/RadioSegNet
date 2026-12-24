# -*- coding: utf-8 -*-
"""服务器开机预检：在正式 15 组队列前把 GPU/数据/磁盘/模型路径全部走一遍。

    python preflight.py --expect-sha 298d6d2f4945096b

检查项：
  * CUDA 可用 + bfloat16 支持；
  * dataset sha / 711 面板 / 9975 标注；
  * results/ 与 logs/ 可写、磁盘余量 >= 5 GiB；
  * 串行预热正式尺寸缓存（避免冷缓存并发写竞争）；
  * UNet / MultiHeadUNet / AttrNet 在正式 size 下各做一次 bf16 forward+backward。
任何一项失败都非零退出，正式队列不会带着隐患启动。
"""
import argparse
import os
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

import rsdata
from rsmodel import UNet, MultiHeadUNet, AttrNet
from run_mt import HEADS


def writable_probe(directory):
    os.makedirs(directory, exist_ok=True)
    fd, p = tempfile.mkstemp(prefix=".write_probe_", dir=directory)
    os.close(fd)
    os.remove(p)


def run_model(name, model, x, loss_fn, device):
    model = model.to(device)
    model.train()
    model.zero_grad(set_to_none=True)
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model)
    loss.backward()
    torch.cuda.synchronize()
    print("  %-18s loss=%.4f  %.1fs  max_mem=%.2f GiB" % (
        name, float(loss), time.time() - t0,
        torch.cuda.max_memory_allocated() / (1024 ** 3)))
    del model, loss
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--expect-sha", default=os.environ.get("RS_EXPECT_SHA"))
    ap.add_argument("--results", default="results_v6")
    ap.add_argument("--logs", default="logs_v6")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用：正式队列拒绝在 CPU 上运行")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("GPU 不支持 bfloat16：训练代码固定使用 bf16 autocast")
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)

    sha = rsdata.dataset_sha()
    print("dataset_sha:", sha)
    if a.expect_sha and sha != a.expect_sha:
        raise SystemExit("数据集哈希不符：期望 %s，实际 %s" % (a.expect_sha, sha))
    coco = rsdata.load_coco()
    if len(coco["images"]) != 711 or len(coco["annotations"]) != 9975:
        raise SystemExit("数据集规模不符：%d 面板 / %d 标注（期望 711 / 9975）" %
                         (len(coco["images"]), len(coco["annotations"])))

    for d in (a.results, a.logs):
        writable_probe(d)
        free = shutil.disk_usage(d).free
        print("%s 可写，剩余 %.1f GiB" % (d, free / (1024 ** 3)))
        if free < 5 * 1024 ** 3:
            raise SystemExit("%s 剩余空间不足 5 GiB" % d)

    # 串行预热正式尺寸缓存：即使 atomic write 已修，预热也能消除重复计算。
    print("预热 %dpx 缓存..." % a.size)
    rsdata.prepare(a.size, force=True)

    b = 2
    x = torch.randn(b, 1, a.size, a.size, device=device)
    y = torch.randint(0, 7, (b, a.size, a.size), device=device)
    run_model("UNet", UNet(7), x, lambda m: F.cross_entropy(m(x), y), device)

    heads = {h: len(v) + 1 for h, v in HEADS.items()}
    ys = {h: torch.randint(0, heads[h], (b, a.size, a.size), device=device)
          for h in heads}
    def mt_loss(m):
        o = m(x)
        return sum(F.cross_entropy(o[h], ys[h]) for h in heads) / len(heads)
    run_model("MultiHeadUNet", MultiHeadUNet(heads), x, mt_loss, device)

    valid = torch.ones(b, 1, a.size, a.size, dtype=torch.bool, device=device)
    ah = {"a": 2, "b": 3}
    ay = {k: torch.randint(0, v, (b,), device=device) for k, v in ah.items()}
    def attr_loss(m):
        o = m(x, valid)
        return sum(F.cross_entropy(o[k], ay[k]) for k in ah) / len(ah)
    run_model("AttrNet", AttrNet(ah), x, attr_loss, device)

    print("PREFLIGHT PASS")


if __name__ == "__main__":
    main()
