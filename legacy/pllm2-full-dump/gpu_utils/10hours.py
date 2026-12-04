#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
H100 烧卡脚本（增强版）：
- 默认 8 卡 (0-7)
- 目标约 80% 利用率
- 默认持续 10 小时

直接运行：
    python gpu_burn_h100_stronger.py
"""

import argparse
import time
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hours",
        type=float,
        default=10.0,
        help="持续烧卡的小时数，默认 10 小时",
    )
    parser.add_argument(
        "--duty-cycle",
        type=float,
        default=0.8,
        help="忙/闲占空比，例如 0.8 表示 80%% 时间在算，20%% 时间在休息（默认 0.8）",
    )
    parser.add_argument(
        "--period-seconds",
        type=float,
        default=60.0,
        help="一个 duty 周期的总时长（秒），默认 60 秒",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=24576,
        help="矩阵大小 N，做 N x N matmul，默认 24576（8×H100 比较猛）",
    )
    parser.add_argument(
        "--inner-iters",
        type=int,
        default=10,
        help="忙阶段每轮对每张卡做多少次 matmul，默认 10 次",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="要使用的 GPU id 列表，逗号分隔，默认 '0,1,2,3,4,5,6,7'",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "float32", "bfloat16"],
        help="计算使用的数据类型，默认 bfloat16（H100 友好）",
    )
    return parser.parse_args()


def get_dtype(dtype_str: str):
    if dtype_str == "float16":
        return torch.float16
    elif dtype_str == "bfloat16":
        return torch.bfloat16
    else:
        return torch.float32


def prepare_tensors_on_device(device: torch.device, size: int, dtype: torch.dtype):
    torch.cuda.set_device(device)
    # 预分配大矩阵，避免反复分配内存
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    return a, b


def busy_step(device: torch.device, a: torch.Tensor, b: torch.Tensor, inner_iters: int):
    """
    忙阶段：在指定 device 上做多次 matmul + 非线性。
    不在这里同步，让 kernel 自己排队跑满。
    """
    with torch.cuda.device(device):
        for _ in range(inner_iters):
            c = a @ b
            c = torch.sin(c)
            # 防止内存无限涨，用简单的复用
            a, b = b, c
    return a, b


def main():
    args = parse_args()

    duty_cycle = args.duty_cycle
    period = args.period_seconds

    devices = [int(d.strip()) for d in args.devices.split(",") if d.strip() != ""]
    dtype = get_dtype(args.dtype)

    # 让 matmul 尽量用上 tensor core / TF32 等
    torch.backends.cuda.matmul.allow_tf32 = True

    print("==============================================")
    print("🔥 H100 GPU burn script (强化版) 启动")
    print(f"  目标时长: {args.hours} 小时")
    print(f"  目标占空比: {duty_cycle * 100:.1f}%")
    print(f"  周期长度: {period} 秒")
    print(f"  矩阵大小: {args.matrix_size} x {args.matrix_size}")
    print(f"  inner iters: {args.inner_iters}")
    print(f"  使用设备: {devices}")
    print(f"  dtype   : {args.dtype}")
    print("==============================================")

    total_seconds = args.hours * 3600.0
    active_time = period * duty_cycle
    idle_time = max(0.0, period - active_time)

    start_time = time.time()
    end_time = start_time + total_seconds

    # 为每张卡预分配 tensor
    device_objs = [torch.device(f"cuda:{d}") for d in devices]
    tensors_per_device = {}
    for dev in device_objs:
        print(f"📦 在 {dev} 上分配矩阵 ...")
        tensors_per_device[dev] = prepare_tensors_on_device(
            dev, args.matrix_size, dtype
        )

    print("✅ 预分配完成，开始烧卡 ...")

    cycle_idx = 0
    while time.time() < end_time:
        cycle_idx += 1
        now = time.time()
        remaining = end_time - now
        if remaining <= 0:
            break

        print(f"\n🕒 周期 {cycle_idx} | 剩余约 {remaining/3600:.2f} 小时")
        active_end = now + min(active_time, remaining)

        # ========= Busy phase =========
        while time.time() < active_end:
            # 对每张卡都扔一坨活
            for dev in device_objs:
                a, b = tensors_per_device[dev]
                a, b = busy_step(dev, a, b, args.inner_iters)
                tensors_per_device[dev] = (a, b)

        # 忙阶段结束后，同步一下所有 GPU，确保刚才活都跑完
        for dev in device_objs:
            torch.cuda.synchronize(dev)

        # ========= Idle phase =========
        if idle_time > 0:
            sleep_dur = min(idle_time, end_time - time.time())
            if sleep_dur > 0:
                print(f"😴 休息 {sleep_dur:.1f} 秒，控制平均利用率 ...")
                time.sleep(sleep_dur)

    print("\n✅ 计划的烧卡时间已到，脚本结束。")


if __name__ == "__main__":
    main()
