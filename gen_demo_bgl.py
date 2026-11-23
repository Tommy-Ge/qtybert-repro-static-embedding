"""
生成一份带标签的 BGL 格式演示日志，用来在没有真实数据时把整条流程跑通。

真实实验请换成 LogHub 上的 BGL.log（格式相同，可直接替换）。
这里的异常以"一阵一阵"的形式出现，而且有一种日志（generating core）在
正常和异常时都会出现——单看这一条分不出来，要结合前后日志判断，
这正是序列模型（保安看一整个窗口）的用武之地。

运行：python3 gen_demo_bgl.py demo_bgl.log --lines 20000
"""

import argparse
import random
from datetime import datetime, timedelta

NAMES = ["root", "admin", "guest", "alice", "bob"]


def ip(r):
    return f"10.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}"


# (组件, 级别, 消息模板)
NORMAL = [
    ("KERNEL", "INFO", lambda r: "instruction cache parity error corrected"),
    ("KERNEL", "INFO", lambda r: f"generating core.{r.randint(1000, 9999)}"),
    ("KERNEL", "INFO", lambda r: f"{r.randint(1, 9)} ddr error(s) detected and corrected on rank 0, symbol {r.randint(0, 30)}, bit {r.randint(0, 7)}"),
    ("KERNEL", "INFO", lambda r: f"CE sym {r.randint(0, 30)}, at 0x{r.getrandbits(32):08x}, mask 0x{r.getrandbits(8):02x}"),
    ("APP", "INFO", lambda r: f"ciod: generated {r.randint(1, 128)} core files for program /bgl/apps/run{r.randint(1, 50)}"),
    ("APP", "INFO", lambda r: f"user {r.choice(NAMES)} connected to {ip(r)}"),
    ("MMCS", "INFO", lambda r: "idoproxydb hit ASSERT condition: ASSERT expression=0"),
    ("APP", "WARNING", lambda r: f"ciod: LOGIN chdir(/home/{r.choice(NAMES)}) failed: No such file or directory"),
]

# (BGL 标签, 组件, 级别, 消息模板)
ANOMALY = [
    ("KERNDTLB", "KERNEL", "FATAL", lambda r: "data TLB error interrupt"),
    ("KERNMC", "KERNEL", "FATAL", lambda r: f"machine check interrupt (bit=0x{r.getrandbits(8):02x}): L2 dcache unit data parity error"),
    ("KERNRTSP", "KERNEL", "FATAL", lambda r: f"rts: kernel terminated for reason {r.randint(1000, 1010)}"),
    ("APPREAD", "APP", "FATAL", lambda r: f"ciod: failed to read message prefix on control stream (CioStream socket to {ip(r)}:{r.randint(30000, 40000)})"),
    ("KERNMNTF", "KERNEL", "INFO", lambda r: f"total of {r.randint(100, 999)} ddr error(s) detected and corrected over {r.randint(1, 60)} seconds"),
    # 与正常日志同模板：只有放在异常前后才算异常
    ("KERNCORE", "KERNEL", "INFO", lambda r: f"generating core.{r.randint(1000, 9999)}"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--lines", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    r = random.Random(args.seed)
    t = datetime(2005, 6, 3, 15, 0, 0)
    burst_left = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for _ in range(args.lines):
            t += timedelta(milliseconds=r.randint(10, 3000))
            node = f"R{r.randint(0, 7):02d}-M{r.randint(0, 1)}-N{r.randint(0, 15)}-C:J{r.randint(2, 17):02d}-U{r.randint(1, 2)}1"
            if burst_left == 0 and r.random() < 0.012:
                burst_left = r.randint(3, 15)
            # 异常爆发期间也夹杂少量正常日志
            if burst_left > 0 and r.random() < 0.85:
                burst_left -= 1
                label, comp, level, msg = r.choice(ANOMALY)
                msg = msg(r)
            else:
                label = "-"
                comp, level, msg = r.choice(NORMAL)
                msg = msg(r)
            stamp = int(t.timestamp())
            f.write(f"{label} {stamp} {t:%Y.%m.%d} {node} {t:%Y-%m-%d-%H.%M.%S.%f} {node} RAS {comp} {level} {msg}\n")


if __name__ == "__main__":
    main()
