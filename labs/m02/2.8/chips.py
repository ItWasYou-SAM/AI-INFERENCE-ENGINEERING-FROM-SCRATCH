"""2.8 Lab: turn a row of a data sheet into what a chip can do for an LLM.

    python labs/m02/2.8/chips.py                          # Python only
    python labs/m02/2.8/chips.py --params 8 --bits 16     # another model

All numbers are peak values published by the vendors, for DENSE math. Sources are in the chapter. Real kernels reach less.
"""
import argparse

#        name                      GB   TB/s  FP8 PFLOP/s (dense)
CHIPS = [("NVIDIA H100 SXM",        80, 3.35, 1.979),
         ("NVIDIA H200",           141, 4.80, 1.979),
         ("NVIDIA B200",           180, 8.00, 4.5),
         ("AMD Instinct MI300X",   192, 5.30, 2.61),
         ("AMD Instinct MI355X",   288, 8.00, 5.0),
         ("Google TPU v7",         192, 7.37, 4.614),
         ("AWS Trainium2",         103, 3.00, 1.264),     # 96 GiB; 8 NeuronCores x 158 TFLOP/s
         ("AWS Trainium3",         144, 4.90, 2.5)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=float, default=70.6, help="billions")
    ap.add_argument("--bits", type=float, default=8)
    ap.add_argument("--kv", type=float, default=163.84, help="KV bytes per token, in thousands (Llama-3 70B with an FP8 KV cache)")
    ap.add_argument("--ctx", type=int, default=4000)
    a = ap.parse_args()
    w = a.params * a.bits / 8                              # GB
    print(f"{a.params:g} B parameters at {a.bits:g} bits = {w:.0f} GB of weights; {a.ctx:,} tokens of context per user\n")
    print(f"{'':<22}{'ridge':>12}{'one user':>13}{'chips':>8}{'users per chip':>17}{'batch to fill':>15}")
    print(f"{'':<22}{'FLOP/byte':>12}{'tok/s, max':>13}{'to fit':>8}{'(by memory)':>17}{'the compute':>15}")
    for name, gb, tb, pf in CHIPS:
        ridge = pf * 1e3 / tb
        need = 1
        while need * gb * 0.9 <= w * 1.1:                  # weights plus a little room for KV
            need *= 2
        users = (need * gb * 0.9 - w) / (a.kv * a.ctx / 1e6) / need
        # a decode step does 2 FLOPs per parameter and user, and reads bits/8 bytes per parameter once
        print(f"{name:<22}{ridge:>12.0f}{need * tb * 1e3 / w:>13.0f}{need:>8}{users:>17.0f}{ridge * a.bits / 8 / 2:>15.0f}")
