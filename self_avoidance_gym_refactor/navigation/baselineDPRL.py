# -*- coding: utf-8 -*-
"""
返修 step8：旧版 DPRL 基线（SAC + 1-D CNN）已整体迁移到
navigation/DPRL_legacy.py 并保留不删（R2-1 要求保留旧结果可复现性）。

本文件只做薄转发：让 benchmark_model_complexity.py、
statistical_significance_test.py、tools/eval_suite.py、
common/global_mappings.py 里既有的
`from navigation.baselineDPRL import ...` 继续可用，零改动。

新的真·DPRL（TD3 + 非对称特权学习）是 navigation/baselineDPRLTD3.py
里的 DPRLTD3，注册名 "DPRLTD3"。
"""
from navigation.DPRL_legacy import (  # noqa: F401
    Actor,
    Critic,
    DPRLCNNProcessor,
    StateProcessor,
    GatedFusion,
    DPRLSAC,
)

__all__ = ["Actor", "Critic", "DPRLCNNProcessor", "StateProcessor", "GatedFusion", "DPRLSAC"]
