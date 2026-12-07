# -*- coding: utf-8 -*-
"""
返修 step8 交付物：真·DPRL 基线（TD3 + 非对称 Actor-Critic 特权学习）。

对应审稿意见 R2-1：原文被误引为 "Zhang J et al."，且被错述为
"augments SAC with a 1-D CNN"。原文实际为 Wang J-Q, Yu Z-L, Zhou D,
Shi J-Q, Deng R-R, "Vision-Based Deep Reinforcement Learning of UAV
Autonomous Navigation Using Privileged Information", Drones 2024,
8(12):782, DOI 10.3390/drones8120782，算法名 DPRL
(Distributed Privileged Reinforcement Learning)，网络更新基于 TD3。

【本文件实现的机制（逐条对齐原文）】
1. TD3 六网络：Actor(θ)、Target Actor(θ⁻)、Critic 双 Q(φ1,φ2)、
   Target Critic 双 Q(φ1⁻,φ2⁻)。本实现把它们组织成三个容器属性
   actor / critic(q1Net,q2Net) / targetCritic(q1Net,q2Net) 外加
   targetActor —— 这样 tools/eval_suite.py 的严格加载器（只认
   actor/critic/targetCritic 三个属性）无需改动即可接入。
2. 双 Q 取 min 构造 TD target：y = r + γ(1-d)·min_j Q⁻_j(s', a')。
3. 延迟策略更新（delayed policy update, d=2）：Critic 每次 update 都更新，
   Actor / 全部目标网络 / 学习率调度每 d 次 update 才更新一次。注意本框架
   main/train.py:157 每个 episode 只调用一次 update()，故 d=2 即"每 2 个
   episode 更新一次 Actor"，用 self.updateInterval 计数实现。
4. 目标策略平滑（target policy smoothing）：
   a' = clamp(π⁻(o') + clip(N(0,σ), -c, c), -a_bound, a_bound)，
   σ=0.2、c=0.5（TD3 标准值，对应原文 Algorithm 1 的 target smoothing noise）。
5. 非对称 Actor-Critic / 特权学习（LUPI，原文核心）：
   - Critic 吃精确（无噪）状态 s = 原始 uavState + sensorData；
   - Actor 吃含噪观测 o = s 叠加 Gaussian 噪声并 clip（模拟部分可观测）；
   - 目标 Actor 吃含噪 o'，目标 Critic 吃精确 s'。
   两类特权信息里 "Accurate Perception Information" 适配为"无噪 LiDAR +
   无噪自状态"；"全局障碍地图 / 最近障碍距离惩罚" 不适配（本环境无该接口，
   且奖励已自带 obstaclePenalty），见对照表。
6. 探索噪声：训练期 a = π(o) + N(0,σ_a)，σ_a=0.1 线性退火到 0.02
   （原文 Table 1 的 σ_a=0.1；DDPG 式噪声退火见返修方案风险说明）。

【与原文不适配之处（只能写 adapted，不能写 strictly adopt）】
- 原作：深度图输入 + 4 维动作(vx,vy,vz,yaw rate) + 8 维自状态 + 真机；
  本文：512 束 2D LiDAR + 3 维动作 + 7 维 UAV 状态 + Gymnasium 仿真。
- 原作加噪顺序 salt-and-pepper → Gaussian → motion blur 是深度图专属；
  1D LiDAR 只保留 Gaussian + clip。
- 原作在回放池同时存 s 与 o；本文回放池只存精确 s（框架契约所限），
  训练期按同一噪声分布即时重建 o —— 统计等价，见对照表。
- 推理期（deterministic=True）不加观测噪声与探索噪声：部署策略用仿真给出的
  精确传感器量，是比训练更"干净"的条件，属仿真简化的诚实声明。

【契约】
take_action(stateDict, deterministic=False) -> (action[B,3] np.ndarray, 0.0)
update(batchData, envLevel) -> dict
checkPointModules 与同族同构（含 actor/critic/targetCritic 供严格加载器）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navigation.baseNavigationAlgorithm import BaseNavigationAlgorithm


# --------------------------------------------------------------------------- #
# 感知层：把 (7 维自状态, 512 束 LiDAR) 编码成 64 维特征。
# 1D CNN 分支是对原文深度图 CNN 的适配（512 束 → 1D 信号）。
# Actor / 两个 Critic / 各自的目标网络都有独立实例（TD3 标准做法）。
# --------------------------------------------------------------------------- #
class LidarEncoder(nn.Module):
    def __init__(self, numBeams: int = 512, outDim: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8, 128), nn.ReLU(),
            nn.Linear(128, outDim),
        )

    def forward(self, lidar: torch.Tensor) -> torch.Tensor:
        x = lidar.unsqueeze(1)          # [B, 1, 512]
        x = self.conv(x)               # [B, 64, 8]
        x = torch.flatten(x, 1)        # [B, 512]
        return self.fc(x)              # [B, 32]


class StateEncoder(nn.Module):
    def __init__(self, stateDim: int = 7, outDim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(stateDim, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, outDim), nn.ReLU(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class Perception(nn.Module):
    """拼接式特征融合：state(32) + lidar(32) -> 64 维。"""
    def __init__(self, stateDim: int = 7, numBeams: int = 512, outDim: int = 32):
        super().__init__()
        self.stateEncoder = StateEncoder(stateDim, outDim)
        self.lidarEncoder = LidarEncoder(numBeams, outDim)

    def forward(self, uavState: torch.Tensor, sensorData: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.stateEncoder(uavState), self.lidarEncoder(sensorData)], dim=-1
        )  # [B, 64]


def _orthogonalInit(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


# --------------------------------------------------------------------------- #
# Actor：确定性策略，输出 tanh * actionBound。原文用 Leaky ReLU 防 tanh 梯度
# 消失（dprl.txt:658-660），本文沿用 ReLU 家族 + 输出层小初始化。
# --------------------------------------------------------------------------- #
class Actor(nn.Module):
    def __init__(self, stateDim=7, numBeams=512, hiddenDim=256,
                 actionDim=3, actionBound=2.0, featureDim=64):
        super().__init__()
        self.actionBound = float(actionBound)
        self.perception = Perception(stateDim, numBeams, featureDim // 2)
        self.head = nn.Sequential(
            nn.Linear(featureDim, hiddenDim), nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim), nn.ReLU(),
            nn.Linear(hiddenDim, actionDim), nn.Tanh(),
        )
        nn.init.uniform_(self.head[-2].weight, -3e-3, 3e-3)
        nn.init.constant_(self.head[-2].bias, 0.0)

    def forward(self, uavState, sensorData):
        feat = self.perception(uavState, sensorData)
        return self.head(feat) * self.actionBound


class _QNet(nn.Module):
    def __init__(self, stateDim=7, numBeams=512, hiddenDim=256,
                 actionDim=3, featureDim=64):
        super().__init__()
        self.perception = Perception(stateDim, numBeams, featureDim // 2)
        self.head = nn.Sequential(
            nn.Linear(featureDim + actionDim, hiddenDim), nn.ReLU(),
            nn.Linear(hiddenDim, hiddenDim), nn.ReLU(),
            nn.Linear(hiddenDim, 1),
        )

    def forward(self, uavState, sensorData, action):
        feat = self.perception(uavState, sensorData)
        return self.head(torch.cat([feat, action], dim=-1))


class Critic(nn.Module):
    """双 Q 容器：q1Net / q2Net（同构、独立初始化）。"""
    def __init__(self, stateDim=7, numBeams=512, hiddenDim=256,
                 actionDim=3, featureDim=64):
        super().__init__()
        kw = dict(stateDim=stateDim, numBeams=numBeams, hiddenDim=hiddenDim,
                  actionDim=actionDim, featureDim=featureDim)
        self.q1Net = _QNet(**kw)
        self.q2Net = _QNet(**kw)

    def forward(self, uavState, sensorData, action):
        return self.q1Net(uavState, sensorData, action), self.q2Net(uavState, sensorData, action)

    def getQ1(self, uavState, sensorData, action):
        return self.q1Net(uavState, sensorData, action)


# --------------------------------------------------------------------------- #
# 主算法
# --------------------------------------------------------------------------- #
class DPRLTD3(BaseNavigationAlgorithm):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.device = getattr(cfg, "device", "cuda:0")
        self.actionDim = 3
        self.actionBound = float(getattr(cfg, "actionBound", 2.0))

        _uav = getattr(cfg, "uav", None)
        _sensor = getattr(_uav, "sensor", None) if _uav is not None else None
        self.stateDim = int(getattr(_uav, "stateDim", 7)) if _uav is not None else 7
        self.radarDim = int(getattr(_sensor, "numBeams", 512)) if _sensor is not None else 512
        self.hiddenDim = int(getattr(cfg, "td3HiddenDim", 256))
        self.featureDim = 64

        self.gamma = float(getattr(cfg, "gamma", 0.99))
        self.tau = float(getattr(cfg, "tau", 0.005))
        self.maxGradNorm = float(getattr(cfg, "maxGradNorm", 1.0))
        # 本框架 cfg.targetUpdateInterval=2；在 TD3 里复用为延迟策略更新间隔 d
        self.policyDelay = int(getattr(cfg, "targetUpdateInterval", 2))

        # 观测噪声（Actor 侧，模拟部分可观测 / 特权学习的"非特权"输入）
        self.obsNoiseEnabled = bool(getattr(cfg, "td3ObsNoise", True))
        self.stateNoiseStd = float(getattr(cfg, "td3StateNoiseStd", 0.016))  # 原文 odometry σ
        self.lidarNoiseStd = float(getattr(cfg, "td3LidarNoiseStd", 0.05))
        self.obsNoiseClip = float(getattr(cfg, "td3NoiseClip", 0.1))
        # 探索噪声（动作侧）
        self.exploreStd0 = float(getattr(cfg, "td3ExploreStd0", 0.1))
        self.exploreStdMin = float(getattr(cfg, "td3ExploreStdMin", 0.02))
        self.exploreAnneal = float(getattr(cfg, "td3ExploreAnnealEpisodes", 10000))
        # 目标策略平滑
        self.targetPolicyNoise = float(getattr(cfg, "td3TargetPolicyNoise", 0.2))
        self.targetNoiseClip = float(getattr(cfg, "td3TargetNoiseClip", 0.5))

        kw = dict(stateDim=self.stateDim, numBeams=self.radarDim,
                  hiddenDim=self.hiddenDim, actionDim=self.actionDim,
                  actionBound=self.actionBound, featureDim=self.featureDim)
        qkw = dict(stateDim=self.stateDim, numBeams=self.radarDim,
                   hiddenDim=self.hiddenDim, actionDim=self.actionDim,
                   featureDim=self.featureDim)

        self.actor = Actor(**kw).to(self.device)
        self.targetActor = Actor(**kw).to(self.device)
        self.critic = Critic(**qkw).to(self.device)
        self.targetCritic = Critic(**qkw).to(self.device)
        self.targetActor.load_state_dict(self.actor.state_dict())
        self.targetCritic.load_state_dict(self.critic.state_dict())

        _orthogonalInit(self.actor)
        _orthogonalInit(self.critic)
        # 正交初始化后同步目标网络
        self.targetActor.load_state_dict(self.actor.state_dict())
        self.targetCritic.load_state_dict(self.critic.state_dict())

        self.mode = getattr(cfg, "mode", "train")
        if self.mode == "train":
            lrActor = float(getattr(cfg, "learningRateActor", 1e-4))
            lrCritic = float(getattr(cfg, "learningRateCritic", 1e-4))
            self.actorOptimizer = torch.optim.Adam(self.actor.parameters(), lr=lrActor)
            self.criticOptimizer = torch.optim.Adam(self.critic.parameters(), lr=lrCritic)
            self.actorScheduler = torch.optim.lr_scheduler.StepLR(
                self.actorOptimizer,
                step_size=int(getattr(cfg, "actorLrStepSize", 5000)),
                gamma=float(getattr(cfg, "actorLrDecay", 0.95)))
            self.criticScheduler = torch.optim.lr_scheduler.StepLR(
                self.criticOptimizer,
                step_size=int(getattr(cfg, "criticLrStepSize", 5000)),
                gamma=float(getattr(cfg, "criticLrDecay", 0.95)))
        else:
            self.actorOptimizer = None
            self.criticOptimizer = None
            self.actorScheduler = None
            self.criticScheduler = None

        # 评估器 / 框架兼容属性：TD3 无熵温度，但保留 difficultyLevel、updateInterval
        self.difficultyLevel = 1
        self.updateInterval = 0
        # actor / critic / targetCritic 三个容器必须存在（eval_suite 严格加载器红线）
        self.checkPointModules = [
            "actor", "critic", "targetCritic", "targetActor",
            "actorOptimizer", "criticOptimizer", "actorScheduler", "criticScheduler",
            "difficultyLevel", "updateInterval",
        ]

    # ---------------- 观测构造 ---------------- #
    def _buildObservation(self, stateDict):
        uavState = torch.as_tensor(
            np.asarray(stateDict["uavState"], dtype=np.float32), device=self.device)
        sensorData = torch.as_tensor(
            np.asarray(stateDict["sensorData"], dtype=np.float32), device=self.device)
        if uavState.dim() == 1:
            uavState = uavState.unsqueeze(0)
        if sensorData.dim() == 1:
            sensorData = sensorData.unsqueeze(0)
        return uavState, sensorData

    def _noisyObservation(self, uavState, sensorData):
        """Actor 侧含噪观测 o：Gaussian + clip（1D LiDAR 只保留这一步）。"""
        if not self.obsNoiseEnabled:
            return uavState, sensorData
        ns = (torch.randn_like(uavState) * self.stateNoiseStd).clamp(
            -self.obsNoiseClip, self.obsNoiseClip)
        nl = (torch.randn_like(sensorData) * self.lidarNoiseStd).clamp(
            -self.obsNoiseClip, self.obsNoiseClip)
        return uavState + ns, sensorData + nl

    # ---------------- 动作 ---------------- #
    def take_action(self, stateDict, deterministic: bool = False):
        uavState, sensorData = self._buildObservation(stateDict)
        with torch.no_grad():
            if deterministic:
                au, al = uavState, sensorData
            else:
                au, al = self._noisyObservation(uavState, sensorData)
            action = self.actor(au, al)
            if not deterministic:
                frac = min(self.updateInterval / max(self.exploreAnneal, 1.0), 1.0)
                std = self.exploreStd0 + (self.exploreStdMin - self.exploreStd0) * frac
                action = action + torch.randn_like(action) * std
                action = action.clamp(-self.actionBound, self.actionBound)
        return action.detach().cpu().numpy(), 0.0

    # ---------------- 更新 ---------------- #
    def _softUpdate(self, src: nn.Module, tgt: nn.Module) -> None:
        for p, tp in zip(src.parameters(), tgt.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

    def update(self, batchData, envLevel) -> dict:
        self.updateInterval += 1
        self.difficultyLevel = int(envLevel)

        # s / s'：精确（特权）状态，给 Critic 与目标 Critic
        su, sl = self._buildObservation(batchData["states"])
        nsu, nsl = self._buildObservation(batchData["nextStates"])
        # o / o'：含噪观测，给 Actor 与目标 Actor
        ou, ol = self._noisyObservation(su, sl)
        nou, nol = self._noisyObservation(nsu, nsl)

        actions = torch.as_tensor(
            np.asarray(batchData["actions"], dtype=np.float32), device=self.device)
        rewards = torch.as_tensor(
            np.asarray(batchData["rewards"], dtype=np.float32), device=self.device).unsqueeze(1)
        dones = torch.as_tensor(
            np.asarray(batchData["dones"], dtype=np.float32), device=self.device).unsqueeze(1)

        result = {"updateInterval": self.updateInterval}
        with torch.no_grad():
            # 目标策略平滑：a' = clamp(pi^-(o') + clip(N(0,σ),-c,c))
            noise = (torch.randn_like(actions) * self.targetPolicyNoise).clamp(
                -self.targetNoiseClip, self.targetNoiseClip)
            nextAction = (self.targetActor(nou, nol) + noise).clamp(
                -self.actionBound, self.actionBound)
            tq1, tq2 = self.targetCritic(nsu, nsl, nextAction)
            targetQ = rewards + (1.0 - dones) * self.gamma * torch.min(tq1, tq2)

        # Critic 更新（每次 update 都做）
        q1, q2 = self.critic(su, sl, actions)
        criticLoss = F.mse_loss(q1, targetQ) + F.mse_loss(q2, targetQ)
        self.criticOptimizer.zero_grad()
        criticLoss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.maxGradNorm)
        self.criticOptimizer.step()
        result["criticLoss"] = float(criticLoss.detach().cpu())

        # 延迟策略更新
        if self.updateInterval % max(1, self.policyDelay) == 0:
            actorAction = self.actor(ou, ol)
            # 非对称：Critic 用精确 s 评估 Actor（含噪 o）产生的动作
            actorLoss = -self.critic.getQ1(su, sl, actorAction).mean()
            self.actorOptimizer.zero_grad()
            actorLoss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.maxGradNorm)
            self.actorOptimizer.step()
            result["actorLoss"] = float(actorLoss.detach().cpu())

            self._softUpdate(self.actor, self.targetActor)
            self._softUpdate(self.critic, self.targetCritic)
            self.actorScheduler.step()
            self.criticScheduler.step()
        return result

    # ---------------- 自备存/取（框架实际走 save_checkPoint / load_checkPoint） ---- #
    def save_model(self, path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "targetActor": self.targetActor.state_dict(),
            "critic": self.critic.state_dict(),
            "targetCritic": self.targetCritic.state_dict(),
        }, path)

    def load_model(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(state["actor"])
        self.targetActor.load_state_dict(state["targetActor"])
        self.critic.load_state_dict(state["critic"])
        self.targetCritic.load_state_dict(state["targetCritic"])


if __name__ == "__main__":
    pass
