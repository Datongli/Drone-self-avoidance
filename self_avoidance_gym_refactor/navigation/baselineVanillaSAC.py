# -*- coding: utf-8 -*-
"""
vanilla SAC 基线（返修 step4 交付物，对应审稿意见 R1-5 与 R4-4）

为什么需要这个文件
------------------
仓库里已有的 "SACWithoutTransformerAndGate" 并不是 vanilla SAC：它的策略损失里仍混有
专家动作监督项与随难度衰减的温度系数。审稿人连续两轮要求"真正不使用任何感知模块的
SAC 对照"，因此这里从零实现一版教科书式 SAC：

    观测  = 7 维 UAV 状态 拼接 512 维原始 LiDAR 测距  ->  519 维
    Actor = 519 -> 256 -> 256 -> (mean, logStd) -> tanh * actionBound
    Critic= concat(519, 3) -> 256 -> 256 -> 1，双 Q 同构、独立初始化
    损失  = 标准 SAC 双 Q 软更新 + 自动熵调节

刻意不含的组件（逐条对应审稿人要看的对照）：Transformer、CPE、门控融合、
课程难度熵、行为克隆专家项。

实现口径
--------
* 目标熵取 -dim(A) = -3.0，即标准 SAC 的默认值。
  （主模型 MTransSAC 用 -2.0，此处不复用，因为本文件要代表"标准 SAC"。）
* log_alpha 初始化 log(0.01)，与主模型一致，之后由 alphaLoss 自动调节。
* 软更新每次 update 都做（标准 SAC），不沿用主模型的 targetUpdateInterval 间隔。
* 课程难度 envLevel 只记录用于日志与 checkpoint，不参与任何损失或采样。
* logStd 用 clamp(-20, 2)（标准实现），而非主模型的 tanh*10-10。

与训练/评测框架的契约
--------------------
* take_action(stateDict, deterministic=False) -> (action[B,3] ndarray, 0.0)
* update(batchData, envLevel) -> dict
* checkPointModules 与同族模型同构，可被 main/tools.py 的 save_checkPoint/load_checkPoint 直接处理
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from navigation.baseNavigationAlgorithm import BaseNavigationAlgorithm

# 标准 SAC 的 log 标准差截断范围
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


def _orthogonalInit(module: nn.Linear, gain: float = np.sqrt(2.0)) -> None:
    """正交初始化一个线性层（标准 SAC 做法）。"""
    nn.init.orthogonal_(module.weight.data, gain=gain)
    if module.bias is not None:
        module.bias.data.fill_(0.0)


class Actor(nn.Module):
    """
    标准 SAC 策略网络。

    与同族模型不同，这里没有状态/雷达两路分支，也没有门控：观测整体拼成一个向量后
    直接进两层 256 的全连接，因此"感知模块"为零，只有通用函数逼近器。
    """

    def __init__(self, obsDim: int = 519, actionDim: int = 3,
                 actionBound: float = 2.0, hiddenDim: int = 256) -> None:
        super().__init__()
        self.obsDim = obsDim
        self.actionDim = actionDim
        self.actionBound = actionBound
        self.hiddenDim = hiddenDim

        self.fc1 = nn.Linear(obsDim, hiddenDim)
        self.fc2 = nn.Linear(hiddenDim, hiddenDim)
        self.meanLayer = nn.Linear(hiddenDim, actionDim)
        self.logStdLayer = nn.Linear(hiddenDim, actionDim)
        self._initWeight()

    def _initWeight(self) -> None:
        _orthogonalInit(self.fc1)
        _orthogonalInit(self.fc2)
        # 输出层小初始化，避免训练初期动作分布过宽
        self.meanLayer.weight.data.uniform_(-3e-3, 3e-3)
        self.meanLayer.bias.data.uniform_(-3e-3, 3e-3)
        self.logStdLayer.weight.data.uniform_(-3e-3, 3e-3)
        self.logStdLayer.bias.data.fill_(-2.0)

    def forward(self, obs: torch.Tensor) -> tuple:
        """
        :param obs: [batchSize, obsDim]
        :return: (mean [B, actionDim], logStd [B, actionDim])
        """
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        mean = self.meanLayer(x)
        logStd = torch.clamp(self.logStdLayer(x), LOG_STD_MIN, LOG_STD_MAX)
        return mean, logStd

    def getAction(self, obs: torch.Tensor, deterministic: bool = False) -> tuple:
        """
        采样动作并给出对应的对数概率（含 tanh 与动作上限的雅可比修正）。

        :return: (action [B, actionDim], logProb [B, 1])
        """
        mean, logStd = self.forward(obs)
        std = logStd.exp()
        normal = Normal(mean, std)
        z = mean if deterministic else normal.rsample()
        action = torch.tanh(z) * self.actionBound
        # tanh 变换的雅可比修正用数值稳定形式：-log(1 - tanh(z)^2) = 2*(log2 - z - softplus(-2z))
        logProb = normal.log_prob(z) - (2 * (np.log(2) - z - F.softplus(-2 * z))) - np.log(self.actionBound)
        logProb = logProb.sum(dim=-1, keepdim=True)
        return action, logProb


class _QNet(nn.Module):
    """单个 Q 网络：concat(obs, action) -> 256 -> 256 -> 1。"""

    def __init__(self, inputDim: int, hiddenDim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(inputDim, hiddenDim)
        self.fc2 = nn.Linear(hiddenDim, hiddenDim)
        self.out = nn.Linear(hiddenDim, 1)
        _orthogonalInit(self.fc1)
        _orthogonalInit(self.fc2)
        self.out.weight.data.uniform_(-3e-3, 3e-3)
        self.out.bias.data.uniform_(-3e-3, 3e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class Critic(nn.Module):
    """双 Q 网络，两路结构相同但参数独立初始化（标准 SAC 的 clipped double Q）。"""

    def __init__(self, obsDim: int = 519, actionDim: int = 3, hiddenDim: int = 256) -> None:
        super().__init__()
        inputDim = obsDim + actionDim
        self.q1Net = _QNet(inputDim, hiddenDim)
        self.q2Net = _QNet(inputDim, hiddenDim)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> tuple:
        x = torch.cat([obs, action], dim=-1)
        return self.q1Net(x), self.q2Net(x)

    def getQ1(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """只算 Q1，用于策略更新（标准 SAC 的加速技巧）。"""
        return self.q1Net(torch.cat([obs, action], dim=-1))


class VanillaSAC(BaseNavigationAlgorithm):
    """标准 SAC：无 Transformer、无 CPE、无门控、无行为克隆、无课程熵。"""

    def __init__(self, cfg) -> None:
        super(VanillaSAC, self).__init__(cfg)
        self.device = getattr(cfg, "device", "cuda:0")
        self.actionDim = 3
        self.actionBound = getattr(cfg, "actionBound", 2.0)

        stateDim = int(getattr(cfg.uav, "stateDim", 7))
        radarDim = int(getattr(cfg.uav.sensor, "numBeams", 512))
        self.obsDim = stateDim + radarDim
        self.hiddenDim = int(getattr(cfg, "vanillaHiddenDim", 256))

        self.gamma = float(getattr(cfg, "gamma", 0.99))
        self.tau = float(getattr(cfg, "tau", 0.005))
        self.maxGradNorm = float(getattr(cfg, "maxGradNorm", 1.0))

        self.actor = Actor(
            obsDim=self.obsDim,
            actionDim=self.actionDim,
            actionBound=self.actionBound,
            hiddenDim=self.hiddenDim,
        ).to(self.device)
        self.critic = Critic(
            obsDim=self.obsDim,
            actionDim=self.actionDim,
            hiddenDim=self.hiddenDim,
        ).to(self.device)
        self.targetCritic = Critic(
            obsDim=self.obsDim,
            actionDim=self.actionDim,
            hiddenDim=self.hiddenDim,
        ).to(self.device)
        self.targetCritic.load_state_dict(self.critic.state_dict())

        # 标准 SAC 的目标熵 = -dim(A)
        self.targetEntropy = -float(self.actionDim)
        self.logAlpha = torch.tensor(np.log(0.01), requires_grad=True, device=self.device)

        if getattr(cfg, "mode", "train") == "train":
            self.alphaOptimizer = torch.optim.Adam(
                [self.logAlpha], lr=getattr(cfg, "learningRateAlpha", 1e-4))
            self.actorOptimizer = torch.optim.Adam(
                self.actor.parameters(), lr=getattr(cfg, "learningRateActor", 1e-4))
            self.criticOptimizer = torch.optim.Adam(
                self.critic.parameters(), lr=getattr(cfg, "learningRateCritic", 1e-4))
            self.actorScheduler = torch.optim.lr_scheduler.StepLR(
                self.actorOptimizer,
                step_size=getattr(cfg, "actorLrStepSize", 5000),
                gamma=getattr(cfg, "actorLrDecay", 0.95))
            self.criticScheduler = torch.optim.lr_scheduler.StepLR(
                self.criticOptimizer,
                step_size=getattr(cfg, "criticLrStepSize", 5000),
                gamma=getattr(cfg, "criticLrDecay", 0.95))
        else:
            self.alphaOptimizer = None
            self.actorOptimizer = None
            self.criticOptimizer = None
            self.actorScheduler = None
            self.criticScheduler = None

        # 课程难度：记录下来供日志与 checkpoint 使用，不参与任何损失或采样
        self.difficultyLevel = 1
        self.updateInterval = 0
        self.checkPointModules = [
            "actor", "critic", "targetCritic",
            "actorOptimizer", "criticOptimizer",
            "actorScheduler", "criticScheduler",
            "logAlpha", "alphaOptimizer",
            "difficultyLevel", "updateInterval",
        ]

    # ------------------------------------------------------------------ #
    # 观测拼接
    # ------------------------------------------------------------------ #
    def _buildObservation(self, stateDict: dict) -> torch.Tensor:
        """把 dict 观测拼成 [B, obsDim] 的浮点张量。"""
        uavState = torch.as_tensor(
            np.asarray(stateDict["uavState"], dtype=np.float32), device=self.device)
        sensorData = torch.as_tensor(
            np.asarray(stateDict["sensorData"], dtype=np.float32), device=self.device)
        if uavState.dim() == 1:
            uavState = uavState.unsqueeze(0)
        if sensorData.dim() == 1:
            sensorData = sensorData.unsqueeze(0)
        return torch.cat([uavState, sensorData], dim=-1)

    # ------------------------------------------------------------------ #
    # 与训练/评测框架的接口
    # ------------------------------------------------------------------ #
    def take_action(self, stateDict: dict, deterministic: bool = False) -> tuple:
        """
        选择动作（支持批量推理）。

        :return: (action ndarray [B, actionDim], 0.0)  第二个返回值是门控信号，
                 本模型无门控，恒为 0.0，仅为与同族接口保持签名一致。
        """
        obs = self._buildObservation(stateDict)
        with torch.no_grad():
            action, _ = self.actor.getAction(obs, deterministic)
        return action.cpu().numpy(), 0.0

    def update(self, batchData: dict, envLevel: int) -> dict:
        """一次标准 SAC 更新：critic -> actor -> alpha -> 软更新。"""
        self.updateInterval += 1
        self.difficultyLevel = int(envLevel)  # 仅记录，不参与损失

        states = self._buildObservation(batchData["states"])
        nextStates = self._buildObservation(batchData["nextStates"])
        actions = torch.as_tensor(
            np.asarray(batchData["actions"], dtype=np.float32), device=self.device)
        rewards = torch.as_tensor(
            np.asarray(batchData["rewards"], dtype=np.float32), device=self.device).unsqueeze(1)
        dones = torch.as_tensor(
            np.asarray(batchData["dones"], dtype=np.float32), device=self.device).unsqueeze(1)

        alpha = self.logAlpha.exp().detach()

        """更新 Critic"""
        with torch.no_grad():
            nextActions, nextLogProb = self.actor.getAction(nextStates)
            nextQ1, nextQ2 = self.targetCritic(nextStates, nextActions)
            nextQ = torch.min(nextQ1, nextQ2) - alpha * nextLogProb
            targetQ = rewards + (1.0 - dones) * self.gamma * nextQ

        currentQ1, currentQ2 = self.critic(states, actions)
        criticLoss = F.mse_loss(currentQ1, targetQ) + F.mse_loss(currentQ2, targetQ)
        self.criticOptimizer.zero_grad()
        criticLoss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.maxGradNorm)
        self.criticOptimizer.step()

        """更新 Actor（标准 SAC 策略损失，无任何附加项）"""
        newActions, logProb = self.actor.getAction(states)
        q1New = self.critic.getQ1(states, newActions)
        actorLoss = (alpha * logProb - q1New).mean()
        self.actorOptimizer.zero_grad()
        actorLoss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.maxGradNorm)
        self.actorOptimizer.step()

        """更新温度参数"""
        alphaLoss = -(self.logAlpha * (logProb + self.targetEntropy).detach()).mean()
        self.alphaOptimizer.zero_grad()
        alphaLoss.backward()
        self.alphaOptimizer.step()

        """软更新目标网络（标准 SAC 每次更新都做）"""
        self._softUpdateTargetNetwork()

        self.actorScheduler.step()
        self.criticScheduler.step()

        return {
            "criticLoss": criticLoss.item(),
            "actorLoss": actorLoss.item(),
            "alphaLoss": alphaLoss.item(),
            "alpha": float(alpha.item()),
            "q1Mean": currentQ1.mean().item(),
            "q2Mean": currentQ2.mean().item(),
        }

    def save_model(self, path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "targetCritic": self.targetCritic.state_dict(),
            "actorOptimizer": self.actorOptimizer.state_dict(),
            "criticOptimizer": self.criticOptimizer.state_dict(),
            "logAlpha": self.logAlpha,
            "alphaOptimizer": self.alphaOptimizer.state_dict(),
        }, path)

    def load_model(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.targetCritic.load_state_dict(checkpoint["targetCritic"])
        self.actorOptimizer.load_state_dict(checkpoint["actorOptimizer"])
        self.criticOptimizer.load_state_dict(checkpoint["criticOptimizer"])
        self.logAlpha = checkpoint["logAlpha"]
        self.alphaOptimizer.load_state_dict(checkpoint["alphaOptimizer"])

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _softUpdateTargetNetwork(self) -> None:
        for targetParam, param in zip(self.targetCritic.parameters(), self.critic.parameters()):
            targetParam.data.copy_(self.tau * param.data + (1.0 - self.tau) * targetParam.data)


if __name__ == "__main__":
    pass
