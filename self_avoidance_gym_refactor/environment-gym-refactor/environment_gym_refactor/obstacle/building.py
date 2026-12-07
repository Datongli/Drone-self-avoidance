"""
建筑物
"""
from dataclasses import dataclass
from ..environment.coordinate import Coordinate


@dataclass
class Building:
    """建筑物类"""
    x: int | float = 0  # 建筑物中心的x坐标
    y: int | float = 0  # 建筑物中心的y坐标
    halfX: int | float = 0  # 建筑物x方向长度的一半
    halfY: int | float = 0  # 建筑物y方向长度的一半
    height: int | float = 0  # 建筑物的高度
    leftDown: Coordinate = None  # 建筑物左下角的坐标
    rightUp: Coordinate = None  # 建筑物右上角的坐标
    shape: str = "box"  # 形状标记，默认 box（向后兼容）


@dataclass
class Cylinder:
    """圆柱体障碍物（step6 新增，回应审稿人 R4-6 关于障碍物几何单一的意见）。

    对外暴露与 Building 完全同名的接口（x / y / halfX / halfY / height /
    leftDown / rightUp / shape），使通用的放置、遮挡、目标点与无人机生成逻辑
    无需按形状分支即可复用；halfX / halfY 取外接正方形半边长（等于 r），
    leftDown / rightUp 为该外接盒角点。

    真正的圆柱几何只在三处按 shape == "cylinder" 分流：
    uav/sensor.py 射线求交、environment/staticEnvironment.py 碰撞检测与 render。
    """
    x: int | float = 0
    y: int | float = 0
    r: int | float = 0
    height: int | float = 0
    halfX: int | float = 0
    halfY: int | float = 0
    leftDown: Coordinate = None
    rightUp: Coordinate = None
    shape: str = "cylinder"

    def __post_init__(self) -> None:
        self.halfX = self.r
        self.halfY = self.r
        self.leftDown = Coordinate(self.x - self.r, self.y - self.r, 0)
        self.rightUp = Coordinate(self.x + self.r, self.y + self.r, self.height)


if __name__ == '__main__':
    pass
