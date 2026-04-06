from dataclasses import dataclass

@dataclass
class Region:
    x0: int
    y0: int
    x1: int
    y1: int

    def normalized(self) -> "Region":
        ax0, ax1 = sorted((self.x0, self.x1))
        ay0, ay1 = sorted((self.y0, self.y1))
        return Region(ax0, ay0, ax1, ay1)

    def width(self) -> int:
        return abs(self.x1 - self.x0)

    def height(self) -> int:
        return abs(self.y1 - self.y0)
