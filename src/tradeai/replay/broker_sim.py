"""Simulated broker: fills at the next bar's open with spread + slippage, tracks position and P&L."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Fill:
    time: object
    qty: float          # signed change in position (fraction of equity)
    price: float
    cost: float         # cost in equity fraction


@dataclass
class BrokerSim:
    spread_bps: float = 1.0
    slippage_bps: float = 0.5
    position: float = 0.0       # fraction of equity, -1..1
    equity: float = 1.0
    last_price: float | None = None
    fills: list = field(default_factory=list)

    def mark(self, price: float) -> None:
        if self.last_price is not None and self.position:
            self.equity *= 1 + self.position * (price / self.last_price - 1)
        self.last_price = price

    def target(self, time, target_pos: float, price: float) -> None:
        delta = target_pos - self.position
        if abs(delta) < 1e-9:
            return
        self.mark(price)
        cost = abs(delta) * (self.spread_bps + self.slippage_bps) / 1e4
        self.equity *= 1 - cost
        self.fills.append(Fill(time, delta, price, cost))
        self.position = target_pos
