"""在 Metro 有向链路窗口上为查询消息预留逐跳资源。"""

import bisect
import math
from collections import defaultdict
from functools import lru_cache
from itertools import islice

import networkx as nx


class Snapshot:
    """表示一份固定链路轨迹，供所有策略共享候选物理路径。"""

    def __init__(self, record):
        """读取有向邻接和非重叠的链路容量窗口。"""
        self.round = record["round"]
        self.seed = record["seed"]
        self.horizon = record["horizon"]
        self.graph = nx.DiGraph()
        self.windows = defaultdict(list)
        for start, end, left, right, count in record["windows"]:
            start, end, left, right = map(int, (start, end, left, right))
            assert 0 <= left < right <= self.horizon and count > 0
            windows = self.windows[start, end]
            if windows and windows[-1][1:] == (left, count):
                windows[-1] = (windows[-1][0], right, count)
            else:
                assert not windows or windows[-1][1] <= left
                windows.append((left, right, count))
            self.graph.add_edge(start, end)

    @lru_cache(maxsize=None)
    def paths(self, source, target):
        """缓存至多四条最短简单路径，供两种缓存模式共同使用。"""
        if source == target:
            return ((),)
        try:
            return tuple(tuple(zip(path, path[1:]))
                         for path in islice(nx.shortest_simple_paths(self.graph, source, target), 4))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return ()


class Transport:
    """按分配顺序预留有向链路，并计量每个消息使用的物理资源。"""

    def __init__(self, snapshot, rate, snf, budget=math.inf):
        """初始化单条轨迹上的链路占用与全局逐跳字节预算。"""
        self.snapshot, self.rate, self.snf = snapshot, rate, snf
        self.budget = budget
        self.booked = defaultdict(list)
        self.hop_bytes = self.messages = self.hops = 0
        self.waiting_hops = self.failed = self.budget_failed = 0
        self.kinds = defaultdict(int)
        self.last_failure = None

    def slot(self, edge, release, size, deadline):
        """找一个完整容纳报文且与已预约区间不重叠的链路窗口。"""
        busy = self.booked.get(edge, ())
        for start, end, count in self.snapshot.windows.get(edge, ()):
            duration = size / (self.rate * count)
            now = max(start, release)
            limit = min(end, deadline)
            if now + duration > limit + 1e-9:
                continue
            if busy:
                offset = bisect.bisect_right(busy, (now, math.inf))
                if offset and busy[offset - 1][1] > now:
                    now = busy[offset - 1][1]
                while offset < len(busy) and now + duration > busy[offset][0] + 1e-9:
                    now = max(now, busy[offset][1])
                    offset += 1
            if now + duration <= limit + 1e-9:
                return (now, now + duration)
        return None

    def route(self, path, release, size, deadline):
        """允许源端等候，按模式决定传输中继可否等待下一个窗口。"""
        if not self.snf:
            return self.contiguous(path, release, deadline, size, deadline, 0.0, ())
        reservations = []
        current = release
        for edge in path:
            times = self.slot(edge, current, size, deadline)
            if times is None:
                return None
            start, current = times
            reservations.append((edge, start, current))
        return current, reservations

    def contiguous(self, path, low, high, size, deadline, elapsed, offsets):
        """交集各跳可用起发区间，保证消息在中继立即转发。"""
        if not path:
            return low + elapsed, [(edge, low + start, low + end) for edge, start, end in offsets]
        edge = path[0]
        busy = self.booked.get(edge, ())
        for start, end, count in self.snapshot.windows.get(edge, ()):
            duration = size / (self.rate * count)
            limit = min(end, deadline)
            free = max(start, low + elapsed)
            if free + duration > limit + 1e-9 or free > high + elapsed + 1e-9:
                continue
            i = bisect.bisect_right(busy, (free, math.inf))
            if i and busy[i - 1][1] > free:
                free = busy[i - 1][1]
            while free + duration <= limit + 1e-9 and free <= high + elapsed + 1e-9:
                next_busy = busy[i][0] if i < len(busy) else math.inf
                upper = min(limit - duration, high + elapsed, next_busy - duration)
                if free <= upper + 1e-9:
                    result = self.contiguous(
                        path[1:], max(low, free - elapsed), min(high, upper - elapsed),
                        size, deadline, elapsed + duration, offsets + ((edge, elapsed, elapsed + duration),),
                    )
                    if result is not None:
                        return result
                if i >= len(busy):
                    break
                free = max(free, busy[i][1])
                i += 1
        return None

    def best(self, source, target, release, size, deadline):
        """在共同路径集合内选择最早到达、再最少跳的安排。"""
        if release > deadline + 1e-9:
            return None
        candidates = []
        for path in self.snapshot.paths(source, target):
            if len(path) * size + self.hop_bytes > self.budget:
                continue
            result = self.route(path, release, size, deadline)
            if result is not None:
                candidates.append(result)
        return min(candidates, key=lambda pair: (pair[0], len(pair[1]))) if candidates else None

    def send(self, source, target, release, size, deadline, kind):
        """原子预留可行的全路径。发送失败时保留超时或预算分类。"""
        self.last_failure = None
        result = self.best(source, target, release, size, deadline)
        if result is None:
            paths = self.snapshot.paths(source, target)
            if paths and all(len(path) * size + self.hop_bytes > self.budget for path in paths):
                self.budget_failed += 1
                self.last_failure = "budget"
            else:
                self.failed += 1
                self.last_failure = "window"
            return None
        arrival, intervals = result
        for i, (edge, start, finish) in enumerate(intervals):
            bisect.insort(self.booked[edge], (start, finish))
            if i and start > intervals[i - 1][2] + 1e-8:
                self.waiting_hops += 1
        self.hop_bytes += len(intervals) * size
        self.kinds[kind] += len(intervals) * size
        self.messages += bool(intervals)
        self.hops += len(intervals)
        return arrival

    def validate(self):
        """检查发送预约无重叠，且未突破全局逐跳预算。"""
        assert self.hop_bytes <= self.budget
        for intervals in self.booked.values():
            assert all(first[1] <= second[0] + 1e-8 for first, second in zip(intervals, intervals[1:]))
