"""运行双端事实查询、半连接和共享链路上的离散事件回放。"""

import heapq
import math
from collections import Counter, defaultdict
from itertools import count

from network import Transport

BATCH = 32


class Replay:
    """对一批并发查询排程。评估用见证标签不会进入协议。"""

    def __init__(self, snapshot, rate, snf, budget, directories, nodes, cloud, hubs, mode):
        """初始化链路账户、实体方向目录与事件队列。"""
        self.transport = Transport(snapshot, rate, snf, budget)
        self.directories, self.nodes, self.cloud = directories, nodes, cloud
        self.hubs, self.mode = hubs, mode
        self.sequence = count()
        self.events = []
        self.states = []

    def event(self, at, action, *args):
        """压入有确定并列顺序的、已经满足释放条件的事件。"""
        if at is not None:
            heapq.heappush(self.events, (at, next(self.sequence), action, args))

    def choose(self, state, release, deadline):
        """用目录计数和窗口预排选择方向与汇合点。"""
        tables = state["tables"]
        totals = [sum(map(len, table.values())) for table in tables]
        short = min(range(2), key=totals.__getitem__)
        if self.mode not in ("adaptive", "adaptive_fixed", "adaptive_parallel"):
            chosen = {"left": 0, "right": 1, "degree": short}.get(self.mode)
            return self.hubs[0], chosen
        outcomes = []
        hubs = self.hubs[:1] if self.mode == "adaptive_fixed" else (*self.hubs[:2], self.cloud)
        orders = (None,) if self.mode == "adaptive_parallel" else (None, short, 1 - short)
        for hub in hubs:
            control = self.transport.best(self.cloud, hub, release, 32, deadline)
            if control is None:
                continue
            at = control[0]
            # 只使用目录记录大小，估计各侧最早的一个可用回复。
            for first in orders:
                start = [at, at]
                arrivals = []
                for direction in ((0, 1) if first is None else (first, 1 - first)):
                    possible = []
                    for client, values in tables[direction].items():
                        request = 32 if first in (None, direction) else 96
                        got = self.transport.best(hub, self.nodes[client], start[direction], request, deadline)
                        if got is not None:
                            reply = self.transport.best(
                                self.nodes[client], hub, got[0] + 0.2,
                                24 + 8 * min(len(values), BATCH), deadline,
                            )
                            if reply is not None:
                                possible.append(reply[0])
                    arrival = min(possible, default=math.inf) if tables[direction] else start[direction]
                    arrivals.append(arrival)
                    if first == direction:
                        start[1 - direction] = arrival
                if math.isinf(max(arrivals)):
                    continue
                final = self.transport.best(hub, self.cloud, max(arrivals) + 0.1, 36, deadline)
                if final:
                    estimated = sum(totals) if first is None else totals[first] * 2 + totals[1 - first] * 0.1
                    outcomes.append((final[0] + estimated * 0.02, estimated, hub, first))
        if outcomes:
            best = min(outcomes, key=lambda item: item[:3])
            return best[2], best[3]
        return self.hubs[0], None

    def transmit(self, state, source, target, at, size, kind):
        """发送一个协议消息并保存到达失败的阶段。"""
        deadline = state["deadline"]
        arrival = (self.transport.send(source, target, at, size, deadline, kind)
                   if at <= deadline else None)
        if arrival is None:
            state["failures"][kind + ":" + (self.transport.last_failure if at <= deadline else "late")] += 1
        return arrival

    def launch(self, at, index):
        """选择汇合点并向其发送查询控制消息。"""
        state = self.states[index]
        hub, first = self.choose(state, at, state["deadline"])
        state.update(hub=hub, first=first)
        arrival = self.transmit(state, self.cloud, hub, at, 32, "control")
        self.event(arrival, self.dispatch, index)

    def dispatch(self, at, index):
        """派发双向请求或半连接的第一侧请求。"""
        state = self.states[index]
        if any(not table for table in state["tables"]):
            self.close(at, index)
            return
        sides = (0, 1) if state["first"] is None else (state["first"],)
        for direction in sides:
            self.request(at, index, direction, None)

    def request(self, at, index, direction, keep):
        """派发一侧的请求，半连接下推只携带本批新增中间实体。"""
        state = self.states[index]
        for client in state["tables"][direction]:
            state["pending"] += 1
            arrival = self.transmit(state, state["hub"], self.nodes[client], at,
                                    32 + (4 * len(keep) if keep else 0),
                                    "request" if keep is None else "filter")
            self.event(arrival, self.client, index, direction, client, keep)

    def client(self, at, index, direction, client, keep):
        """模拟客户端单跳检索，并按固定批大小释放局部响应。"""
        state = self.states[index]
        items = self.read_records(state, direction, client, keep)
        batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)] or [[]]
        arrivals = []
        for i, batch in enumerate(batches):
            arrival = self.transmit(state, self.nodes[client], state["hub"], at + 0.2 + 0.02 * i,
                                    24 + 8 * len(batch), "left_reply" if direction == 0 else "right_reply")
            arrivals.append(arrival)
            self.event(arrival, self.arrive, index, direction, batch)
        if all(value is not None for value in arrivals):
            self.event(max(arrivals), self.finished, index)

    def read_records(self, state, direction, client, keep):
        """读取对应客户端的本地索引，并应用请求里的候选约束。"""
        return [pair for pair in state["tables"][direction][client]
                if pair[0] not in state["endpoints"] and (keep is None or pair[0] in keep)]

    def downstream_middles(self, state, middle_ids):
        """将新到达的不同中间实体交给另一侧。"""
        return frozenset(middle_ids)

    def arrive(self, at, index, direction, batch):
        """索引到达记录，输出新发现的见证，并触发下批半连接请求。"""
        state = self.states[index]
        mine, other = state["sides"][direction], state["sides"][1 - direction]
        new = set()
        middle_ids = set()
        for middle, relation in batch:
            if middle not in mine:
                middle_ids.add(middle)
            if relation in mine[middle]:
                continue
            mine[middle].add(relation)
            for opposite in other.get(middle, ()):
                new.add((relation, middle, opposite) if direction == 0 else (opposite, middle, relation))
        if direction == state["first"] and middle_ids:
            keep = self.downstream_middles(state, middle_ids)
            if keep:
                self.request(at + 0.05, index, 1 - direction, keep)
        ordered = sorted(new)
        for start in range(0, len(ordered), BATCH):
            part = ordered[start:start + BATCH]
            arrival = self.transmit(state, state["hub"], self.cloud, at + 0.1, 24 + 12 * len(part), "witness")
            if arrival is not None:
                state["last_data"] = max(state["last_data"], arrival)
                self.event(arrival, self.deliver, index, part)
            else:
                state["result_loss"] = True

    def finished(self, at, index):
        """登记完整本地响应，所有下推和数据完成后发送覆盖确认。"""
        state = self.states[index]
        state["pending"] -= 1
        if state["pending"] == 0 and not state["result_loss"]:
            self.close(at, index)

    def close(self, at, index):
        """把覆盖确认安排在已发送的见证之后。"""
        state = self.states[index]
        arrival = self.transmit(state, state["hub"], self.cloud, max(at, state["last_data"]), 24, "complete")
        if arrival is not None:
            state["complete"] = arrival

    def deliver(self, at, index, part):
        """将确实到云的见证加入结果并记录首条时刻。"""
        state = self.states[index]
        state["received"].update(part)
        state["first_result"] = min(at, state["first_result"])

    def run(self, requests):
        """回放释放、到达和处理事件，并返回逐查询状态。"""
        for index, (endpoints, release, deadline) in enumerate(requests):
            self.states.append({
                "endpoints": endpoints, "release": release, "deadline": deadline,
                "tables": self.tables_for(index, endpoints),
                "index": index,
                "sides": [defaultdict(set), defaultdict(set)], "received": set(), "pending": 0,
                "first_result": math.inf, "complete": None, "last_data": release,
                "result_loss": False, "failures": Counter(),
            })
            self.event(release, self.launch, index)
        while self.events:
            at, _, action, args = heapq.heappop(self.events)
            action(at, *args)
        self.transport.validate()
        return self.states

    def tables_for(self, index, endpoints):
        """按两端实体查询出边和入边持有者清单。"""
        return [self.directories[i].get(entity, {}) for i, entity in enumerate(endpoints)]
