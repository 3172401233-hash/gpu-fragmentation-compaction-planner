# GPU Fragmentation Compaction Planner

纯 Python 标准库实现的 GPU 显存碎片压缩规划器与安全所有权参考协调器。
它把真实 CUDA 运行时必须保证的所有权、异步 stream 引用、IPC 句柄、
取消和进程崩溃回收抽象为可执行的元数据状态机，并用确定性仿真验证
停顿、成功率、吞吐、P99 和元数据开销约束。

本仓库不依赖 PyTorch/CUDA，也不需要 GPU 即可运行全部测试和验收。

## 解决的故障

- 压缩移动块时，旧进程仍持有 IPC 显存句柄，目标块被提前标记为空闲。
- 另一个 stream 的 kernel/异步拷贝仍引用旧地址，旧内容被搬走或清零后读到脏数据。
- 请求取消后设备映射、stream 引用或等待队列项残留，导致总显存充足但持续 OOM。
- 两个独立分配器使用过期元数据，同时把同一个块标记为空闲。
- 压缩计划没有把 100 ms 停顿和 5% 元数据预算作为硬约束。

## 核心不变量

1. 每个物理块在任一稳定时刻只有一个有效分配所有者；状态迁移使用
   `state + allocation_id + epoch` CAS，只有一个分配器能赢得释放。
2. `MOVING` 和 `MOVE_TARGET` 块不会出现在分配器的空闲候选中。
3. 源块上的活跃 `StreamRef` 或 `IpcLease` 未归零前，move 不能提交，
   源块不能释放、合并或重新分配。
4. 数据复制后校验 checksum；指针表只在复制校验成功后原子切换到目标块并
   递增 `version`；旧源在引用排空后才清空并合并。
5. 取消请求会取消其操作、删除等待项并释放映射；若仍有 IPC/stream 引用，
   分配进入 `release_pending`，最后一个引用释放时完成回收。
6. 进程心跳超时后由 reaper 标记死亡，取消其 stream 操作、关闭其持有的
   IPC lease、释放其拥有的块；其他进程持有的远程 IPC 块继续 pin 住，
   直到持有者关闭或崩溃。
7. 规划器只选择无活跃引用且单步估算停顿不超过 `max_pause_ms` 的块；
   元数据开销超过 `metadata_budget_ratio` 时直接报错。

## 压缩协议

```text
快照(块布局 + stream refs + IPC leases + 等待请求)
  -> 纯函数规划：模拟移动分隔块并合并相邻空闲区间
  -> 预留目标范围：FREE -> MOVE_TARGET
  -> 源块进入 MOVING，拒绝新操作绑定
  -> 复制内容并校验 checksum
  -> 检查 stream/IPC 引用计数为 0
  -> 原子发布新指针/所有者：目标 -> ALLOCATED
  -> 源 -> FREE、清空 checksum、与相邻空闲块合并
  -> 唤醒等待队列
```

规划器的贪心目标是让移动后的最大连续空闲区间增长，直到满足请求大小；
候选评分优先保证目标请求可满足，其次最大化合并后的空闲区间，再最小化
搬移字节和停顿。存在活跃引用或超过停顿预算的块会进入 `blocked`，
不会被计划选中。

## 目录

- `gpu_compaction/model.py`：块、分配、指针、操作、IPC、请求、move 等领域模型和错误。
- `gpu_compaction/pool.py`：区间物理块池、最佳适应分配、精确范围预留、CAS 释放和空闲合并。
- `gpu_compaction/registry.py`：活跃 stream 引用与跨进程 IPC lease 注册表。
- `gpu_compaction/planner.py`：无副作用的碎片压缩规划器和停顿预算。
- `gpu_compaction/coordinator.py`：所有权协调器、请求/等待队列、取消、崩溃回收和 move 状态机。
- `gpu_compaction/metrics.py`：元数据开销核算和 P99 统计。
- `gpu_compaction/simulation.py`：500 请求事件仿真、120 轮串行压缩压力和随机不变量 fuzz。
- `gpu_compaction/acceptance.py`：五个对抗安全场景、性能验收和 JSON 报告。
- `tests/test_compaction.py`：9 个 `unittest` 测试。
- `artifacts/acceptance.json`：最近一次完整验收结果。

## 运行

```bash
python3 -m unittest discover -s tests -v

# 完整端到端验收，写入 artifacts/acceptance.json
python3 -m gpu_compaction
```

完整验收在当前环境约 23 秒，主要来自 120 轮串行压力中反复构造基线/碎片
协调器；普通测试套件约 1 秒。

## API 示例

```python
from gpu_compaction import GpuMemoryCoordinator, CompactionConfig, mib

config = CompactionConfig(
    max_pause_ms=100.0,
    critical_switch_ms=0.25,
    copy_bandwidth_mib_per_ms=512.0,
    metadata_budget_ratio=0.05,
)
coordinator = GpuMemoryCoordinator(mib(64 * 1024), config)
coordinator.register_process("inference-server-0")
coordinator.register_stream("cuda-stream-0", "inference-server-0")

handle = coordinator.allocate(
    pid="inference-server-0",
    size=mib(2048),
    allocator_id="allocator-a",
    stream_id="cuda-stream-0",
    model_generation="v2",
)

plan = coordinator.plan_compaction(mib(3000))
if plan.success:
    for directive in plan.steps:
        coordinator.execute_directive(directive)

coordinator.check_metadata_budget()
coordinator.validate_invariants()
```

更完整的对抗布局见 `gpu_compaction/acceptance.py`，底层协议测试见
`tests/test_compaction.py`。

## 验收结果

最近一次 `python3 -m gpu_compaction` 在 Python 3.14 标准库环境下全部通过：

- 五个安全场景全部通过：交错碎片 OOM、模型热切换新旧代共存、
  移动中 stream/IPC pin、取消后等待者 admitted、心跳崩溃与远程 IPC
  延迟回收、双分配器并发 CAS。
- 500 请求事件仿真：可满足请求成功率 `100%`，最大规划停顿 `2.20 ms`，
  事件仿真吞吐/P99 相对无压缩紧凑基线比率为 `1.0000`。
- 120 轮串行压缩压力：成功率 `100%`，吞吐比率 `0.9290`（门槛 `>= 0.75`），
  P99 比率 `1.0492`（门槛 `<= 1.15`），最大停顿 `2.20 ms`（门槛 `<= 100 ms`）。
- 元数据开销约为总显存的 `0.000035%` 量级（保守记录描述符模型），远低于 `5%`。
- CLI 内 600 步随机操作 fuzz 和测试内 80 步 fuzz 后，物理池全部回收、
  stream/IPC 引用计数归零，且每次关键步骤后通过布局和所有权不变量校验。

## 验证边界与生产落地

当前环境没有 `nvcc`、CUDA、PyTorch 或真实 GPU，因此上述性能数字是
基于可替换成本模型的确定性参考仿真：拷贝带宽假设为 `512 MiB/ms`
（约 512 GiB/s），原子指针/状态切换临界区假设为 `0.20–0.25 ms`。
它验证的是协议正确性和预算核算逻辑，不是真实 CUDA 硬件基准。

接入真实运行时时，应将本状态机映射到：

- 全局所有权账本：共享内存/中央管理进程中的块表、generation/epoch、
  自旋锁或 `flock`，所有分配器通过 CAS 或事务更新。
- Stream 依赖：为每次 kernel/async copy 记录 `CUstream` 和
  `cudaEvent_t`；搬移前在拷贝 stream 上记录事件，源块引用以事件完成
  或 stream 同步为释放条件。
- IPC：登记 `cudaIpcMemHandle`、导出/导入 PID、holder 状态和心跳；
  进程退出时由 runtime/supervisor 关闭句柄，远程 holder 未关闭前继续 pin。
- 指针切换：使用统一虚拟地址映射或 indirection table + generation；
  已捕获旧裸指针的在途操作必须在源块保留期内完成，之后才能清零复用。
- 取消/崩溃：取消请求先取消排队工作并对在途 kernel 做安全 drain；
  进程死亡依赖 OS 关闭本进程句柄，supervisor 心跳超时后执行 reaper。
- 100 ms 停顿：按实测拷贝带宽将大块拆成多个有界 copy chunk，
  只把元数据 CAS、指针发布和 fence 计入 stop-the-world 临界区；
  每次规划前用实测延迟替换成本模型并拒绝超预算计划。
- 5% 元数据预算：把块描述符、等待队列、lease、move session 和分配器
  元数据纳入同一记账器，超预算时拒绝创建新元数据或触发回收/压缩。

## 测试

```bash
python3 -m unittest
```

覆盖规划候选与 pinned 排除、停顿预算、双分配器 epoch CAS、过期释放拒绝、
stream/IPC 双重 pin、移动后校验和与指针更新、取消唤醒、崩溃回收、
随机不变量 fuzz 和串行 SLO 压力。
