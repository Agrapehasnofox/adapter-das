# SGLang HCU adapter 算子接口测试进展（2026-12-01）

## 1. 结论与交付状态

**算子全覆盖分析尚未完成；本文件是可复核的阶段性交付，不是全量兼容性验收报告。** 本任务只讨论 SGLang 对 HCU 算子接口的调用、adapter 实现及 dtype/size/语义；L2 模型测试不计入本任务。

当日静态扫描有 654 个跨 provider 的候选表达式，其中 509 个有直接调用等使用、145 个只见导入等引用。654 不是“654 个 HCU 必需算子”；单看 `sgl_kernel.*`，有 132 个直接调用候选，也尚未逐项证明 HCU 可达。当前适配矩阵为 **7 项部分适配、4 项不适配、20 项有源码依据的 HCU 范围外、623 项待确认**。这里的“部分适配”只表示下表明确列出的输入范围通过，不表示该算子全 dtype、shape、layout 或全部后端通过。

| 对象 | 固定来源 |
|---|---|
| SGLang 调用方 | `/work/sglang`，`release/v0.5.22`，commit `baa9befa381511cd4d56f83980951e5a45fffc6d`；测试设置 `PYTHONPATH=/work/sglang/python` |
| adapter 源码 | `/work/adapter-das`，commit `cf9ca3787ba5f916f00c7ab7f1ff93b519ed26b5`，工作分支 `feature/hcu-adapter-daily-verification-20261201` |
| 源码构建 wheel | `sgl-kernel` 与 `hcu-adapter` 均 `0.0.0+dtk2610.torch2130.2611301628.gcf9ca3`；从该源码的 `dist/*.whl` 安装到独立容器 |
| 镜像原装 wheel | `sgl-kernel 0.0.0+dtk2610.torch2130.2611291110.gd2eaeb`；`hcu-adapter 0.5.22+dtk2610.torch2130.2611291110.gd2eaeb`；在另一独立容器验证 |
| 运行环境 | nmz108；镜像 `10.16.1.152:5000/hcu/base_env/sglang:0.5.22-ubuntu22.04-dtk2610-py3.12-20261129-2203`；Python 3.12.12；Torch `2.13.0+dtk2610.2611271203.ga917fe`；HCU BW1101/gfx938 |

两套 wheel 均从容器的 `/usr/local/lib/python3.12/site-packages` 导入。源码 wheel 容器为 `yjl_adapter_ops_1130`；镜像 wheel 容器为 `yjl_adapter_ops_image_1201`。完整环境、操作命令、退出码和问题处理见 `docs/verification/SGLANG_HCU_ADAPTER_DAILY_VERIFICATION_LOG.md`。

## 2. 判定规则

| 标记 | 必要证据 | 本报告中的含义 |
|---|---|
| 选定范围通过，矩阵记“部分适配” | 在 HCU Tensor 上调用到指定 SGLang 包装函数或 adapter 实现；保存输入 dtype、size、布局、参考实现或独立解析期望；实际输出与参考一致；记录两套 wheel 的命令、退出码和日志 | **仅列出的输入组合通过**；缺少其余边界、异常、stride、默认分发或下层 tier 证据时不写“完全适配” |
| 不适配 | 由当前 SGLang 源码允许或上游测试要求的接口及输入，实际 HCU 调用失败或输出与该要求冲突；两套 wheel 均有复现和源码定位 | 区分“导入/接口错误”和“数值/语义冲突”；不把测试预期尚未确认的差异擅自归咎于内核 |
| 待确认 | 静态引用或运行时可解析，但缺平台可达性、合法输入、实际 HCU 执行、参考值、路由或测试范围中的任一关键证据 | 既不计通过，也不直接计 adapter 缺陷；原因逐项见附录 A |

当前扫描器重新解析 SGLang 源码和注册/构建相关位置，不维护固定算子名单。`discover` 的名字和 `probe` 的解析结果只是筛选入口；真正状态由人工审查的执行证据写入当日 evidence JSON 后生成矩阵。当前测试未故意跳过失败、调整容差或修改上游预期。

## 3. 已在指定范围通过的接口：7 项，均为“部分适配”

| 接口与上游位置 | 两套 wheel 已验证的 HCU 输入 | 参考和实际结果 | 尚缺什么 |
|---|---|---|---|
| `sgl_kernel.silu_and_mul`；SGLang `kernels/ops/activation/__init__.py` | fp16、bf16；输入 `[1,8192]`、`[128,8192]`，连续布局。上游参数化文件共该接口 4 case | `forward_native` 为 Torch 参考；`test_fused_op_gpu_parity.py` 选定 case 通过；两套 route trace 各记录 wrapper 接收 HCU Tensor 4 次 | 其他宽度/非对齐、非连续、下层 tier 逐次证明 |
| `sgl_kernel.gelu_and_mul`；同上 | fp16、bf16；`[1,8192]`、`[128,8192]`，连续，4 case | 同一 `forward_native` parity 文件通过；两套 HCU 调用 trace 各 4 次 | 同上 |
| `sgl_kernel.gelu_tanh_and_mul`；同上 | fp16、bf16；`[1,8192]`、`[128,8192]`，连续，4 case | 同一 `forward_native` parity 文件通过；两套 HCU 调用 trace 各 4 次 | 同上 |
| `sgl_kernel.rmsnorm`；SGLang `kernels/ops/layernorm/__init__.py` | fp16、bf16；`[1,4096]`、`[128,4096]`、`[7,2048]`，连续，6 case，epsilon `1e-6` | `forward_native` 参考；上游 parity 通过；两套 trace 各命中 wrapper 6 次，其中 `_lightop_rmsnorm` 3 次 | 其他宽度、stride、全部后端与异常约束 |
| `sgl_kernel.fused_add_rmsnorm`；同上 | fp16、bf16；`[1,4096]`、`[128,4096]`，连续，4 case，epsilon `1e-6` | 对 norm 输出和 residual 均与 `forward_native` 比较；上游 parity 通过，两套 trace 各 4 次 | 本仓另有 **8 个 L1 用例失败**：测试指定 `HCU_FUSED_ADD_RMS_IMPL=torch`，wheel 只接受 `lightop/triton`。这是 tier 合同冲突，尚未证明宽度 128/12289 的数值错误 |
| `sgl_kernel.top_p_renorm_prob`；SGLang `srt/layers/sampler.py` | float32；batch `{1,99,989}` × vocab `{111,32000,128256}` × p `{0.1,0.5,0.9}`，共 27 case；连续归一化概率 | 上游 `test/registered/kernels/ops/sampling/test_renorm.py:70-85` 的阈值/重归一化参考；两套 27 case 通过、trace 各命中 27 次；容差 `rtol=atol=1e-3` 为原上游设置 | 其他 dtype、非连续、特殊概率及逐项 L1 合同 |
| 顶层 `sgl_kernel.fast_topk_v2`；SGLang `srt/layers/attention/dsa/dsa_topk_backend.py:51-69` | 直接桥接：fp16 `[2,5],k=3`；fp32 `[2,5],k=3`、`[2,2049],k=3`、`[2,8193],k=2048`。上游 DSA 包装函数：后三个 fp32 size；`row_starts=[1,2]`、连续布局 | 严格递增分数使预期局部索引可解析计算，脚本逐元素比较**完整输出**；两套 wheel 直接桥接 4 组、上游包装函数 3 组均退出 0，输出模块为 `hcu_adapter.features.dsa.dsa_topk` | 尚未证明业务配置选择 `SGL_KERNEL`、完整 DSA pipeline、并列分数、非连续布局和更多 dtype |

前三项的上游测试容差：fp16 `atol=rtol=1e-2`，bf16 `atol=rtol=2e-2`，均来自原测试文件；RMSNorm/融合 RMSNorm 同样使用这组容差。以上输入多数是连续布局，不能外推至任意 stride。

**证据命令与日志**：两容器均运行 SGLang `test/registered/kernels/ops/activation/test_fused_op_gpu_parity.py`、`layernorm/test_fused_op_gpu_parity.py` 和 `sampling/test_renorm.py`，总体每套 **67 passed、10 failed、3 skipped**；失败属于下节 top-k。命令详见每日日志步骤 8/11，原始文件为 `results/daily-20261201/yjl-{source,image}-upstream-1201.log`、`source-route-trace-1201.json`、`yjl-image-route-trace-1201.json`。DSA 专项命令和输入见日志步骤 19/20；日志为 `dsa-topk-{source,image}-1201.log` 与 `dsa-topk-upstream-{source,image}-1201.log`。五个 adapter AOT 契约文件在两容器各 **124 passed**，这是测试 case 数，不是 124 个独立算子。

## 4. 已复现不适配：4 项

| 接口 | SGLang 期望与输入 | 实际结果和判定 | 影响、建议与证据 |
|---|---|---|---|
| `sgl_kernel.top_k_renorm_prob` | `test/registered/kernels/ops/sampling/test_renorm.py:42-49`：按第 k 位概率阈值保留**所有并列项**后重归一化。float32 连续概率；已复现 `[99,32000],k=10` 和 `[989,128256],k=500` 等；整个参数矩阵 24 个实际执行 case、3 个因 `k>vocab` 按原测试跳过 | 两套 wheel 均在相同 10 个上游 nodeid 失败。adapter `sgl_kernel/sampling.py:26-35` 恰好保留 k 项；并列时参考可保留 k+1，实际仅 k。属于**语义冲突**，不是“某个大 size 必然不支持” | 需由 owner 确认正式并列语义；按上游合同则修 adapter 和本仓 L1 预期。证据 `yjl-{source,image}-upstream-1201.log`、`topk-adapter-repro.log`；复现命令见每日日志步骤 8 |
| QSA 子模块 `sgl_kernel.top_k.fast_topk_v2` | SGLang `srt/layers/attention/qsa/kernel.py:23-49`：HCU Tensor 的 `logits.is_cuda` 路径；`qsa/config.py:16,63-67` 明确允许 block top-k `512/2048`。输入 float32 连续 logits `[2,2049]`、starts `[0,1]`、ends `[2049,2049]`、`k=2048` | 两套 wheel 均在 `from sgl_kernel import top_k` 抛 `ImportError`，专项脚本退出 1；**内核尚未执行，是接口/size 分支缺失，不是数值偏差**。对照 `k=512` 走 SGLang JIT，所选 512 个索引集合正确，顺序不同但未确认顺序合同 | adapter 需提供兼容 `sgl_kernel.top_k` 的模块及支持值/调用合同，或桥接 QSA 2048 分支；先补短行、边界、非连续与输出顺序测试。只在 QSA 包装函数层复现，完整业务调用频率未验证。证据 `qsa-topk-{source,image}-1201.log`；命令见每日日志步骤 21 |
| `torch.ops.sgl_kernel.deepseek_v4_topk_transform_512` | SGLang `kernels/ops/attention/dsv4/topk.py:104-121` 在 `torch.version.hip` 为真时调用；输入 float32 连续 score `[2,513]`、`seq_lens=[513,512]`、输出 `[2,512]`、`page_size=1` | 两套 wheel 的 HIP runtime 均为真，均在 `torch.ops.sgl_kernel` 查找时抛 `AttributeError`，专项脚本退出 1；**内核未执行，属于 native 接口缺失** | DSV4 indexer 在未选 top-k v2 时可走 v1；上游 `SGLANG_OPT_USE_TOPK_V2` 默认 True，所以是可选 v1 路径缺口，不能称默认路径必失败。证据 `dsv4-topk-v1-{source,image}-1201.log`；修复前需核实该 v1 路径是否继续支持，以及 v2 替代合同 |
| `flashinfer.norm.qk_rmsnorm_cute` | SGLang `kernels/ops/diffusion/sites/hunyuan_qknorm_site.py:22-92` 以导入成功判断能否挂载 Hunyuan QKNorm 融合；AMD 注册的 `test_model_fast_paths.py:1119-1143` 使用 bf16 packed `[1,257,3,24,128]`，Q/K 为非连续视图，`eps=1e-6` | 两套 wheel 均能导入代理函数并挂载；实际调用时 `hcu_adapter/_base.py:58` 抛 `NotImplementedError`，**算术内核未执行**。这是能力探测错误，不是 size 数值错误 | 可提供真实实现，或让挂载逻辑识别未实现并走 RMSNorm 回退。影响限于可选融合入口；完整 Hunyuan 路由未验证。证据 `amd-{source,image}-single/diffusion_test_model_fast_paths.log` |

这四处在 `gcf9ca3` 与 `gd2eaeb` 上均出现，**不能称为 cf9ca37 相对于镜像 wheel 的新增回归**。另有 `fused_add_rmsnorm` 的 8 个 `torch` tier L1 测试失败，已在上节单列，不能混为第五个已证明的数值/size 缺陷。

## 5. 扩展上游单卡算子测试：90 个文件，两套 wheel 同一结果

对当日 SGLang `test/registered/kernels/ops` 动态解析 `register_amd_ci`，找到 92 个文件、687 个 `test_*` 函数；其中 90 个单卡文件在两容器各执行一次。两套 wheel 的单卡文件级摘要完全一致：**67 个文件退出 0、18 个文件退出 1、5 个文件退出 5**；参数化 pytest 用例各 **5448 passed、6613 failed、491 skipped**。退出 5 的文件仅跳过或未收集，不计通过。原始 `amd-{source,image}-single/results.json` 和逐文件日志/trace 已归档；源码批次 90 份 trace 从误落的 `/tmp` 复制后，另生成 `results-with-archived-traces.json`，原始 JSON 保留。另在两容器分别执行余下 2 个多卡注册文件，均为 **2 skipped**，没有算子执行：`test_all_reduce_mhc_hip.py` 要求 4 张 gfx950 GPU，`test_quick_allreduce_bf16_range.py` 要求至少 4 张受支持 ROCm GPU；本机为 gfx938。对应原始证据在 `amd-{source,image}-multi/results.json` 和同目录逐文件日志，不能把这些跳过计作兼容。

逐文件 trace 汇总发现两套 wheel 均有 **19 个相同的 `sgl_kernel` Python 函数名被调用，调用次数也一致**，原始索引 `amd-{source,image}-observed-python-calls.json`。其中包含 `_row_parameter`、`_do_rmsnorm`、`_kernel_address` 等内部 helper，**19 不是独立算子数，也不是 19 项数值通过**。例如 `sgl_kernel.layernorm.rmsnorm` 各命中 4032 次，`sgl_kernel.moe.moe_align_block_size` 各 152 次，`sgl_kernel.sampling.top_k_renorm_prob` 各 24 次，`top_p_renorm_prob` 各 27 次；HiCache transfer wrapper 虽被调用，所属文件仍有失败。这些 trace 只证明 Python 层收到 HCU Tensor，未逐次证明 native/aiter/lightop 下层 tier 与返回值正确。

这些数字**不是独立算子数**。失败集中于少量根因；例如默认 `HCU_PLATFORM_SEMANTICS=cuda` 让 `test_rope.py` 的 Torch/FlashInfer 参考分支选错，产生 **5618 个相同导入错误**。两套 wheel 在 `HCU_PLATFORM_SEMANTICS=hip` 下完整重跑该文件，均 **5624 passed、144 skipped、退出 0**，跳过项为 `head_dim < rope_dim` 的无效配置。证据 `rope-hip-full-{source,image}.log`。`test_dsv4_indexer_quant.py` 的默认 19 失败和 `test_dsv32_indexer_fusion.py` 的默认 4 失败，在 HIP 语义下分别全部跳过（19/7），证明其 AMD 注册与当前 HCU 架构/平台分支不能直接等同；跳过不算适配。

| 额外发现 | 已执行的 size / 结果 | 归属与状态 |
|---|---|---|
| SGLang `minimax_decode_topk` | float32 score `[H,B,S]`，block 128；`max_ctx=131072`（`S=1024`）的 distinct 分数 30 例和 negative/`-inf` 对抗输入 2 例失败；同文件 128 例通过 | SGLang 自有 JIT 的索引集合/语义偏差，两 wheel 同现；不是已证明的 adapter wheel 缺陷，需最小复现和根因 |
| SGLang `sigmoid_gate_mul_broadcast` | `[32,8192]` 与 `[16,16384]`，bf16/fp16/fp32 共 6 例编译失败；较小输入在同文件通过 | SGLang Triton 编译报 `Required: 2048 threads, Hardware limit: 1024`，**已确认尺寸触发的 HCU 资源不适配**，但不属于 adapter 提供的 `sgl_kernel` 接口 |
| SGLang `timestep_embedding` | batch `{1,2,8,128,256,512,1536,2048,4096,11008,16384}` × dim `{32,128,256,512,1536,2048,4096,8192}` × fp16/bf16/fp32 × 3 个参数组合，共 792 例失败 | SGLang JIT `timestep_embedding.cuh:138` 的 TensorMatcher 要求 `kDLCUDA`，HCU 张量报告 `rocm:0`；接口/设备类型互操作错误，未到数值比较；不计 792 个 adapter 缺陷 |
| `aiter.ops.triton.fused_fp8_quant.fused_rms_fp8_group_quant` | 上游直接测试 12 例失败，HCU 代理抛 `NotImplementedError` | 生产调用源码对 gfx95/gfx1250 有门槛，本机 gfx938；当前默认生产可达性未证，矩阵继续待确认 |
| Hunyuan QKNorm | bf16 packed `[1,257,3,24,128]`，两 wheel 默认及 HIP 语义下均抛同一 `NotImplementedError` | 已列入上节第 4 个可选融合接口不适配；不是计算 size 错误 |

其余失败还包括 TileLang API/launch、HiCache CPU/GPU 索引设备不一致、MoE int8 的 aiter assert、Mamba 传输形状、FP8 cache 边界、KDA bit exact 和 diffusion 调制等。原始日志逐项保留，**尚未完成统一归因或证明默认 HCU 生产可达性**，不据此扩大 adapter 已确认缺陷数。通过的 SGLang 自有 JIT 用例（如 RoPE、RMSNorm）同样不自动增加 adapter 接口矩阵的“部分适配”项。

## 6. 待确认：623 项，原因和分母

| 维度 | 数量 | 为什么尚不能判适配/不适配 |
|---|---:|---|
| 两套 wheel 均可解析，但无逐项执行判据 | 414 | `hasattr`/签名只证明导入表面；缺 HCU Tensor、合法 size、上游参考或实际下层路由 |
| 两套 wheel 的当前探测均不可解析 | 209 | 混有 CPU/CUDA/XPU/MUSA 分支、动态桥接或真实缺口；需逐个沿平台分支与桥接分析，不能直接判 209 个缺陷 |
| 有直接调用等表达式 | 478 | 静态调用不等于默认 HCU 可达，也不等于执行；其中可能由条件分支改走别的实现 |
| 仅见导入等引用 | 145 | 当前 AST 未见直接调用；可能经函数指针、注册表或动态属性使用，也可能是非 HCU 路径 |

待确认项按 provider：`flashinfer` 202、`sgl_kernel` 133、`aiter` 129、`torch.ops.sgl_kernel` 56、`tilelang` 50、`deep_gemm` 46、`flash_attn` 7，合计 623。`aiter` 等 vendor 接口不应默认算作 adapter 自己实现的算子；仍需检查 SGLang HCU 分发是否依赖其 wheel/版本。

**已判定范围外的 20 项**：`sgl_kernel.allreduce.*` 的 19 个不可解析候选，依据 `sgl_kernel/allreduce.py:15-27` 主动抛 `ImportError` 退役旧 custom AR，及 SGLang `custom_all_reduce_ops.py:18-27` 捕获并关闭该路径；另有 `sgl_kernel.verify_tree_greedy` 的直接 `sgl_kernel` 导入只在 MUSA 分支，HCU 分支导入 SGLang 自己的实现（`srt/speculative/eagle_utils.py:391-402`）。它们从本次 **adapter 算子接口分母** 排除，既不是通过也不是缺陷；aiter/NCCL 替代通信和 SGLang 自有 tree 算子的正确性若纳入更广测试应另计。相反，QSA 2048 已经由真实包装函数执行证明为缺口。附录 A 逐项列出 623 个名字、首个位置和未决原因；它是**待分诊工作清单**，不是 623 个 HCU 必需接口清单。

## 7. 下一步与完成标准

1. 按附录 A 的直接调用候选优先，先识别平台条件、默认分发、adapter bridge 和功能开关；把确定非 HCU 的路径标为有源码依据的“范围外”，把真正 HCU 可达者变成明确测试分母。避免只用名字或 `hasattr` 做分类。
2. 对 HCU 分母中的每个接口提取 SGLang 调用签名、dtype/shape/stride 和参考行为；从上游现成测试或调用位置选择尺寸，再补非对齐、边界与大尺寸。分别用两套 wheel 执行，保存输入、预期、输出、退出码和后端 trace。
3. 优先处理本日四处失败：top-k 并列值正式语义；QSA `top_k` 子模块与 2048 分支；DSV4 top-k v1 native op 缺失与默认 v2 的替代合同；Hunyuan QKNorm 占位函数的能力探测。修复方案先评审，不在本轮擅改生产算子或正式 CI。
4. 每日人工运行 `tools/sglang_hcu_daily_verify.py discover/probe/compare/diff` 并追加日志；当新增/删除接口、覆盖率和失败能与前日比较，且所有**确认 HCU 可达**接口均有实际执行及数值/语义结论，才可称本范围完成。当前离此标准还有 623 个待确认候选的分诊工作。

## 附录 A：623 项待确认接口逐项清单

下表由当日 `compatibility-matrix.csv` 生成。位置取首个直接调用（若无则取首个引用）；“导入等”不表示该接口永远不会被动态调用。“可解析”与“不可解析”都是当前 wheel 的 probe 结果，不是最终适配状态。

<!-- PENDING_ROWS -->
### aiter（129 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `aiter` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:96` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ActivationType` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/moe/rocm_moe_utils.py:47` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.QuantType` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/aiter.py:142` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.biased_grouped_topk` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:1141` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/communication/all_reduce_mhc_hip.py:4` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.dtypes` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/moe/moe_sorting_small.py:434` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.dynamic_per_tensor_quant` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/fp8_kernel.py:1247` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.dynamic_per_token_scaled_quant` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/fp8_kernel.py:1241` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.flash_attn_fp8_pertensor_func` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py:217` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.flash_attn_func` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter.py:345` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.flash_attn_varlen_fp8_pertensor_func` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:4415` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.flash_attn_varlen_func` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_backend.py:3581` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.fused_moe` | 导入等 | unresolved | `python/sglang/kernels/ops/moe/moe_sorting_small.py:433` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.fused_moe.fused_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/aiter.py:299` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.fused_moe.fused_topk` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:1094` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.fused_moe_bf16_asm.asm_moe_tkw1` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/moe/rocm_moe_utils.py:49` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.fused_qk_norm_mrope_3d_cache_pts_quant_shuffle` | 直接候选 | unresolved | `python/sglang/srt/models/qwen3.py:236` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.fused_qknorm_idxrqknorm` | 直接候选 | unresolved | `python/sglang/srt/models/minimax_m3.py:1208` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.gemm_a8w8_blockscale` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/mxfp8_aiter_gfx95.py:31` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.gemm_a8w8_blockscale_bpreshuffle` | 导入等 | unresolved | `python/sglang/srt/layers/quantization/fp8_utils.py:227` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.gemm_a8w8_bpreshuffle` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8_utils.py:2568` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.get_hip_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:198` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.get_mla_metadata_info_v1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:811` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.get_mla_metadata_v1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:887` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.get_ps_metadata_info_v1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:929` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.get_ps_metadata_v1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:988` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.greedy_sample` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/sampler.py:208` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.jit.core.AITER_CSRC_DIR` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/communication/all_reduce_mhc_hip.py:5` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.jit.utils.chip_info.get_cu_num` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/mxfp8_amd_gfx95.py:521` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.jit.utils.chip_info.get_gfx` | 直接候选 | resolved-not-executed | `python/sglang/srt/utils/aiter.py:53` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.layernorm2d_fwd` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:1071` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.mha_batch_prefill_func` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:4623` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.mla.mla_decode_fwd` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_backend.py:1482` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.mla.mla_decode_fwd_v4_nm` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/runtime.py:361` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.mla.mla_prefill_fwd` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_backend.py:3959` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.mla_prefill_ps_asm_fwd` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:1928` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.mla_reduce_v1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:1947` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.moe_sum` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:981` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.batched_gemm_op_a8w8.batched_gemm_a8w8_mxscale` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py:184` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.cache.cp_gather_indexer_k_quant_cache` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/index_buf_accessor.py:221` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.cache.indexer_k_quant_and_cache` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:1840` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.cache.indexer_qk_rope_quant_and_cache` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsa/fp8_fused_writer_hip.py:99` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.enum.QuantType` | 导入等 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:105` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.flydsl_pa_mqa_logits_fp4` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:422` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.flydsl.flydsl_pa_mqa_logits_fp4_prefill` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:452` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.flydsl.kernels.mega_moe.MegaMoEV2` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/mega_moe_flydsl.py:33` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill.CTA_INFO_WIDTH` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:262` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill._prefill_cta_info_kernel` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_schedule_hip.py:290` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill.compute_prefill_schedule` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_schedule_hip.py:329` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.flydsl.kernels.tensor_shim.AITER_FLYDSL_KERNARG_PRELOAD` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/kda_flydsl/kernels/kimi_k3_kda_decode_fb.py:11` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.kernels.tensor_shim.AITER_FLYDSL_KERNARG_PRELOAD_COUNT` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/kda_flydsl/kernels/kimi_k3_kda_decode_fb.py:11` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.flydsl.kernels.tensor_shim.GTensor` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/kda_flydsl/kernels/kimi_k3_kda_decode.py:78` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.flydsl.kernels.tensor_shim._run_compiled` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/kda_flydsl/kimi_k3_kda_decode.py:329` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.flydsl.moe_common.GateMode` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/aiter.py:218` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.fused_qk_norm_rope_cache_quant.fused_qk_norm_rope_group_quant` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/fused_qk_norm_rope_store.py:423` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.fused_qk_norm_rope_cache_quant.fused_qk_rmsnorm` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:585` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.fused_qk_rmsnorm_group_quant.fused_qk_rmsnorm` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:113` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.gemm_op_a4w4.gemm_a4w4` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/quantization/mxfp4.py:232` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.groupnorm.GroupNorm` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/platforms/rocm.py:231` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.inverse_rope_group_quant.inverse_rope_group_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_wo_a_fp8.py:220` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.mhc.mhc_fused_post_pre` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:299` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.mhc.mhc_post` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/mhc.py:112` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.mhc.mhc_pre` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/mhc.py:72` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.pa_sparse_prefill_opus.pa_sparse_prefill_fp8_opus` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/runtime.py:756` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.pa_sparse_prefill_opus.pa_sparse_prefill_opus` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/opus_sparse_prefill_hip.py:91` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.rmsnorm.add_rmsnorm_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layer_boundary/residual/add_norm.py:116` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.rmsnorm.rmsnorm_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layer_boundary/residual/add_norm.py:128` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.rope.rope_cached_2c_fwd_inplace` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/models/dits/lingbot_world.py:557` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.shuffle.moe_shuffle_scale` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:1880` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.shuffle.moe_shuffle_weight` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:1897` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.shuffle.shuffle_scale` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:1888` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.shuffle.shuffle_scale_a16w4` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:2480` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.shuffle.shuffle_weight` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/quantization/mxfp4.py:198` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.shuffle.shuffle_weight_a16w4` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:2476` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.ops.triton.attention.fav3_sage.fav3_sage_wrapper_func` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/aiter_sage.py:50` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.attention.pa_decode_sparse.pa_decode_sparse` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py:961` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.attention.pa_mqa_logits.deepgemm_fp8_paged_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsv4/indexer.py:173` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.attention.unified_attention.unified_attention` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_backend.py:1230` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:227` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.batched_gemm_afp4wfp4_pre_quant.batched_gemm_afp4wfp4_pre_quant` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/rocm_mxfp4_utils.py:1` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.conv.conv2d.conv2d` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/kimi_k3_vl.py:296` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.fp8_mqa_logits.fp8_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:1562` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.fused_add_rmsnorm_pad.fused_add_rmsnorm_pad` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:494` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fused_fp8_quant.fused_flatten_fp8_group_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:335` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.fused_fp8_quant.fused_rms_fp8_group_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layer_boundary/residual/add_norm.py:99` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.fused_kv_cache.fused_qk_rope_cat_and_cache_mla` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/rocm_linear_utils.py:4` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fused_mxfp4_quant.fused_flatten_mxfp4_quant` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/rocm_mxfp4_utils.py:4` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fused_mxfp4_quant.fused_rms_mxfp4_quant` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/rocm_mxfp4_utils.py:4` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fused_qk_concat.fused_qk_rope_cat` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/rocm_linear_utils.py:5` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fusions.fused_bmm_rope_kv_cache.fused_fp8_bmm_rope_cat_and_cache_mla` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/rocm_linear_utils.py:23` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.fusions.fused_clamp_act_mul.fused_clamp_act_mul` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_v2.py:450` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.fusions.mhc.mhc_post_pre` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:218` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gemm.batched.batched_gemm_bf16.batched_gemm_bf16` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_v4.py:552` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gemm.fused.fused_gemm_afp4wfp4_split_cat.fused_gemm_afp4wfp4_split_cat` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py:183` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gemm_a16w16.gemm_a16w16` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:516` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gemm_a8w8_blockscale.gemm_a8w8_blockscale` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:232` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.gemm_afp4wfp4.gemm_afp4wfp4` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py:102` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gemm_afp4wfp4_pre_quant_atomic.gemm_afp4wfp4_pre_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/quark/schemes/quark_w4a4_mxfp4.py:129` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gluon.mla_gluon.mla_gluon` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_mla_gluon.py:115` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gluon.pa_decode_gluon.get_recommended_splits` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_utils.py:261` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.gluon.pa_decode_gluon.pa_decode_gluon` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/aiter_utils.py:289` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.moe.moe_op_gemm_a8w4.moe_gemm_a8w4` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py:173` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.moe.moe_routing.routing` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py:32` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.moe.quant_moe.downcast_to_static_fp8` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py:168` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.moe_routing.routing` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/fused_moe_triton/aiter_mxfp4_w4a8_moe.py:34` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.normalization.rmsnorm.rms_norm` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:116` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.normalization.rmsnorm.rmsnorm2d_fwd_with_add` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:119` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.ops.triton.pa_mqa_logits.deepgemm_fp8_paged_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/paged_mqa_logits.py:115` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.quant.dynamic_mxfp4_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/mxfp4.py:1876` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.utils._triton.kernel_repr.make_kernel_repr` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/unified_attention_3d_mtp.py:165` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.utils.device_info.get_num_sms` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/unified_kv_kernels/paged_decode.py:148` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.utils.mhc_config_utils.get_mhc_config` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:143` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.ops.triton.utils.types.e4m3_dtype` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/unified_attention_3d_mtp.py:43` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.paged_attention_ragged` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/aiter_backend.py:4856` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.per_token_quant_hip` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:2581` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.rmsnorm2d_fwd` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/__init__.py:138` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.rmsnorm2d_fwd_with_add` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/__init__.py:252` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.rmsnorm_rope_rotate_activation_fp4quant_kvcache` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:530` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.rope_rotate_activation` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py:114` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.rotary_embedding.get_rope` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/rotary_embedding/factory.py:75` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.silu_and_mul` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/activation/__init__.py:145` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.static_per_tensor_quant` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/fp8_kernel.py:1256` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.topk_gating` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:1517` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.tuned_gemm.tgemm` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/dsv4/compressor.py:35` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.tuned_gemm.tgemm.mm` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsv4/compressor.py:462` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.utility.fp4_utils` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8.py:2473` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `aiter.utility.fp4_utils.dynamic_mxfp4_quant` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/quantization/mxfp4.py:196` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `aiter.utility.fp4_utils.e8m0_shuffle` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:2489` | 不可解析；需核平台条件、bridge 或替代实现 |
| `aiter.wvSpltK` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/mxfp8_amd_gfx95.py:553` | 可解析；缺此接口的 HCU 输入、执行和参考值 |

### deep_gemm（46 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `deep_gemm` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/candidate_table.py:73` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `deep_gemm.SymmBuffer` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/mega_moe.py:40` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `deep_gemm.bf16_gemm_nn` | 直接候选 | unresolved | `python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py:269` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.bf16_gemm_nt` | 直接候选 | unresolved | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:491` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.fp8_einsum` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_v4.py:2601` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_fp4_gemm_nt` | 直接候选 | unresolved | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:262` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.fp8_fp4_mega_moe` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/mega_moe.py:463` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.fp8_fp4_mqa_logits` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/index_logits.py:65` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.fp8_fp4_paged_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/index_logits.py:92` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_fp4_paged_sparse_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/index_logits.py:119` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_gemm_nt` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:424` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_m_grouped_gemm_nt_masked` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:474` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_mega_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/mega_moe_sm90.py:74` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:943` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.fp8_paged_mqa_logits` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:1055` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_block_m_for_mega_moe` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/mega_moe.py:430` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.get_compile_mode` | 直接候选 | unresolved | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:251` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.get_deterministic_algorithms` | 直接候选 | unresolved | `python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py:264` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.get_mk_alignment_for_contiguous_layout` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:208` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_num_sms` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:196` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_paged_mqa_logits_metadata` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:823` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_paged_sparse_mqa_logits_metadata` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsv4/candidate_table.py:75` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_symm_buffer_for_mega_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/mega_moe.py:146` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout` | 直接候选 | unresolved | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:178` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.m_grouped_bf16_gemm_nt_contiguous` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:456` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.m_grouped_bf16_gemm_nt_masked` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:506` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.m_grouped_fp8_gemm_nt_contiguous` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:440` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.mega_mhc` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/mhc_mega.py:44` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.mega_moe_pre_dispatch` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/mega_moe.py:391` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.mega_moe_pre_dispatch_sm90` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/mega_moe_sm90.py:56` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.per_block_cast_to_fp8` | 直接候选 | unresolved | `python/sglang/srt/models/dots3_common/dots_omni_vision.py:248` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.set_compile_mode` | 直接候选 | unresolved | `python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py:252` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.set_mk_alignment_for_contiguous_layout` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:204` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.set_num_sms` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:313` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.set_pdl` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:302` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.tf32_hc_prenorm_gemm` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/mhc.py:1772` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.transform_sf_into_required_layout` | 直接候选 | unresolved | `python/sglang/kernels/ops/quantization/fp8_kernel.py:338` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `deep_gemm.transform_weights_for_mega_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/mega_moe.py:594` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.use_deterministic_algorithms` | 直接候选 | unresolved | `python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py:267` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.utils.align` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8_utils.py:2088` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.utils.get_tma_aligned_size` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8_utils.py:2062` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.utils.layout` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:855` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:858` | 不可解析；需核平台条件、bridge 或替代实现 |
| `deep_gemm.utils.layout.get_mn_major_tma_aligned_tensor` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:37` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `deep_gemm.utils.math` | 导入等 | unresolved | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:99` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `deep_gemm.utils.math.transform_ue4m3_sf_into_required_layout` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/modelopt_quant.py:2606` | 不可解析；需核平台条件、bridge 或替代实现 |

### flash_attn（7 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `flash_attn` | 导入等 | unresolved | `python/sglang/multimodal_gen/runtime/platforms/rocm.py:167` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flash_attn.cute.flash_attn_varlen_func` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_attention_v4.py:301` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flash_attn.cute.interface.flash_attn_varlen_func` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:118` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flash_attn.flash_attn_func` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_attention_v3.py:241` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flash_attn.flash_attn_interface._flash_attn_varlen_backward` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/csrc/attn/vmoba_attn/vmoba/vmoba.py:536` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flash_attn.flash_attn_interface._flash_attn_varlen_forward` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/csrc/attn/vmoba_attn/vmoba/vmoba.py:424` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flash_attn.flash_attn_varlen_func` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_attention_v3.py:223` | 可解析；缺此接口的 HCU 输入、执行和参考值 |

### flashinfer（202 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `flashinfer` | 导入等 | unresolved | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:9` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.ActivationType` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:318` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.BatchDecodeWithPagedKVCacheWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_backend.py:524` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.BatchMLAPagedAttentionWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_mla_backend.py:294` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.BatchPrefillWithPagedKVCacheWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_backend.py:510` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.BatchPrefillWithRaggedKVCacheWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_backend.py:498` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.CuteDslMoEWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:353` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.SfLayout` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:466` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.__version__` | 直接候选 | resolved-not-executed | `python/sglang/srt/model_executor/runner/flashinfer_autotune.py:147` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.artifacts.ArtifactPath` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:10` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.artifacts.CheckSumHash` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:10` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.autotuner.AutoTuner` | 导入等 | resolved-not-executed | `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:336` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.autotuner.AutoTuner.get` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe_autotune.py:61` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.autotuner._collect_metadata` | 直接候选 | resolved-not-executed | `python/sglang/srt/model_executor/runner/flashinfer_autotune.py:276` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.autotuner.autotune` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:1681` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.autotuner.get_autotune_process_group` | 直接候选 | resolved-not-executed | `python/sglang/srt/model_executor/runner/flashinfer_autotune.py:216` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.autotuner.set_autotune_process_group` | 直接候选 | resolved-not-executed | `python/sglang/srt/model_executor/runner/flashinfer_autotune.py:217` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.block_scale_interleave` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:484` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.bmm_fp8` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:265` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cascade.merge_state` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_backend.py:112` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/qsa/mqa.py:13` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.AllReduceFusionPattern` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:22` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.MoeAlltoAll` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/token_dispatcher/flashinfer.py:217` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.PcieIpcAllReduceWorkspace` | 导入等 | resolved-not-executed | `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:225` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.allreduce_fusion` | 导入等 | unresolved | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:22` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.dcp_alltoall.decode_cp_a2a_allocate_mnnvl_workspace` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/dcp/comm.py:456` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.dcp_alltoall.decode_cp_a2a_alltoall` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/dcp/comm.py:578` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.dcp_alltoall.decode_cp_a2a_init_workspace` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/dcp/comm.py:462` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mapping.Mapping` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/dcp/comm.py:448` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mnnvl.CommBackend` | 导入等 | unresolved | `python/sglang/srt/layers/flashinfer_comm_fusion.py:172` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl.MnnvlConfig` | 直接候选 | unresolved | `python/sglang/srt/layers/dcp/comm.py:458` | 不可解析；需核平台条件、bridge 或替代实现 |
| `flashinfer.comm.mnnvl.TorchDistBackend` | 导入等 | unresolved | `python/sglang/srt/layers/flashinfer_comm_fusion.py:135` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl.is_mnnvl_fabric_supported` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:98` | 不可解析；需核平台条件、bridge 或替代实现 |
| `flashinfer.comm.mnnvl_cutedsl.DEFAULT_CONFIG` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:23` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.KernelTarget` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:238` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mnnvl_cutedsl.MNNVLCuteDSLConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:253` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mnnvl_cutedsl.MRangeDispatch` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:126` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mnnvl_cutedsl.ProtocolKind` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:211` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.StaticProfile` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:245` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_ALL_REDUCE_GB300_TP16_H8192_PRESET_0` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_ALL_REDUCE_GB300_TP16_H8192_PRESET_1` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_ALL_REDUCE_GB300_TP8_H8192_PRESET_0` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_ALL_REDUCE_GB300_TP8_H8192_PRESET_1` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_FINALIZE_GB300_TP16_H8192_K10_PRESET_0` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_FINALIZE_GB300_TP16_H8192_K10_PRESET_1` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_FINALIZE_GB300_TP8_H8192_K10_PRESET_0` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_bt.BT_FINALIZE_GB300_TP8_H8192_K10_PRESET_1` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:138` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ht.HT_ALL_REDUCE_GB300_TP16_H8192` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:148` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ht.HT_ALL_REDUCE_GB300_TP8_H8192` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:148` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ht.HT_FINALIZE_GB300_TP16_H8192_K10` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:148` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ht.HT_FINALIZE_GB300_TP8_H8192_K10` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:148` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ll.LL_ALL_REDUCE_GB300_TP16_H8192` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:154` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ll.LL_ALL_REDUCE_GB300_TP8_H8192` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:154` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ll.LL_FINALIZE_GB300_TP16_H8192_K10` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:154` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl.kernel_ll.LL_FINALIZE_GB300_TP8_H8192_K10` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:154` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.mnnvl_cutedsl_ar.MNNVLCuteDSLAllReduceFusionWorkspace` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/flashinfer_mnnvl_cutedsl.py:24` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.comm.moe_a2a_get_workspace_size_per_rank` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/token_dispatcher/flashinfer.py:192` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.comm.pcie_ipc_tuning.default_cache_path` | 直接候选 | resolved-not-executed | `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py:176` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cute_dsl.blockscaled_gemm.grouped_gemm_nt_masked` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_cutedsl_moe.py:151` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cute_dsl.sparse.bsa_attn_blk64_fwd` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse/router.py:107` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.cute_dsl.sparse.bsa_attn_sm120.bsa_attn_sm120_blk64_fwd` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse/router.py:141` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.cute_dsl.sparse.bsa_attn_sm120.bsa_attn_sm120_blk64_sage_fwd` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse_attn.py:248` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120.quantize_sage_qkv_sm120` | 导入等 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/subblock_sparse_attn.py:251` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.cute_dsl.utils.convert_sf_to_mma_layout` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/modelopt_quant.py:2998` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cute_dsl.utils.get_cutlass_dtype` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:2892` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cute_dsl.utils.get_max_active_clusters` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:2962` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.cute_dsl.utils.make_ptr` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:2936` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.decode` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_dcp.py:73` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.decode._grouped_size_compiled_for_decode_kernels` | 导入等 | unresolved | `python/sglang/srt/layers/attention/flashinfer_backend.py:2560` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.decode.trtllm_batch_decode_with_kv_cache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/minimax_sparse_backend.py:1693` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/cutedsl_mla_backend.py:113` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fast_decode_plan` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/flashinfer_backend.py:77` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.fp4_quantization.block_scale_interleave` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:217` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fp4_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp4_utils.py:40` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.Fp8QuantizationType` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py:111` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.convert_to_block_layout` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:248` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:11` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.fused_moe.core.ActivationType` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py:116` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.Fp8QuantizationType` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:83` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.fused_moe.core._maybe_get_cached_w3_w1_permute_indices` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:202` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.convert_to_block_layout` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:860` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.get_reorder_rows_for_gated_act_gemm_row_indices` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:434` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.get_trtllm_moe_sm100_module` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:23` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.get_trtllm_moe_sm100_module.cache_clear` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:22` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.get_w2_permute_indices_with_cache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:224` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.core.setup_cubin_loader` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:39` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.cute_dsl.blackwell.utils.fmin` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:1778` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.cute_dsl.blackwell.utils.silu_f32` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:1668` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.cutlass_fused_moe` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py:153` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.fused_moe.fused_topk_deepseek` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:203` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.interleave_moe_scales_for_sm90_mixed_gemm` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/mxfp4.py:1324` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.interleave_moe_weights_for_sm90_mixed_gemm` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/mxfp4.py:1322` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/mxfp4.py:1300` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_bf16_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1686` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_bf16_routed_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1660` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_fp4_block_scale_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1563` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1152` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_fp8_block_scale_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py:118` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_fp8_block_scale_routed_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py:233` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_fp8_per_tensor_scale_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_trtllm_moe.py:325` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.fused_moe.trtllm_mxint4_block_scale_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_mxint4_moe.py:334` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.gdn_decode.gated_delta_rule_decode_pretranspose` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:136` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gdn_decode.gated_delta_rule_mtp` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:136` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gdn_kernels.blackwell.gated_delta_net_tile_scheduler.GDNTileScheduler` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py:71` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gdn_kernels.blackwell.gated_delta_net_tile_scheduler.GDNTileScheduler.create` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py:460` | 不可解析；需核平台条件、bridge 或替代实现 |
| `flashinfer.gdn_kernels.blackwell.gated_delta_net_tile_scheduler.GDNTileScheduler.get_grid_shape` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py:1235` | 不可解析；需核平台条件、bridge 或替代实现 |
| `flashinfer.gdn_kernels.blackwell.gated_delta_net_tile_scheduler.GDNTileSchedulerParams` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/linear/kda_nvidia_prefill/fuse_k4_only_persistent.py:1228` | 不可解析；需核平台条件、bridge 或替代实现 |
| `flashinfer.gdn_kernels.gdn_decode_bf16_state.gated_delta_rule_mtp` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:140` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gdn_prefill.chunk_gated_delta_rule` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py:143` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.fp8_blockscale_gemm_sm90` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:1216` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.gemm.gemm_base` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/mxfp8_dispatch_cache.py:14` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.gemm_fp8_nt_groupwise` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:539` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.gemm.kernels.dense_bf16_gemm_direct.default_tactic` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:291` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.kernels.dense_bf16_gemm_direct.prefer_direct_bf16_gemm_sm100` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:291` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.kernels.dense_bf16_gemm_direct.run_direct_dense` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:291` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk.SplitKTactic` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:296` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk.run_splitk_dense` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/unquant.py:296` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.gemm.tinygemm_bf16` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/gpt_oss.py:171` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.core.current_compilation_context` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:12` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.jit.core.current_compilation_context.get_nvcc_flags_list` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:59` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.core.gen_jit_spec` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:63` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.core.logger` | 导入等 | resolved-not-executed | `python/sglang/srt/utils/common.py:2611` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.jit.core.logger.setLevel` | 直接候选 | resolved-not-executed | `python/sglang/srt/utils/common.py:2613` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.cubin_loader.ensure_symlink` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:56` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.cubin_loader.get_artifact` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:37` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.cubin_loader.get_meta_hash` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:39` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.cubin_loader.verify_symlinked_headers` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:57` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.jit.env` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:11` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.jit.fused_moe.BMM_EXPORT_HEADERS` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/jit.py:19` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.kda.recurrent_kda` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/linear/kernels/kda_flashinfer_prefill.py:80` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.kda_decode.recurrent_kda` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/linear/kernels/kda_flashinfer.py:44` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mamba` | 导入等 | resolved-not-executed | `python/sglang/srt/arg_groups/mamba_hook.py:66` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mamba.selective_state_update` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/mamba/triton_ops/ssu_dispatch.py:120` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mhc.mhc_post` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_v4_mhc.py:501` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mhc.mhc_pre_big_fuse` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_v4.py:354` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mla._core` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py:31` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mla._sparse_mla_sm120._DECODE_DSV4_DISPATCH` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_mla_sm120.py:274` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mla._sparse_mla_sm120._DECODE_MAX_TOKENS` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_mla_sm120.py:274` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.mla._sparse_mla_sm120._sparse_mla_sm120_paged_attention` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_mla_sm120.py:252` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mla.trtllm_batch_decode_sparse_mla_dsv4` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_trtllm_backend.py:354` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/flash_mla_sm120.py:735` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mm_bf16_fp4` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4.py:257` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mm_fp4` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/modelopt_quant.py:168` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mm_mxfp8` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/quantization/fp8_utils.py:494` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.moe_ep.BootstrapConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:293` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.DeepGemmMegaMoeConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:340` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.FleetParams` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:299` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.MegaConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:304` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.MoEEpMegaLayer` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:309` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.MoEEpTensors` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:575` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.MoEWeightPack` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:427` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.Mxfp8CutedslMegaMoeConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:399` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.Nvfp4CutedslMegaMoeConfig` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:376` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.preprocess_mega_weights` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:433` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.preprocess_mxfp8_cutedsl_mega_weights` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:538` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.moe_ep.preprocess_nvfp4_cutedsl_mega_weights` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_megamoe.py:491` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.mxfp8_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py:463` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.norm` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:64` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.norm.fused_add_rmsnorm_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:996` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.norm.kernels.rmsnorm.RMSNormKernel` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/rmsnorm_fanout.py:79` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.norm.layernorm` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:83` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.norm.rmsnorm_quant` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/layernorm.py:1004` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.norm.utils.predicate_k` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/rmsnorm_fanout.py:165` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.norm.utils.row_reduce_sum_multirow` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/rmsnorm_fanout.py:179` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.nvfp4_block_scale_interleave` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/token_dispatcher/flashinfer.py:396` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.nvfp4_kv_dequantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/kvfp4_tensor.py:262` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.nvfp4_kv_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/kvfp4_tensor.py:197` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.nvfp4_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:468` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/llada2_cfg_flashinfer_backend.py:46` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prefill.cudnn_batch_prefill_with_kv_cache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/vision.py:744` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prefill.trtllm_batch_context_with_kv_cache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/trtllm_mha_backend.py:1813` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prefill.trtllm_fmha_v2_prefill` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/skip_softmax.py:138` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prefill.trtllm_ragged_attention_deepseek` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/layers/attention/backends/skip_softmax.py:154` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.prepare_bf16_fp4_weights` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4.py:223` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.quantization.nvfp4_quantization_utils.current_nvfp4_4over6_config` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:250` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.quantization.nvfp4_quantization_utils.make_nvfp4_global_scale` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py:247` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.reorder_rows_for_gated_act_gemm` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:272` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.rope` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/utils.py:102` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.rope.apply_rope_with_cos_sin_cache_inplace` | 导入等 | unresolved | `python/sglang/multimodal_gen/runtime/layers/rotary_embedding/utils.py:18` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.rope.mla_rope_quantize_fp8` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/utils.py:154` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.sampling.min_p_sampling_from_probs` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/sampler.py:39` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.sampling.softmax` | 直接候选 | resolved-not-executed | `python/sglang/kernels/cake_kernels/sampling.py:49` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.sampling.top_k_renorm_probs` | 导入等 | resolved-not-executed | `python/sglang/srt/speculative/dflash_utils.py:45` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.sampling.top_k_top_p_sampling_from_probs` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/sampler.py:39` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.sampling.top_p_renorm_probs` | 导入等 | resolved-not-executed | `python/sglang/srt/speculative/dflash_utils.py:46` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.scaled_fp4_grouped_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_cutedsl_moe.py:100` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.shuffle_matrix_a` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:282` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.shuffle_matrix_sf_a` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py:115` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.silu_and_mul_scaled_nvfp4_experts_quantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/flashinfer_cutedsl_moe.py:167` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.testing.bench_gpu_time` | 直接候选 | resolved-not-executed | `python/sglang/benchmark/bench_utils.py:15` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.tllm_enums.ActivationType` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1141` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.tllm_enums.RoutingMethodType` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1141` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `flashinfer.top_k` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/dflash.py:67` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.top_k_page_table_transform` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py:239` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.top_k_ragged_transform` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py:257` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.trtllm_fp4_block_scale_moe` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:1200` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.device_support_pdl` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/lora/moe/trtllm_lora_temp/core.py:241` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.get_compute_capability` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py:2868` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.get_device_sm_count` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/trtllm_mla_backend.py:107` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.get_shuffle_matrix_a_row_indices` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:441` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.get_shuffle_matrix_sf_a_row_indices` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py:447` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `flashinfer.utils.get_trtllm_gen_multi_ctas_kv_counter_bytes` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:1796` | 可解析；缺此接口的 HCU 输入、执行和参考值 |

### sgl_kernel（133 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `sgl_kernel` | 导入等 | unresolved | `python/sglang/kernels/ops/activation/__init__.py:74` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.allreduce` | 导入等 | unresolved | `python/sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py:21` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.apply_shuffle_mul_sum` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:348` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.apply_token_bitmask_inplace_cuda` | 直接候选 | resolved-not-executed | `python/sglang/srt/constrained/xgrammar_backend.py:132` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.assign_draft_cache_locs_contiguous_cpu` | 直接候选 | unresolved | `python/sglang/srt/speculative/eagle_worker_common.py:285` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.assign_extend_cache_locs_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/speculative/cache_locs.py:625` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.assign_req_to_token_pool_cpu` | 直接候选 | unresolved | `python/sglang/srt/mem_cache/allocation.py:739` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.awq_dequantize` | 直接候选 | unresolved | `python/sglang/srt/hardware_backend/gpu/quantization/awq_kernels.py:97` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.biased_topk` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:1585` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.build_draft_decode_metadata_cpu` | 导入等 | unresolved | `python/sglang/srt/layers/attention/intel_amx_backend.py:383` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.build_tree_kernel_efficient` | 直接候选 | resolved-not-executed | `python/sglang/srt/speculative/eagle_utils.py:278` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.build_tree_kernel_efficient_cpu` | 直接候选 | unresolved | `python/sglang/srt/speculative/eagle_utils.py:263` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.compress_norm_rope_store` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:504` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.concat_mla_k` | 直接候选 | resolved-not-executed | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mha.py:726` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.copy_all_layer_kv_cache_cpu` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/kvcache/cache_move.py:191` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.cutlass_w4a8_moe_mm` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_w4a8_moe.py:181` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.elementwise.copy_to_gpu_no_ce` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:114` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.es_fp8_blockwise_scaled_grouped_mm` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:228` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.es_sm100_mxfp8_blockscaled_grouped_mm` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:242` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.es_sm100_mxfp8_blockscaled_grouped_quant` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:205` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.fast_topk_transform_fused` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py:204` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.fast_topk_transform_ragged_fused` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py:218` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.fill_accept_out_cache_loc_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/speculative/eagle.py:80` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.fill_bonus_tokens_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/speculative/eagle.py:40` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.flash_attn.flash_attn_varlen_func` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa_backend.py:3360` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.flash_attn.flash_attn_with_kvcache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/dsa_backend.py:2722` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.flash_attn.get_scheduler_metadata` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/flashattention_backend.py:282` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_compress128_decode` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_compress128_prefill` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_compress4_decode` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_compress4_prefill` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_mla` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:190` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_mla.FlashMLASchedMeta` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:127` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_mla.flash_mla_sparse_fwd` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:3916` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.flash_mla.flash_mla_with_kvcache` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:3826` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.flash_mla.get_mla_metadata` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:192` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.flash_mla_decode` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa_backend.py:3483` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.flash_mla_decode_get_workspace_size` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/xpu_backend.py:637` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.flash_mla_get_workspace_size` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa_backend.py:3473` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.flash_mla_prefill` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa_backend.py:3531` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.flash_mla_prefill_get_workspace_size` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa_backend.py:3521` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.flash_mla_sparse_fwd` | 导入等 | unresolved | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:3861` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.flash_mla_with_kvcache` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/deepseek_v4_backend.py:3813` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.fp8_blockwise_scaled_grouped_mm` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:253` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.fp8_mqa_logits` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:1572` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fp8_paged_mqa_logits` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:1368` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fp8_paged_mqa_logits_triton` | 导入等 | unresolved | `python/sglang/srt/layers/attention/dsv4/indexer.py:839` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.fp8_scaled_mm` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/gemm/__init__.py:163` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.fused_experts` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:1207` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fused_hc_head` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_v4.py:4072` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.fused_inplace_qknorm_rope` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/layers/layernorm.py:1212` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fused_k_norm_rope_flashmla` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/elementwise.py:328` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fused_q_indexer_rope_hadamard_quant` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/elementwise.py:226` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fused_q_norm_rope` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/elementwise.py:191` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.fused_qk_rope_with_cos_sin_cache_inplace` | 直接候选 | unresolved | `python/sglang/srt/layers/rotary_embedding/base.py:496` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.gdn_attention` | 直接候选 | unresolved | `python/sglang/srt/hardware_backend/xpu/attention/xpu_gdn_backend.py:103` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.gelu_quick` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/activation/__init__.py:264` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.gemma_fused_add_rmsnorm` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/__init__.py:418` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.gemma_rmsnorm` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/layernorm/__init__.py:327` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.get_cutlass_w4a8_moe_mm_data` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_w4a8_moe.py:166` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.hadamard_transform` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:253` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.hash_topk` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/hash_topk.py:207` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.hc_post` | 导入等 | unresolved | `python/sglang/srt/models/deepseek_v4.py:237` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.hc_split_sinkhorn` | 导入等 | unresolved | `python/sglang/srt/models/deepseek_v4.py:237` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.infllmv2_attn_stage1` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/minicpm/sparse_utils.py:268` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.int8_scaled_mm` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py:176` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.get_device_accessible_ptr` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/common.py:413` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_embedding_ranges_direct` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/embedding_cache_controller.py:882` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:512` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer_direct_lf_pf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:521` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer_lf_pf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:552` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer_lf_ph` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:565` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer_mla` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:483` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_all_layer_mla_lf_pf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:503` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_direct` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:513` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:363` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer_direct_pf_lf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:617` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer_mla` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:591` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer_mla_pf_lf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/memory_pool_host.py:599` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer_pf_lf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:389` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.kvcacheio.transfer_kv_per_layer_ph_lf` | 直接候选 | resolved-not-executed | `python/sglang/srt/mem_cache/pool_host/mha.py:402` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.load_cache_to_device_buffer_dsv4_mla` | 导入等 | unresolved | `python/sglang/srt/managers/hisparse_coordinator.py:12` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.load_cache_to_device_buffer_mla` | 导入等 | unresolved | `python/sglang/srt/managers/hisparse_coordinator.py:12` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.mamba.causal_conv1d_fn_cpu` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/gdn_backend.py:184` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.mamba.causal_conv1d_update_cpu` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/gdn_backend.py:184` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.mamba.chunk_gated_delta_rule_cpu` | 导入等 | unresolved | `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py:28` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.max_pooling_1d_varlen` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/minicpm/sparse_utils.py:280` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.merge_state_v2` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/flashattention_backend.py:2256` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.metal` | 导入等 | unresolved | `python/sglang/srt/hardware_backend/mlx/aot.py:18` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.metal._IMPORT_ERROR` | 直接候选 | unresolved | `python/sglang/srt/hardware_backend/mlx/aot.py:25` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.mhc_fused_post_pre` | 导入等 | unresolved | `python/sglang/srt/models/deepseek_v4.py:237` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.mhc_pre` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_v4.py:3069` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.min_p_sampling_from_probs` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/sampler.py:404` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.minimax_decode_topk` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py:1056` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.moe_align_block_size` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:254` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.moe_fused_gate` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:1333` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.moe_sum` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:284` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.moe_sum_reduce` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py:432` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.multimodal_rotary_embedding` | 直接候选 | unresolved | `python/sglang/srt/layers/rotary_embedding/mrope.py:332` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.plan_compress_decode` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.plan_compress_decode_legacy` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.plan_compress_prefill` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.plan_compress_prefill_legacy` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsv4/compress.py:25` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.prepare_moe_input` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:186` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.quantization.ggml_dequantize` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:189` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.quantization.ggml_moe_a8` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:257` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.quantization.ggml_moe_a8_vec` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/expert_pack.py:164` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.quantization.ggml_moe_get_block_size` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:252` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.quantization.ggml_mul_mat_a8` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:211` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.quantization.ggml_mul_mat_vec_a8` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/quantization/gguf.py:208` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.rotary_embedding` | 直接候选 | resolved-not-executed | `python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py:593` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.rotate_input_ids_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/speculative/multi_layer_eagle.py:69` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.scalar_type.ScalarType` | 导入等 | unresolved | `python/sglang/kernels/ops/gemm/gptq_marlin.py:11` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.scalar_type.scalar_types` | 导入等 | unresolved | `python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py:94` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.sgl_per_tensor_quant_fp8` | 直接候选 | unresolved | `python/sglang/kernels/ops/quantization/fp8_kernel.py:1285` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.sgl_per_token_quant_fp8` | 直接候选 | unresolved | `python/sglang/kernels/ops/quantization/fp8_kernel.py:840` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.shuffle_rows` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/cutlass_moe.py:200` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.silu_and_mul_clamp` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/moe/dsv4.py:194` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.spatial` | 导入等 | unresolved | `python/sglang/srt/multiplex/pdmux_context.py:105` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.spatial.create_greenctx_stream_by_value` | 直接候选 | unresolved | `python/sglang/srt/multiplex/pdmux_context.py:139` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.spatial.get_sm_available` | 直接候选 | unresolved | `python/sglang/srt/multiplex/pdmux_context.py:115` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.speculative.reconstruct_indices_from_tree_mask` | 直接候选 | unresolved | `python/sglang/srt/speculative/ngram_worker.py:345` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.store_cache_xpu` | 直接候选 | unresolved | `python/sglang/srt/mem_cache/memory_pool.py:186` | 不可解析；有 XPU 分支迹象，待核 HCU 路由 |
| `sgl_kernel.top_k` | 导入等 | unresolved | `python/sglang/srt/layers/attention/qsa/kernel.py:41` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `sgl_kernel.top_k._FAST_TOPK_SUPPORTED_K` | 直接候选 | unresolved | `python/sglang/srt/layers/attention/qsa/kernel.py:43` | QSA top_k 模块缺失同根因；常量本身未单独执行 |
| `sgl_kernel.top_k_top_p_sampling_from_probs` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/sampler.py:429` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.topk_sigmoid` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:1191` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.topk_softmax` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/moe/topk.py:1133` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.transfer_cache_dsv4_mla` | 直接候选 | unresolved | `python/sglang/srt/mem_cache/memory_pool_host.py:473` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.tree_speculative_sampling_target_only` | 直接候选 | unresolved | `python/sglang/srt/speculative/dflash_utils.py:1109` | 不可解析；需核平台条件、bridge 或替代实现 |
| `sgl_kernel.utils.is_arch_support_pdl` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/triton_backend.py:335` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `sgl_kernel.verify_tree_greedy_cpu` | 直接候选 | unresolved | `python/sglang/srt/speculative/eagle_utils.py:414` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `sgl_kernel.weak_ref_tensor` | 直接候选 | resolved-not-executed | `python/sglang/srt/model_executor/runner_backend_utils/weak_ref_tensor.py:25` | 可解析；缺此接口的 HCU 输入、执行和参考值 |

### tilelang（50 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `tilelang` | 导入等 | unresolved | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:5` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `tilelang.cdiv` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:309` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.jit` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:91` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.jit.adapter.base.BaseKernelAdapter` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:21` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `tilelang.language` | 导入等 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:6` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `tilelang.language.Buffer` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py:83` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.Cast` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:62` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.Kernel` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:109` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.Parallel` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:124` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.Pipelined` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:120` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.Tensor` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:323` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.alloc_barrier` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:544` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.alloc_fragment` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:114` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.alloc_local` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:541` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.alloc_shared` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:113` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.alloc_var` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py:147` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.atomic_max` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py:366` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.attr` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:728` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.barrier_arrive` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:568` | 不可解析；需核平台条件、bridge 或替代实现 |
| `tilelang.language.barrier_wait` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:575` | 不可解析；需核平台条件、bridge 或替代实现 |
| `tilelang.language.ceildiv` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:107` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.clamp` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:131` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.copy` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:121` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.cp_async_barrier_noinc` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:760` | 不可解析；需核平台条件、bridge 或替代实现 |
| `tilelang.language.dynamic` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:853` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.exp2` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:406` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.fill` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:205` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.gemm` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:206` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.get_thread_binding` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:563` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.if_then_else` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:62` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.infinity` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:386` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.log2` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:424` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.max` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:125` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.min` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:1485` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.reduce_absmax` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:123` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.reduce_max` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:404` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.reduce_sum` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:219` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.reinterpret` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:59` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.reshape` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/qsa/mqa.py:164` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.serial` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:577` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.set_max_nreg` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:571` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.symbolic` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:95` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.sync_threads` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py:86` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.thread_binding` | 直接候选 | resolved-not-executed | `python/sglang/srt/layers/attention/qsa/mqa.py:210` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.uint32` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:1810` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.vectorized` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:730` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.language.view` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:1497` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.math` | 导入等 | resolved-not-executed | `python/sglang/srt/layers/attention/minicpm/fuse_kernel.py:6` | 仅静态导入等引用；需核动态调用和 HCU 路由 |
| `tilelang.math.next_power_of_2` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:275` | 可解析；缺此接口的 HCU 输入、执行和参考值 |
| `tilelang.set_log_level` | 直接候选 | resolved-not-executed | `python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:12` | 可解析；缺此接口的 HCU 输入、执行和参考值 |

### torch（56 项）
| 接口候选 | 使用 | 两 wheel 探测 | 首个位置 | 待确认原因 |
|---|---|---|---|---|
| `torch.ops.sgl_kernel.apply_multidimensional_rope_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/gemma4_vision.py:241` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.biased_grouped_topk_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:2185` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.bmm_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_cpu.py:148` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.causal_conv1d_weight_pack` | 直接候选 | unresolved | `python/sglang/srt/layers/amx_utils.py:76` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.conv3d_embed_weight_pack` | 直接候选 | unresolved | `python/sglang/srt/layers/amx_utils.py:75` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.convert_scale_packed` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/mxfp4.py:1079` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.convert_weight_packed` | 直接候选 | unresolved | `python/sglang/srt/layers/amx_utils.py:79` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.convert_weight_packed_scale_zp` | 直接候选 | unresolved | `python/sglang/srt/layers/amx_utils.py:180` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.dsv4_fused_q_indexer_rope_hadamard_quant` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/elementwise.py:214` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.fp8_per_tensor_scaled_mm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/fp8.py:1332` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fp8_scaled_mm_cpu` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/layers/quantization/fp8.py:411` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_add_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:883` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_experts_cpu` | 直接候选 | unresolved | `python/sglang/srt/hardware_backend/cpu/quantization/awq_kernels.py:80` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_input_proj_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/qwen3_5.py:896` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_linear_sigmoid_mul` | 直接候选 | unresolved | `python/sglang/srt/models/qwen2_moe.py:520` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.fused_norm_scale_shift_cpu` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/layers/layernorm.py:994` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qk_norm_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/utils.py:509` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qk_norm_rope_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/qwen3_moe.py:713` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qk_rmsnorm_apply_from_stats_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/minimax_m2.py:490` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qk_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/minimax_m2.py:500` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qk_rmsnorm_sumsq_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/minimax_m2.py:488` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_qkvzba_split_reshape_cat_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/qwen3_next.py:439` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_rmsnorm_gated_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/fla/fused_norm_gate.py:447` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_scale_residual_norm_scale_shift_cpu` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/layers/layernorm.py:838` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.fused_scale_shift_cpu` | 直接候选 | unresolved | `python/sglang/kernels/ops/diffusion/modulate/scale_shift_triton.py:641` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gelu_and_mul_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/activation.py:248` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gelu_tanh_and_mul_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/activation.py:246` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gemma3_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:1334` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gemma4_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:1422` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:1220` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.gemma_rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:1224` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.grouped_topk_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:1298` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.image_preprocess_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/amx_utils.py:44` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.init_cpu_threads_env` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/managers/cpu_worker.py:72` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.initialize` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/managers/cpu_worker.py:76` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.int4_scaled_mm_cpu` | 直接候选 | unresolved | `python/sglang/srt/hardware_backend/cpu/quantization/awq_kernels.py:39` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.int8_scaled_mm_with_quant` | 直接候选 | unresolved | `python/sglang/srt/layers/quantization/w8a8_int8.py:210` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.layernorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:1089` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.multimodal_rotary_embedding_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/rotary_embedding/mrope.py:242` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.murmur_hash32_cpu.default` | 直接候选 | unresolved | `python/sglang/kernels/ops/sampling/murmur_hash.py:115` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.qkv_proj_with_rope_fused_weight` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_cpu.py:77` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.query_device.default` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/platforms/xpu.py:34` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.rmsnorm_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/layernorm.py:887` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.rotary_embedding` | 直接候选 | unresolved | `python/sglang/srt/layers/rotary_embedding/base.py:516` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.rotary_embedding_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/rotary_embedding/base.py:377` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.shared_expert_cpu` | 直接候选 | unresolved | `python/sglang/srt/models/deepseek_v2.py:1426` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.shm_allgather` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/distributed/group_coordinator.py:445` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.shm_allreduce` | 直接候选 | unresolved | `python/sglang/multimodal_gen/runtime/distributed/group_coordinator.py:401` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.silu_and_mul_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/activation.py:161` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.store_cache_cpu` | 直接候选 | unresolved | `python/sglang/srt/mem_cache/memory_pool.py:197` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.topk_sigmoid_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:1027` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.topk_softmax_cpu` | 直接候选 | unresolved | `python/sglang/srt/layers/moe/topk.py:1019` | 不可解析；有 CPU 分支迹象，待核 HCU 是否改道 |
| `torch.ops.sgl_kernel.topk_transform` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/topk.py:117` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.topk_transform_paged` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/topk.py:263` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.topk_transform_ragged` | 直接候选 | unresolved | `python/sglang/kernels/ops/attention/dsv4/topk.py:210` | 不可解析；需核平台条件、bridge 或替代实现 |
| `torch.ops.sgl_kernel.weight_packed_linear` | 直接候选 | unresolved | `python/sglang/srt/layers/logits_processor.py:1005` | 不可解析；需核平台条件、bridge 或替代实现 |
