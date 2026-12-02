# SGLang HCU adapter 每日手动验证记录

## 2026-12-01：开始执行

### 目标与口径

- 目标：以当日 SGLang `release/v0.5.22` 源码发现 HCU 调用候选，分别比较当前源码构建双 wheel 与基础镜像原装双 wheel；记录接口、执行、L1/L1.5 与覆盖缺口。
- 两套 wheel 对比是用户本轮明确要求。静态名字、运行时可解析、HCU 可达、实际执行和数值正确分别记账；无法自动构造合法输入的接口记 `unverified`，绝不记 `pass`。
- 本文件按日期追加。记录脚本与日志应保留命令、退出码、源码和 wheel 来源。

### 步骤 1：检查环境（执行前：确认测试宿主与 wheel 身份，避免测错镜像残留）

命令：

```bash
ssh nmz108
docker inspect yjl_adapter_ops_1130 --format 'name={{.Name}} image={{.Config.Image}} status={{.State.Status}}'
docker exec -w / yjl_adapter_ops_1130 id
docker exec -w / yjl_adapter_ops_1130 pwd
docker exec -w / -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 python3 -V
docker exec -w / -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 python3 -m pip show sgl-kernel hcu-adapter
```

结果：容器 `yjl_adapter_ops_1130` 为 running；镜像 `10.16.1.152:5000/hcu/base_env/sglang:0.5.22-ubuntu22.04-dtk2610-py3.12-20261129-2203`；容器用户 `root`，默认目录 `/`，Python `3.12.12`。当前安装 wheel 位于 `/usr/local/lib/python3.12/site-packages`，`sgl-kernel` 与 `hcu-adapter` 均为 `0.0.0+dtk2610.torch2130.2611301628.gcf9ca3`。退出码均为 0。镜像原装 wheel 需在隔离容器另测。

环境依赖以步骤 7 两份 probe 的 distribution metadata 为准：Torch `2.13.0+dtk2610.2611271203.ga917fe`、aiter `0.1.8+dtk2610.torch2130.2611282051.g2a1672`、lightop `0.6.0+dtk2610.torch2130.2611272129.g183d21`、Triton `3.7.0+dtk2610.torch2130.2611251948.g0d7c9c`、镜像预装 SGLang `0.5.22`。SGLang 测试时 `PYTHONPATH=/work/sglang/python`，因此调用方来自挂载源码而非预装 SGLang wheel。DTK 环境变量 `dtk2610`，HCU BW1101／`gfx938`；镜像 registry digest `sha256:9e85ddbbd6a7109ed2af7db442d09f5f48562763d874f4e4b4729dffa6f416e6`。应每日重新读这些字段，而非继承本日值。

### 步骤 2：检查工作区并创建分支（执行前：保留原有改动）

命令：

```bash
cd /public/home/yuanjl1/2026/1130_op_adapter-das/adapter-das-codex-cf9ca37
git branch --show-current
git rev-parse HEAD
git status --short
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 git switch -c feature/hcu-adapter-daily-verification-20261201
```

结果：原分支 `main`，基线 `cf9ca3787ba5f916f00c7ab7f1ff93b519ed26b5`。原有 8 个未跟踪的构建生成 `.hip` 文件：`csrc/attention/merge_attn_states.hip`、`csrc/elementwise/{activation,concat_mla_absorb_q_hcu,concat_mla_k_hcu,copy}.hip`、`csrc/gemm/per_token_group_quant_8bit_hcu.hip`、`csrc/hisparse/hisparse_cpp.hip`、`include/hip/hip_act_and_mul_hip.cuh`。已创建新分支，未清理、覆盖或暂存这些文件。`git switch` 退出码 0。

### 步骤 3：确认当日源码基线（执行前：区分固定 release 与浮动 main）

命令：

```bash
git -C /public/home/yuanjl1/2026/1130_op_adapter-das/sglang ls-remote origin refs/heads/release/v0.5.22
git -C /public/home/yuanjl1/2026/1130_op_adapter-das/adapter-das ls-remote origin refs/heads/main
```

结果：2026-12-01 远端 SGLang release 分支为 `baa9befa381511cd4d56f83980951e5a45fffc6d`，与当前检出一致。adapter 远端 main 已到 `603274d24ade8f274e01ba18a3df083db01c660b`，**本轮源码构建 wheel 仍为先前选定的 cf9ca37，不能称其为当日最新 adapter main**。命令退出码 0。保留固定 cf9 基线以便与镜像 gd2eaeb 对比；最新 main 属另一版本组合，后续单独建账。

### 步骤 4：确定双 wheel 对比对象（执行前：防止原装包和新构建包相互污染）

命令：

```bash
docker run --rm -e HCU_ADAPTER_HOST=none --entrypoint python3 \
  10.16.1.152:5000/hcu/base_env/sglang:0.5.22-ubuntu22.04-dtk2610-py3.12-20261129-2203 \
  -m pip show sgl-kernel hcu-adapter
```

结果：镜像原装 `sgl-kernel=0.0.0+dtk2610.torch2130.2611291110.gd2eaeb`、`hcu-adapter=0.5.22+dtk2610.torch2130.2611291110.gd2eaeb`；现有容器安装的是 `gcf9ca3`。命令退出码 0。后续原装 wheel 在独立容器测试，不修改现有容器安装状态。

### 待继续的步骤

接口发现、隔离容器对比、动态矩阵、逐项执行、L1/L1.5 与手动入口将在本次继续逐步追加。当前绝不宣称全量覆盖。

### 步骤 5：创建镜像 wheel 隔离环境（执行前：两套安装状态不能混用）

命令：在 nmz108 上用相同 HCU 设备、镜像和源码挂载，额外创建 `yjl_adapter_ops_image_1201`；SGLang 与 adapter 源码在该容器均只读，镜像原装 wheel 保持未卸装。核心命令为 `docker run -d --name yjl_adapter_ops_image_1201 --privileged --network host --ipc host --shm-size 16g --security-opt label=disable --device /dev/kfd --device /dev/mkfd --device /dev/dri -v /usr/local/hyhal:/opt/hyhal:ro -v <adapter宿主目录>:/work/adapter-das:ro -v <sglang宿主目录>:/work/sglang:ro -e HCU_ADAPTER_HOST=none --entrypoint sleep <上述镜像> infinity`。

结果：容器 ID `2a907e88fc964076bc65392da8e10df087db7afa3ca4619433ea519f89d1b80f`，创建命令退出码 0。未修改已有 `yjl_adapter_ops_1130`。

### 步骤 6：新增当日动态发现入口（执行前：固定 manifest 不能代表当次源码）

新增 `tools/sglang_hcu_daily_verify.py`。该脚本按当次源码 AST 遍历 `python/sglang` 与 `test/registered`，发现受适配的包命名空间中的导入、调用、`torch.ops` 和 `kernel_attr` 字面分派；每个候选记录调用位置、条件表达式、上游测试文件、adapter 静态导出线索。包命名空间是扫描范围，不含硬编码算子名称。`probe` 子命令仅在选定 wheel 环境解析名称和签名，明确标为 `resolved-not-executed`。

初次运行命令：

```bash
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 \
  python3 tools/sglang_hcu_daily_verify.py discover \
  --sglang /work/sglang --adapter /work/adapter-das \
  --out /work/adapter-das/results/daily-20261201/discovery
```

初次结果：退出码 1；在 `git rev-parse` 阶段出现 `/work/sglang` 的 `dubious ownership`，因此未报告扫描成功。原因是容器 root 访问宿主用户拥有的只读 Git 目录。处理：仅执行 `docker exec yjl_adapter_ops_1130 git config --global --add safe.directory /work/sglang`，不改源码；随后用同一命令重跑，退出码 0。

重跑结果：`candidate_symbols=654`、`references=2874`、`dynamic_sites=5`、`parse_errors=0`。输出 `results/daily-20261201/discovery/{discovery.json,matrix.csv}`。这些是跨 `sgl_kernel/aiter/flashinfer/flash_attn/deep_gemm/tilelang` 的**静态候选表达式**，包含包装、工具名与不可达分支；未归并为独立 HCU 算子，全部默认 `hcu_reachability=unclassified`、`execution_status=unverified-no-input-fixture-or-route-proof`，不作通过判定。扫描中出现一条上游 `rpd_utils.py:321` 的无效转义 `SyntaxWarning`，AST 解析错误仍为 0。

### 步骤 7：在两套 wheel 中解析候选（执行前：确认导入身份，解析不等于执行）

命令：分别在 `yjl_adapter_ops_1130`（gcf9ca3）和 `yjl_adapter_ops_image_1201`（gd2eaeb）内，以 `HCU_ADAPTER_HOST=sglang`、`PYTHONPATH=/work/sglang/python` 执行 `python3 tools/sglang_hcu_daily_verify.py probe --inventory <步骤6的discovery.json> --out <各自probe.json>`。镜像容器因 adapter 源码只读，先写 `/tmp/image-wheel-probe.json` 再复制；命令退出码均为 0。

结果：两边各 654 个候选，423 个 `resolved-not-executed`、231 个 `unresolved`；所有候选的解析状态相同。解析结果含部分动态 Python 签名和模块路径，但**没有执行张量输入，不能计为适配通过**。两套版本分别为 gcf9ca3 和 gd2eaeb；Torch、aiter、lightop、Triton 版本相同。产物 `results/daily-20261201/{source-wheel-probe.json,image-wheel-probe.json}`。

问题：结果目录由当前容器的 root 创建，宿主用户 `docker cp` 直接写目标时报 `permission denied`。处理：先复制镜像容器产物到宿主 `/tmp/yjl-image-wheel-probe-1201.json`，再用 `docker cp` 写进当前容器的挂载结果目录；不删除或覆盖既有数据。若以后要由宿主用户直接管理结果，应把输出目录所有权设为宿主 UID，或将容器运行用户统一。

### 步骤 8：两套 wheel 运行同一组选定 SGLang 上游用例（执行前：单纯 import 无法证明数值与语义）

输入文件：`/work/sglang/test/registered/kernels/ops/activation/test_fused_op_gpu_parity.py`、`layernorm/test_fused_op_gpu_parity.py`、`sampling/test_renorm.py`。两套环境均执行：

```bash
docker exec -w / -e HCU_ADAPTER_HOST=sglang -e PYTHONPATH=/work/sglang/python <容器名> \
  python3 -m pytest <上述三个完整路径> -q --import-mode=importlib --tb=line -p no:cacheprovider
```

源码 wheel 容器首次未加 `-p no:cacheprovider`，测试结束时对只读 SGLang 源码树的 `.pytest_cache` 写入失败，出现缓存警告；未影响断言。镜像轮次禁用该插件，解决只读缓存警告。两次 pytest **退出码均为 1**：源码 wheel 为 `67 passed, 10 failed, 3 skipped`；镜像 wheel 也为 `67 passed, 10 failed, 3 skipped`。失败 nodeid 完全相同，均为 `sampling/test_renorm.py::test_top_k_renorm_probs` 的十组大 batch/vocab/k 参数。原始日志在宿主 `/tmp/yjl-source-upstream-1201.log`、`/tmp/yjl-image-upstream-1201.log`，已归档进结果目录。不能据此宣称所有算子兼容，也不能以相同失败数推断两版本代码完全等价。

### 步骤 9：两套 wheel 运行 adapter L1 契约（执行前：上游用例不能替代自有接口合同）

输入文件：`tests/kernels/test_aot_contract_activation.py`、`test_aot_contract_layernorm.py`、`test_aot_contract_quant.py`、`test_aot_contract_rope.py`、`test_aot_contract_topk_moe.py`。在两容器分别以 `HCU_ADAPTER_HOST=sglang`、`PYTHONPATH=/work/sglang/python` 执行 `python3 -m pytest`，五个文件均以 `/work/adapter-das/tests/kernels/` 为前缀，选项 `-q --import-mode=importlib --tb=line -p no:cacheprovider`。

结果：源码 wheel `124 passed, 1 warning`（4.49 秒），镜像 wheel `124 passed, 1 warning`（5.57 秒），两条 pytest 命令退出码均 0。日志归档为 `results/daily-20261201/yjl-source-l1-1201.log` 和 `yjl-image-l1-1201.log`。这些是 **124 个 pytest 用例，不是 124 个独立算子**。top-k 的 L1“恰好 k 项”合同通过，与 L1.5 上游“阈值并列保留”合同冲突；此项不能报整体适配。

### 步骤 10：形成逐项候选矩阵（执行前：未执行项目不得写成通过）

`tools/sglang_hcu_daily_verify.py compare` 读取同一 discovery、两套 probe 和人工核实的 `results/daily-20261201/daily-20261201-evidence.json`，生成 `daily-20261201-compatibility-matrix.csv`。字段含 SGLang 调用位置、两套 wheel 版本与解析签名、adapter 静态实现位置、dtype/shape/stride、参考、执行后端、L1/L1.5、失败原因和证据路径。

结果：首次生成 654 行候选；651 行 `待确认`，1 行 top-k 标记为“相对当前 SGLang 上游测试语义不适配”，SiLU 和 fused-add RMSNorm 各 1 行标记部分适配。后续结合步骤 11 的实际调用跟踪补充了另四条记录，最终 **647 行待确认、6 行部分适配、1 行不适配**。所有未核实字段留“未验证”，未把 423 个可解析接口计作执行通过。详细记录由测试证据人工审阅后附加，**接口发现本身仍由当次 SGLang 源码自动生成**。`compare` 退出码 0；该状态分布反映覆盖缺口，不代表验收完成。

步骤 7 的结果目录宿主写入权限问题，已将本次新建的 `results/daily-20261201` 所有权改为宿主当前 UID/GID `11567:11570`，并归档四份 pytest 日志；没有修改原有未跟踪构建文件。

### 步骤 11：记录真实 Python 算子调用与输入元数据（执行前：pytest 通过不等于目标 wheel 被调用）

新增只读 pytest 插件 `tools/sglang_hcu_route_trace.py`。从**容器内**启动相同三个上游文件时设置 `PYTHONPATH=/work/adapter-das/tools:/work/sglang/python`、`HCU_ADAPTER_HOST=sglang`、`HCU_DAILY_TRACE_OUT=/tmp/<wheel>-route-trace-1201.json`，再给 pytest 加 `-p sglang_hcu_route_trace`。插件仅在 `sgl_kernel` Python 函数收到 HCU 张量时记录调用次数、文件路径、shape、dtype、stride、设备；不读取张量值、不调用 `.item()`，不修改返回值。

两套 wheel 均实际命中相同的 13 个 Python 函数（包含内部 helper）：`silu_and_mul` 4 次、`gelu_and_mul` 4 次、`gelu_tanh_and_mul` 4 次、`rmsnorm` 6 次、`fused_add_rmsnorm` 4 次、`top_k_renorm_prob` 24 次、`top_p_renorm_prob` 27 次，另有 `_check_aot_alignment` 12、`_gated_mul_impl` 8、`_do_rmsnorm` 6、`_lightop_rmsnorm` 3、`_do_fused_add` 4、`_row_parameter` 51。示例：SiLU 输入 `[1,8192]`、fp16、stride `[8192,1]`；fused-add 输入 `[1,4096]`、fp16、stride `[4096,1]`。两轮上游测试仍是 `67 passed, 10 failed, 3 skipped`，pytest 退出码均 1。跟踪产物：`results/daily-20261201/source-route-trace-1201.json` 与 `yjl-image-route-trace-1201.json`，对应 pytest 日志也已归档。**限制**：这证明安装 wheel 的 Python 包装函数收到张量，不证明每次命中的 native/lightop/aiter/Triton 底层函数；未出现在所选测试中的接口仍未执行。

### 步骤 12：扩展 L1 layernorm 分诊（执行前：确认宽度失败与 tier 错误的关系）

命令：两容器分别运行 `python3 -m pytest /work/adapter-das/tests/kernels/test_layernorm.py -q --import-mode=importlib --tb=line -p no:cacheprovider`，环境仍为 `HCU_ADAPTER_HOST=sglang`、`PYTHONPATH=/work/sglang/python`。

结果：两套 wheel 均 `38 passed, 8 failed`，pytest 退出码 1。8 个失败均是 `test_fused_add_variance_fresh_input_graph` 的宽度 128/12289、两个 dtype、两个布尔参数组合，显式请求 `torch` tier；关键错误为 `ValueError: fused_add_rmsnorm: unknown tier 'torch' (candidates: ['lightop', 'triton']); runtime fallback is forbidden`，出自安装包 `hcu_adapter/infra/tier_policy.py:102`。日志 `results/daily-20261201/yjl-{source,image}-layernorm-1201.log`。**类型**：本仓 L1 测试枚举和当前 wheel tier 合同不一致；尚无这些宽度在受支持 tier 上数值错误的证据。建议先由 owner 决定是否恢复 torch 参考档或修订测试枚举，并保留受支持档的独立数值用例；不得静默 deselect 后报全绿。

### 已确认的不一致记录

| 日期/接口 | 源码与 wheel | 期望 / 实际 | 复现与证据 | 影响、分类、建议、状态 |
|---|---|---|---|---|
| 2026-12-01 `sgl_kernel.top_k_renorm_prob` | SGLang `baa9bef` `test/registered/kernels/ops/sampling/test_renorm.py:42-49`；adapter `cf9ca37` `sgl_kernel/sampling.py:26-35`；双 wheel `gcf9ca3`/`gd2eaeb` | 上游按第 k 位阈值保留并列值；两 wheel 恰好保留 k 项。`[989,128256],k=500` 时参考应保留 501 项，实际 500 项，被置零元素期望约 `0.00199`。 | 步骤 8 命令，`yjl-{source,image}-upstream-1201.log`；`topk-adapter-repro.log`；两套调用 trace | L1.5 语义冲突，两套各 10 个 nodeid 失败。先确认官方并列语义；若按阈值，修 adapter 与本仓 L1 预期；若恰好 k，需说明上游判据不适用。状态：**未修复**。 |
| 2026-12-01 `sgl_kernel.fused_add_rmsnorm` 的 `torch` tier | adapter `cf9ca37` `tests/kernels/test_layernorm.py` 与安装 wheel `hcu_adapter/infra/tier_policy.py:102`；双 wheel 同上 | 本仓测试请求 `HCU_FUSED_ADD_RMS_IMPL=torch`；当前轮只接受 `lightop/triton`，调用前抛 `ValueError`。 | 步骤 12 命令，`yjl-{source,image}-layernorm-1201.log` | L1 档位合同冲突，影响 8 个测试组合；不是已证明的 size 数值错误。建议确认支持档位和参考档责任。状态：**未修复**。 |
| 2026-12-01 其余 647 个静态候选 | SGLang `baa9bef`，两 wheel 如上 | 只有导入/调用文本或运行时解析；缺 HCU 实际可达性及合法输入、数值 oracle、底层路由证据。 | `discovery.json`、`compatibility-matrix.csv`、两份 `*-wheel-probe.json` | **覆盖缺口，不是 647 个已证实 adapter 缺陷**。按调用方、模型配置及上游测试逐项分诊并补测试。状态：待确认。 |

### 步骤 13：与构建配置及 native 注册交叉验证（执行前：Python 导出不等于已安装 native）

根据 `setup_hip.py:114` 包含的 `csrc/common_extension_hcu.cc`，扫描器从 `TORCH_LIBRARY_FRAGMENT(sgl_kernel, m)` 中动态读取 `m.def` schema，而非维护固定 native 名单。本日发现源码中 10 个 native schema；在 654 个 SGLang 候选中涉及其中 7 个不同 native 名。两容器在 `probe` 时调用 `sgl_kernel._native.native_available()` 及 `torch._C._dispatch_has_kernel("sgl_kernel::<name>")`，均显示这 7 个注册存在；命令退出码 0。矩阵现含 `native_registration_source`、`source_native_registered`、`image_native_registered`。**注册存在仍不证明某次调用走了 native，也不证明数值正确**；13 个 Python 调用 trace 是另一层证据。当前步骤没有改动 native 代码。

### 步骤 14：按用户确认的 L2 模型范围定分母（执行前：不能把全仓静态候选直接当 HCU 必需接口）

用户确认：以 `tests/tools/run_model_suite.sh` 当前模型清单和默认 HCU 配置作为“实际需要适配”的运行范围。清单为 `q25-05b`、`q3-32b`、`q3-30b-a3b`、`q38-27b-fp8`、`q35-122b-awq`；后者要求 TP4。已在本地扫描入口加入对该脚本 `MODELS` 与 `ORDER` 的动态提取，不写死这五个 ID。针对本机同结构源码运行，提取五项及路径/参数正确；该新增代码的远端同步状态见步骤 15。

只读检查命令：在 nmz108 宿主机 `ls -d` 检查这五个模型目录，并在现有容器 `docker exec yjl_adapter_ops_1130 ls -ld /public/opendas/DL_DATA/llm-models`。结果：宿主机前三项存在；`q38-27b-fp8`、`q35-122b-awq` 目录不存在（`ls` 退出码 1）；现有容器内连模型根目录都没有挂载（`ls` 退出码 2）。因此**本轮无法在现有容器证明五模型真实路由**，也无法由这些模型导出完整 HCU 可达算子分母。解决方案是保留现有两容器，另建只读挂载模型目录的隔离测试容器，先跑可用三模型；缺失的两模型需补齐资源后再测。此项目前未执行。

额外核对：`tests/tools/run_model_suite.sh:14-16` 将 `PYTHONPATH` 设为 `$ADAPTER:$SGLANG_V0521`，若把 `ADAPTER` 设成源码根目录，会遮蔽已安装 wheel；正式 nightly `hcu-nightly-test.yml:171-179` 用 site-packages 符号链接规避。本轮手动模型测试若执行，必须把 `ADAPTER` 指到安装包路径或同样做隔离链接，并核查 `module.__file__`。该脚本固定端口 30036，启动前会停止容器内旧服务；执行前还要检查端口和资源，不直接在现有双 wheel 对比容器盲跑。

### 步骤 15：远端同步审批受限与本地检查（执行前：不能把未同步代码写成已运行）

在向 nmz108 同步新增的 `model_scope()` 代码时，自动审批拒绝 `scp`，理由为**使用额度限制，提示 14:12 后重试**；提示明确说明不是安全性判定。该上传命令未执行，没有尝试绕过审批。随后仅在本地完成代码语法检查和三个针对性检查：别名与平台条件扫描、从模型清单动态提取五项、前后矩阵的新增/删除/状态变化；三项通过。Windows 本地 Python 环境无 pytest，`python -m pytest` 失败为 `No module named pytest`，因此用标准 Python 直接调用这三个无 pytest 依赖的测试函数验证。**截至本条记录，远端分支尚未获得新增模型范围代码与针对性测试文件；以前远端运行结果仍有效，但不包含该最新代码。**

后续处理（同日 14:12 之后）：重试 `scp` 成功，已将更新后的扫描脚本、`tests/tools/test_sglang_hcu_daily_verify.py` 和本日志同步至远端新分支。容器内命令 `python3 -m pytest tests/tools/test_sglang_hcu_daily_verify.py -q --import-mode=importlib -p no:cacheprovider` 退出码 0，**3 passed in 0.04s**。重新运行 `discover` 退出码 0，候选数仍 654、引用 2874、动态点 5、解析错 0、native schema 10；新版 `discovery.json:model_scope` 正确列出五个模型 ID、路径与参数。先前“尚未同步”仅描述当时状态，现已解决。pytest 有插件 `asyncio_default_fixture_loop_scope` 的 deprecation warning，不影响这三项断言。

同步后，在 nmz108 宿主机运行 `python3 -m py_compile` 写仓库根拥有的 `tools/__pycache__` 遇到权限错误；在容器内以 root 对同一脚本运行语法检查成功。该问题是生成缓存权限，不是 Python 语法或算子缺陷；未改动已有缓存权限。

### 步骤 16：隔离模型容器执行 L2 清单中的最小模型（执行前：用真实推理检验源码 wheel，保留原双容器）

先核查宿主模型路径、HCU 显存和固定端口 30036，再从同一镜像创建 `yjl_adapter_ops_model_1201`，把 adapter、SGLang 源码及 `/public/opendas/DL_DATA/llm-models` 只读挂载到原路径。该容器独立于源码单测容器 `yjl_adapter_ops_1130` 与镜像 wheel 容器 `yjl_adapter_ops_image_1201`；模型目录没有写入。镜像 digest 与步骤 1 相同。选清单中存在的 `q25-05b`（`qwen2.5/Qwen2.5-0.5B-Instruct`）。该模型只代表五项中的一项；缺失的后两项仍无法执行。

命令和关键结果：

```bash
# 镜像内原装 wheel 先卸载；首次 pip show 返回 1，确认两包已卸载。
docker exec -w /tmp -e HCU_ADAPTER_HOST=none yjl_adapter_ops_model_1201 python3 -m pip uninstall -y sgl-kernel hcu-adapter
docker exec yjl_adapter_ops_model_1201 python3 -m pip show sgl-kernel hcu-adapter
# dist 对应 cf9ca37 构建，pip 输出 Successfully installed；外层包装 shell
# 的 exit 参数被 Windows PowerShell 展开导致该包装命令退出 1，故必须再查安装态。
docker exec -w /tmp -e HCU_ADAPTER_HOST=none yjl_adapter_ops_model_1201 \
  python3 -m pip install --no-deps /work/adapter-das/dist/*.whl
docker exec yjl_adapter_ops_model_1201 python3 -m pip show sgl-kernel hcu-adapter
docker exec yjl_adapter_ops_model_1201 python3 -c \
  'import sgl_kernel,hcu_adapter; print(sgl_kernel.__file__); print(hcu_adapter.__file__)'
```

安装后 `pip show` 退出 0，两包都是 `0.0.0+dtk2610.torch2130.2611301628.gcf9ca3`，导入路径均为 `/usr/local/lib/python3.12/site-packages`。`--no-deps` 保留镜像 Torch/DTK 等环境；没有把源码目录放入 adapter 的 `PYTHONPATH`。安装包装命令的退出 1 是 `sh: exit: Illegal number: \\`，不是 pip 安装失败；用包版本和导入路径复核解决。选用 HCU 6、独立端口 30136；当时 HCU 6 显存占用约 8 MiB。

```bash
docker exec -d -w /tmp -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python \
  -e HIP_VISIBLE_DEVICES=6 -e CUDA_VISIBLE_DEVICES=6 \
  -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
  -e SGLANG_RUST_BUILD_MODE=never \
  -e TVM_FFI_DISABLE_TORCH_C_DLPACK=1 \
  yjl_adapter_ops_model_1201 sh -c \
  'python3 -m sglang.launch_server --model-path /public/opendas/DL_DATA/llm-models/qwen2.5/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 30136 --page-size 64 --log-level info > /tmp/q25-source-model-1201.log 2>&1'
docker exec yjl_adapter_ops_model_1201 curl -s -o /dev/null -w '%{http_code}' \
  --max-time 2 http://127.0.0.1:30136/health
docker exec yjl_adapter_ops_model_1201 python3 /tmp/q25_source_generate.py
```

启动命令退出 0；启动期间 `/health` 曾返回 `000`、curl 退出 1，当时权重与 graph 尚在加载，继续查看日志而未误判为失败。日志随后显示 `Qwen2ForCausalLM` 权重加载、HCU JIT 编译、graph 捕获，`/health` 返回 **200**、curl 退出 0。生成输入 `{"text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}`；实际输出以 `" Paris. It is ..."` 开头，`completion_tokens=16`、`finish_reason=length`，生成命令退出 0。期望仅为服务可生成非空文本及该简单提示首词为 Paris；生成中后续地理断言不准确，不能据此声称模型精度门 G3 通过。完整日志：`results/daily-20261201/q25-source-model-1201.log`、`q25-source-generation-1201.json`。两文件已复制至源码容器结果目录。为释放显存运行 `docker stop yjl_adapter_ops_model_1201`，命令退出 0；最终 `docker ps -a` 显示容器状态 `Exited (137)`，说明停止过程发出强制终止，不能解释为模型自身崩溃。容器保留，未删除。

本步骤证明源码构建 wheel + 当前 SGLang 源码 + 当前模型可完成**一条** HCU 推理路径。未运行 `run_model_suite.sh` 的四门完整判据、未采集该模型逐算子动态 trace，也未在原装镜像 wheel 下跑同一模型，故不能把本步骤计为五模型对比、完整 L2 或全量接口执行。下一步须在同样挂载的镜像 wheel 隔离容器复测，并用模型运行时轨迹缩小实际可达接口分母。

### 步骤 17：同一模型在镜像原装 wheel 下对照（执行前：区分源码 wheel 与镜像 wheel）

从步骤 1 的同一镜像创建独立 `yjl_adapter_ops_image_model_1201`，同样只读挂载 adapter/SGLang/模型路径，使用 HCU 6；未卸载或安装任何包。`docker exec yjl_adapter_ops_image_model_1201 python3 -m pip show sgl-kernel hcu-adapter` 退出 0，确认镜像原装 `sgl-kernel=0.0.0+dtk2610.torch2130.2611291110.gd2eaeb`、`hcu-adapter=0.5.22+dtk2610.torch2130.2611291110.gd2eaeb`，均在 site-packages。检查包身份时镜像的 Python 自动 bootstrap 输出大量 HCU 路由日志，包元数据仍可读取；正式运行设 `HCU_ADAPTER_HOST=sglang`。

复用步骤 16 的源码 SGLang、同一模型、HCU 可见设备 6、`--page-size 64`、默认 HCU 配置与相同生成输入，仅端口改为 30137、日志改为 `q25-image-model-1201.log`：

```bash
docker exec -d -w /tmp -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python \
  -e HIP_VISIBLE_DEVICES=6 -e CUDA_VISIBLE_DEVICES=6 \
  -e SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
  -e SGLANG_RUST_BUILD_MODE=never \
  -e TVM_FFI_DISABLE_TORCH_C_DLPACK=1 \
  yjl_adapter_ops_image_model_1201 sh -c \
  'python3 -m sglang.launch_server --model-path /public/opendas/DL_DATA/llm-models/qwen2.5/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 30137 --page-size 64 --log-level info > /tmp/q25-image-model-1201.log 2>&1'
docker exec yjl_adapter_ops_image_model_1201 curl -s -o /dev/null -w '%{http_code}' \
  --max-time 2 http://127.0.0.1:30137/health
docker exec -e HCU_ADAPTER_HOST=none yjl_adapter_ops_image_model_1201 sh -c \
  'python3 /tmp/q25_source_generate.py 30137 > /tmp/q25-image-generation-1201.json'
```

启动命令退出 0；初始化时 `/health` 先返回 `000`（curl 退出 1），后为 `503`（curl 退出 0 但尚未健康），最终 **200**（退出 0）。生成命令退出 0，输出与步骤 16 的源码 wheel 请求的 16 个 `output_ids` 相同，文本均为 `" Paris. It is the largest city in Europe and the second largest city in the"`；请求 ID、耗时不同。归档路径为 `results/daily-20261201/q25-image-model-1201.log` 与 `q25-image-generation-1201.json`，已复制到源码容器结果目录。`docker stop yjl_adapter_ops_image_model_1201` 退出 0，最终 `docker ps -a` 显示 `Exited (137)`，与源码模型容器相同；服务健康与生成已在停止前验证，容器保留。

**对比结论**：该单一模型、单一短提示、单次请求上，两套 wheel 均能实际推理并给出相同 token 序列；不能由此证明其全部算子在所有 dtype/size/语义下兼容。L2 清单其余四模型仍未执行，尤其后两模型文件缺失。后续须用模型运行时逐算子 trace 和完整 L2 判据扩展覆盖。

### 步骤 18：用户修正任务边界后重算算子分母（执行前：L2 模型不属于本任务）

用户明确表示“L2 是模型部分不用管的，继续分析”。从本步骤起，本任务聚焦 SGLang 源码的 HCU 算子接口、adapter wheel 契约、真实算子执行和 dtype/size/语义；步骤 14、16、17 是此前按旧边界完成的历史调查，不再作为本任务验收条件，也不要求继续跑五模型。原始记录保留以便追溯。移除扫描脚本对 `tests/tools/run_model_suite.sh` 的模型清单解析和对应测试，不修改生产算子或正式 CI。

命令：更新 `tools/sglang_hcu_daily_verify.py` 与 `tests/tools/test_sglang_hcu_daily_verify.py` 后，在 `yjl_adapter_ops_1130` 执行 `python3 -m pytest tests/tools/test_sglang_hcu_daily_verify.py -q --import-mode=importlib -p no:cacheprovider`，退出 0、**2 passed**。再执行 `python3 tools/sglang_hcu_daily_verify.py discover --sglang /work/sglang --adapter /work/adapter-das --out /work/adapter-das/results/daily-20261201/discovery`，退出 0。输出：654 个静态候选表达式、2874 处引用；其中 509 个候选有直接调用、字面量 getattr 或 kernel_attr 使用，145 个只见导入等引用；直接候选中 `sgl_kernel.*` 132 个、`torch.ops.sgl_kernel.*` 57 个。5 处动态点、0 个解析错误、10 个 native schema。SGLang `srt/utils/rpd_utils.py:321` 的 `SyntaxWarning` 不影响扫描退出和 AST 结果。

进一步对已有矩阵按 `sgl_kernel.*` 的 132 个直接调用候选重算：源码 wheel **59 个运行时可解析但尚未因解析而执行，73 个不可解析**；镜像 wheel 解析状态相同。73 个中含 19 个 `sgl_kernel.allreduce.*`、8 个名字含 `_cpu`，还有 XPU 路径；这些分类不是互斥的，不能求和当成缺失总数。`allreduce` 的源码证据说明“不可解析≠缺陷”：SGLang `python/sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py:18-27` 捕获 `sgl_kernel.allreduce` 的 `ImportError` 并关闭 custom AR，adapter `sgl_kernel/allreduce.py:15-27` 明确使其 retired，转向 aiter/NCCL。因此不能把 19 项自动列为 HCU 未适配。相反，其他不可解析项仍须逐条查看平台条件及替代路由，不能一概排除。

动态调用例子：SGLang `python/sglang/kernels/ops/activation/__init__.py:76` 使用 `getattr(sgl_kernel, self.kernel_attr)(input, out)`；同文件类属性 `kernel_attr = "silu_and_mul"` 等使具体算子可由源码继续追踪。扫描器既报告动态点，又从类属性记录候选；实际 HCU 上是 AOT、AITER、JIT 或 TORCH，仍由分发条件和运行时 trace 确认。当前 132 和 57 都只是更准确的**直接调用候选数**，未完成 HCU 可达性判定，也不等于已执行、数值通过的个数。

对不可解析候选再核查两例，说明需要调用链分析而非按 `hasattr` 判缺失：

- `sgl_kernel.verify_tree_greedy` 在 SGLang `python/sglang/srt/speculative/eagle_utils.py:391-402` 的外层 `_is_cuda or _is_hip or _is_musa` 中，但内层 `_is_cuda or _is_hip` 实际导入 `sglang.kernels.ops.speculative.tree.verify_tree_greedy`；`sgl_kernel` 的导入只在 MUSA 分支。因此这个静态符号不是 HCU 缺失证据。
- **校正同名路径**：顶层 `sgl_kernel.fast_topk_v2` 在两套 wheel 的 probe 中均为 `resolved-not-executed`，模块路径即 `hcu_adapter/features/dsa/dsa_topk.py`；adapter `hcu_adapter/bridges/sglang_indexer_topk.py:14-23` 动态注入该顶层函数。另一个 `sgl_kernel.top_k.fast_topk_v2` 属于 `sgl_kernel.top_k` 子模块，两套 wheel 的 probe 均不可解析。此前把两条路径混称为“fast_topk_v2 静态不可解析”不准确；步骤 21 将对真正不可解析的 QSA 子模块路径给出 HCU 复现。

下一步算子专项：逐条分析 73 个不可解析调用的 HIP/CUDA/CPU/XPU 条件、bridge 和默认分发；从上游调用方提取实际 dtype、形状和输入约束；对真正 HCU 可达的接口补独立执行和参考实现。对 top-k 已有语义冲突继续定位，不放宽测试断言。

### 步骤 19：DSA 顶层 `fast_topk_v2` 桥接的 HCU 尺寸验证（执行前：核实动态桥接后的实际运行）

新增算子专项脚本 `tests/tools/hcu_dsa_topk_bridge_probe.py`，按源码 `hcu_adapter/bridges/sglang_indexer_topk.py:14-23` 的安装方式注入桥接后，直接用 HCU Tensor 调用 `sgl_kernel.fast_topk_v2`。参考结果由严格递增分数在行窗口内的已知局部索引计算，不调用被测实现生成期望。两轮分别在 `yjl_adapter_ops_1130`（`gcf9ca3`）和 `yjl_adapter_ops_image_1201`（`gd2eaeb`）运行同一脚本：

```bash
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_1130 sh -c \
  'python3 tests/tools/hcu_dsa_topk_bridge_probe.py > results/daily-20261201/dsa-topk-source-1201.log 2>&1'
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_image_1201 sh -c \
  'python3 tests/tools/hcu_dsa_topk_bridge_probe.py > /tmp/dsa-topk-image-1201.log 2>&1'
```

两命令退出码均为 0，镜像容器日志随后复制到 `results/daily-20261201/dsa-topk-image-1201.log`。两套 wheel 的四组结果均 `pass=true`、输出 `int32` 且在 HCU：`float16 [2,5],k=3`；`float32 [2,5],k=3`；非对齐 `float32 [2,2049],k=3`；大尺寸 `float32 [2,8193],k=2048`。输入均连续，`row_starts=[1,2]`、`lengths=[W-1,W-2]`；脚本比较**完整输出张量**，日志只打印前三个索引用于阅读。运行模块均为 `hcu_adapter.features.dsa.dsa_topk`，其下层通过 Torch HCU `topk`。`float16` 未用 8193 宽度的严格递增 oracle，因为该范围在 fp16 中会发生表示并列；这不是跳过一个失败用例，而是避免错误的预期生成方法，其他 fp16 大尺寸与并列语义仍待单独测试。

已向当日 evidence JSON 写入该接口的 dtype、shape、stride、约束、参考、实际后端、复现命令、两份日志和未覆盖范围，并重跑 `compare`，退出 0：654 行中 **646 待确认、7 部分适配、1 不适配**。该测试证明桥接函数在四种输入下可执行且值正确；由于脚本显式调用桥接安装，它**尚不证明默认 SGLang DSA 路径自动调用该函数**，也不证明所有 size、非连续输入和并列分数。与 `top_k_renorm_prob` 的 10 个语义失败是不同接口，不得混同。

### 步骤 20：SGLang DSA 上游包装函数验证（执行前：消除步骤 19 的显式桥接限制）

源码 `python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py:51-69` 的 `DSATopKBackend.SGL_KERNEL.topk_func` 在 `is_sgl_kernel()` 分支导入并调用 `sgl_kernel.fast_topk_v2(score,lengths,topk,row_starts=...)`。新增 `tests/tools/hcu_dsa_upstream_route_probe.py`，**不显式调用桥接 install**，在 `HCU_ADAPTER_HOST=sglang` 默认 bootstrap 后从该 SGLang 包装函数进入。输入仍是严格递增 float32、连续二维 score、`row_starts=[1,2]`、`lengths=[W-1,W-2]`，三个尺寸 `[2,5],k=3`、`[2,2049],k=3`、`[2,8193],k=2048`；与解析参考逐元素比较整个输出。

```bash
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_1130 sh -c \
  'python3 tests/tools/hcu_dsa_upstream_route_probe.py > results/daily-20261201/dsa-topk-upstream-source-1201.log 2>&1'
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_image_1201 sh -c \
  'python3 tests/tools/hcu_dsa_upstream_route_probe.py > /tmp/dsa-topk-upstream-image-1201.log 2>&1'
```

两命令退出 0，两日志各有三个 `pass=true`，`sgl_kernel.fast_topk_v2.__module__` 均为 `hcu_adapter.features.dsa.dsa_topk`。镜像日志已归档到 `results/daily-20261201/dsa-topk-upstream-image-1201.log`；源码日志同目录。步骤 19 的“上游路由尚未测”在此被推进为**上游包装函数已执行通过**。仍未证明 SGLang 的生产配置实际选择 `SGL_KERNEL` 而非 `TORCH/FLASHINFER`，也未覆盖完整 DSA pipeline、其他 dtype/layout/并列分数。已更新 evidence JSON 并重跑矩阵，退出 0，状态总数不变：**646 待确认、7 部分适配、1 不适配**。

### 步骤 21：QSA 的 `top_k` 子模块缺口与 size 分支（执行前：区分顶层 DSA 接口和同名 QSA 子模块）

SGLang `python/sglang/srt/layers/attention/qsa/kernel.py:23-49` 的 `qsa_fast_topk` 对 HCU Tensor 的 `logits.is_cuda` 分支，在 `topk=512` 时用 SGLang 自带 JIT；其余受支持值先 `from sgl_kernel import top_k as top_k_module` 再调用 `top_k_module.fast_topk_v2`。`qsa/config.py:16,30,63-67` 明确允许压缩块 top-k 为 **512 或 2048**。这与步骤 19–20 已通过的顶层 `sgl_kernel.fast_topk_v2` 是两个不同接口；此前把顶层 probe 误说成不可解析，已在步骤 18 校正。adapter 的 `hcu_adapter/features/dsa/dsa_topk.py:76-82` 只给 `sgl_kernel` 顶层注入 `fast_topk_v2`，本轮源码检索未找到 `sgl_kernel.top_k` 子模块或对应桥。

新增 `tests/tools/hcu_qsa_topk_probe.py`，用 `float32` 连续 logits `[2,2049]`、`row_starts=[0,1]`、`row_ends=[2049,2049]` 调用**SGLang 原函数**两次，分别 `topk=512/2048`。脚本记录顺序相等与索引集合相等；`512` 的 JIT 路径未声明必须按分数降序，因此不把“顺序不同但集合一致”判成数值错误。`2048` 的导入失败原样抛出，保持非零退出码。

```bash
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_1130 sh -c \
  'python3 tests/tools/hcu_qsa_topk_probe.py > results/daily-20261201/qsa-topk-source-1201.log 2>&1'
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_image_1201 sh -c \
  'python3 tests/tools/hcu_qsa_topk_probe.py > /tmp/qsa-topk-image-1201.log 2>&1'
```

两套 wheel 的最终脚本均退出 **1**，镜像日志归档至 `results/daily-20261201/qsa-topk-image-1201.log`。两日志显示 `topk=512` 输出 `[2,512]`，`set_equal=true`、`ordered_equal=false`；这是已选择索引集合正确，顺序契约需进一步核实。`topk=2048` 两者均抛 `ImportError: cannot import name 'top_k' from 'sgl_kernel'`，源头是上游 `qsa/kernel.py:41`，在内核执行前失败。故这是**接口/size 分支不适配**，不是浮点数值偏差，也不是把 DSA 顶层 `fast_topk_v2` 判失败。当前证据覆盖直接调用 QSA 包装函数；尚未在完整 QSA 模型业务流程验证触发频率。两套 wheel 同样失败，不能归因于 cf9ca37 相比镜像 gd2eaeb 的回归。

已向 evidence JSON 的 `sgl_kernel.top_k.fast_topk_v2` 行加入调用位置、合法的 2048 size、输入、预期、实际错误、双日志与复现命令；重跑 `compare` 退出 0，矩阵现在 **645 待确认、7 部分适配、2 不适配**。建议 owner 在 adapter 提供兼容 `sgl_kernel.top_k` 的模块及 `_FAST_TOPK_SUPPORTED_K` / `fast_topk_v2` 契约，或在 HCU 桥对 QSA 此分支接入等价实现；先确认输出顺序、补齐 512/2048、短行填充、边界/非对齐及非连续布局测试，再修改生产代码。本轮没有改动生产算子或正式 CI。

测试脚本复核：原脚本对 `512` 的索引集合失败只记录异常、不保证最终非零退出（当 `2048` 未来修好时可能误报全绿）。已改成累计所有 case 的失败并在末尾统一报错；源码 wheel 复跑同一命令退出 1，日志仍是 `512 set_equal=true`、`2048 ImportError`。镜像 wheel 的上次运行同样因 `2048 ImportError` 退出 1；脚本控制流修正没有放宽 2048 的失败，也没有修改生产代码或断言预期。此修正保证未来修复 2048 后，其他 case 的失败不会被吞掉。

### 步骤 22：编制可交付进展报告与逐项待确认附录（执行前：不能把“待确认”当成测试通过）

用户要求明确回答分析是否完成，并交付一份逐接口、逐 size 的测试进展 Markdown。先核对 `activation/test_fused_op_gpu_parity.py` 的 fp16/bf16、`[1,8192]/[128,8192]`，`layernorm/test_fused_op_gpu_parity.py` 的 RMSNorm `[1,4096]/[128,4096]/[7,2048]` 和 fused add `[1,4096]/[128,4096]`，以及 `sampling/test_renorm.py` 的 batch `{1,99,989}`、vocab `{111,32000,128256}`、k `{10,100,500}`、p `{0.1,0.5,0.9}`。这一步避免把聚合 pytest 数字误写成每接口全尺寸通过。上游 activation/layernorm 容差仍为文件原值 fp16 `1e-2`、bf16 `2e-2`；sampling `1e-3`。没有调整预期。

为缩小错误分母，根据已审查的源码给 19 个 `sgl_kernel.allreduce.*` 旧 custom AR 候选和 `sgl_kernel.verify_tree_greedy` 的 MUSA 导入分别增加**逐接口**人工证据，状态改为“范围外”，不记“适配”。依据：adapter `sgl_kernel/allreduce.py:15-27` 主动抛 `ImportError`，SGLang `custom_all_reduce_ops.py:18-27` 捕获并关闭；SGLang `eagle_utils.py:391-402` 的 HCU 分支调用其自有 tree 算子，`sgl_kernel` 路径只在 MUSA 分支。将更新后的 `daily-20261201-evidence.json` 上传并在容器运行：

```bash
python3 tools/sglang_hcu_daily_verify.py compare \
  --inventory results/daily-20261201/discovery/discovery.json \
  --source-probe results/daily-20261201/source-wheel-probe.json \
  --image-probe results/daily-20261201/image-wheel-probe.json \
  --evidence results/daily-20261201/daily-20261201-evidence.json \
  --out results/daily-20261201/compatibility-matrix.csv
```

命令退出 0；新矩阵 **654 行 = 7 部分适配 + 2 不适配 + 20 范围外 + 625 待确认**。625 待确认细分：415 两 wheel 可解析但缺逐项执行；210 当前探测不可解析；480 有直接调用候选、145 仅导入等引用。按 provider：flashinfer 203、sgl_kernel 133、aiter 129、torch.ops.sgl_kernel 57、tilelang 50、deep_gemm 46、flash_attn 7。只读核对矩阵中 9 个已测接口的 size/dtype 与日志后，生成 `docs/verification/SGLANG_HCU_ADAPTER_TEST_PROGRESS_20261201.md`，正文按“选定范围通过/不适配/范围外/待确认”解释判据，附录逐项列出 625 个待确认名字、首个源码位置与具体缺失证据。此报告的“部分适配”严格限定到明确列出的输入，不等于完全适配。

### 步骤 23：扩大上游 AMD 算子测试范围（执行前：三个已选文件远不足以覆盖当日源码）

用户要求继续完成全量分析。只读扫描当日 SGLang `test/registered/kernels/ops`：335 个 `test_*.py` 文件中 92 个调用 `register_amd_ci`，静态计 687 个 `test_*` 函数；注册记录的 `est_time` 合计 3178（原字段单位/准确性未核实，不能据此承诺运行时间）。动态清单由新脚本 `tools/sglang_amd_test_inventory.py` 从**当日测试源码 AST**提取，保存 `results/daily-20261201/amd-test-inventory.json`，命令 `python3 tools/sglang_amd_test_inventory.py --sglang /work/sglang --out results/daily-20261201/amd-test-inventory.json` 退出 0。注册 AMD 不等于当前 HCU 实际运行；文件可因架构、依赖或运行时条件跳过。

为保留逐文件原始日志、退出码、超时和 HCU Tensor 调用 trace，新增手动入口 `tools/sglang_hcu_amd_suite_run.py`。该脚本按清单逐文件调用 pytest，4/8 GPU 注册文件另列 `multi`，当前先跑单 GPU 文件；每个文件的原始日志、trace 和累积 `results.json` 保留，失败不中止后续文件。执行前 `/opt/dtk/bin/rocm-smi --showmeminfo vram` 显示 8 卡各约 2 MiB 已占用。源码 wheel 容器选 HCU 7，镜像 wheel 容器选 HCU 6；没有改动旧容器的安装包。

```bash
# 已人工触发；运行中的结果随文件写入，不能在结束前报总体通过率。
docker exec -d -w /work/adapter-das -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 sh -c \
  'python3 tools/sglang_hcu_amd_suite_run.py --inventory results/daily-20261201/amd-test-inventory.json --sglang /work/sglang --out results/daily-20261201/amd-source-single --mode single --gpu 7 > results/daily-20261201/amd-source-single-driver.log 2>&1'
docker exec -d -w /tmp -e HCU_ADAPTER_HOST=none yjl_adapter_ops_image_1201 sh -c \
  'python3 /work/adapter-das/tools/sglang_hcu_amd_suite_run.py --inventory /work/adapter-das/results/daily-20261201/amd-test-inventory.json --sglang /work/sglang --out /tmp/amd-image-single --mode single --gpu 6 > /tmp/amd-image-single-driver.log 2>&1'
```

两个启动命令均退出 0，进程已在各容器运行；这只证明启动，**本条记录时尚无 92 文件总体结果**。需等每个 `results.json` 完成，再区分通过、失败、跳过和因硬件/依赖无法执行的文件，并比较两套 wheel。同一 SGLang 测试文件可能覆盖多个算子，一项算子也可能需要多文件；不能把 687 个函数当作 687 个独立算子。

运行中发现源容器的 `--out` 给了相对路径，pytest 子进程 `cwd=/tmp` 使 trace 写到 `/tmp/results/daily-20261201/amd-source-single/`，而逐文件日志和 `results.json` 在仓库 `results/...`；当前 driver 将部分源 trace 记为 `missing`。这是归档路径问题，不是算子失败。已将后续脚本入口修订为先 `resolve()` 输出目录并让 pytest 使用 `-rs` 显示跳过原因；已启动的进程仍使用旧代码，完成后须复制 `/tmp` 的源 trace 到归档目录并校正索引，不能假装已有完整 trace。镜像容器的输出目录本来就是绝对 `/tmp/amd-image-single`。这两个运行中的进程未被重启或删除。

### 步骤 24：DSV4 top-k v1 HIP native 接口复现（执行前：核对另一个静态不可解析 torch.ops 是否真被 HCU 调用）

SGLang `kernels/ops/attention/dsv4/topk.py:104-121` 在 `is_hip_runtime()` 为真时调用 `torch.ops.sgl_kernel.deepseek_v4_topk_transform_512`；`kernels/jit/utils/common.py:55-56` 以 `bool(torch.version.hip)` 判定真实 HIP runtime。`srt/layers/attention/dsv4/indexer.py:937-963` 在未选 top-k v2 时调用该 v1 包装函数，而 `srt/environ.py:1342` 的 `SGLANG_OPT_USE_TOPK_V2` 默认 True，故**此缺口位于可选 v1 路径，不证明默认 v2 失败**。

新增 `tests/tools/hcu_dsv4_topk_v1_probe.py`，输入 float32 HCU score `[2,513]`（连续但宽度非对齐）、`seq_lens=[513,512]`、page table 连续、预分配 int32 输出 `[2,512]`、`page_size=1`。用真实 `topk_transform_paged` 包装函数调用；若成功将对选出索引集与解析期望比较，失败原样抛出。两套 wheel 分别在隔离容器 HCU 5 运行，命令只差容器和日志路径：

```bash
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python -e HIP_VISIBLE_DEVICES=5 -e CUDA_VISIBLE_DEVICES=5 \
  yjl_adapter_ops_1130 sh -c \
  'python3 tests/tools/hcu_dsv4_topk_v1_probe.py > results/daily-20261201/dsv4-topk-v1-source-1201.log 2>&1'
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python -e HIP_VISIBLE_DEVICES=5 -e CUDA_VISIBLE_DEVICES=5 \
  yjl_adapter_ops_image_1201 sh -c \
  'python3 tests/tools/hcu_dsv4_topk_v1_probe.py > /tmp/dsv4-topk-v1-image-1201.log 2>&1'
```

两命令退出 **1**；两日志均显示 `hip_runtime=true`，随后在 torch.ops 命名空间查找时抛 `AttributeError: '_OpNamespace' 'sgl_kernel' object has no attribute 'deepseek_v4_topk_transform_512'`，内核没有执行。镜像日志已复制归档 `results/daily-20261201/dsv4-topk-v1-image-1201.log`。这是一条**可选 v1 分支的 native 接口缺失**；不能解释成输入非对齐导致数值失败。两套 wheel 同样失败，非 cf9ca37 相对镜像 gd2eaeb 的新增回归。已在 evidence JSON 增加此接口、复现输入和日志，`compare` 退出 0，矩阵现 **654 = 7 部分适配 + 3 不适配 + 20 范围外 + 624 待确认**；进展报告正文及 624 行附录同步更新。正式生产代码和 CI 未改。

### 步骤 25：扩展 AMD 注册用例及分诊（执行前：已有三个文件不能代表当日算子全集）

检查当日 SGLang `test/registered/kernels/ops` 的注册调用后，运行 `python3 tools/sglang_amd_test_inventory.py --sglang /work/sglang --out results/daily-20261201/amd-test-inventory.json`；退出 0，找到 **92 个含 `register_amd_ci` 的文件、687 个 `test_*` 函数**。这只是 AMD 上游测试候选，不能据此认定 HCU 默认配置可达。随后在两套 wheel 的独立容器手工启动 `tools/sglang_hcu_amd_suite_run.py --inventory ... --sglang /work/sglang --out ... --mode single --gpu 7`（源码 wheel）与 `--gpu 6`（镜像 wheel），逐文件执行 pytest，保存退出码、完整日志和 trace。每个失败继续运行其余文件，没有改动上游预期或容差；批次尚在运行，最终汇总须以 `amd-*-single/results.json` 为准。两套使用同一 SGLang commit 和文件顺序，L2 模型测试不纳入。

初步定位：`attention/test_rope.py` 在默认 `HCU_PLATFORM_SEMANTICS=cuda` 下两套各 **5618 failed、6 passed、144 skipped**，5618 个失败同为测试参考函数在 `test_rope.py:133-139` 误入 `flashinfer.rope.apply_rope_with_cos_sin_cache_inplace`，而 HCU 代理没有该 CUDA-only 入口。以相同源码文件设置 `HCU_PLATFORM_SEMANTICS=hip`，在两容器分别运行 `python3 -m pytest /work/sglang/test/registered/kernels/ops/attention/test_rope.py -q --import-mode=importlib -p no:cacheprovider -k test_rope_position_dtypes --tb=short`，两次退出 **0**、各 **2 passed、5766 deselected**，日志 `rope-hip-reference-{source,image}.log`。这只证明两例在 HIP 参考分支通过，**不把 5618 例标为算子不适配或已修复**；需要补全正确语义下的测试。

随后两容器均设置 `HCU_PLATFORM_SEMANTICS=hip`，对同一文件执行无 `-k` 的全文件命令 `python3 -m pytest /work/sglang/test/registered/kernels/ops/attention/test_rope.py -q --import-mode=importlib -p no:cacheprovider --tb=line -rs`；两命令均退出 **0**，各 **5624 passed、144 skipped**（唯一跳过理由为 `head_dim < rope_dim` 的无效配置），耗时约 211 秒。原始日志 `rope-hip-full-{source,image}.log` 已归档。该结果支持 SGLang 自有 RoPE JIT 在这批合法 dtype/shape 下数值符合 Torch 参考；不直接为 654 个跨 provider 接口全量背书。

`diffusion/test_model_fast_paths.py::test_hunyuan_quality_qknorm_matches_rmsnorm` 两套均失败：上游 `hunyuan_qknorm_site.py:22-92` 因导入 `flashinfer.norm.qk_rmsnorm_cute` 成功而挂载融合，bf16 packed `[1,257,3,24,128]` 的 Q/K 视图调用时，`hcu_adapter/_base.py:58` 抛 `NotImplementedError`。已将该可选入口列入 evidence，运行 `compare` 退出 **0**，矩阵为 **654 = 7 部分适配 + 4 不适配 + 20 范围外 + 623 待确认**。其余该文件的三处失败暂待归因。

为排除同类平台分支误报，另在两容器设置 `HCU_PLATFORM_SEMANTICS=hip`，以 `-k test_hunyuan_quality_qknorm_matches_rmsnorm` 单独重跑；两命令均退出 **1**，仍由同一 `NotImplementedError` 失败，日志 `hunyuan-qknorm-hip-{source,image}.log`。因此该接口缺口不依赖默认 cuda 语义；未执行数值内核，仍不能把它写成 head_dim=128 的计算错误。

`diffusion/test_modulate.py` 两套均 **854 failed、183 passed**；其中 792 例属于 `test_timestep_embedding_matches_diffusers`，SGLang `timestep_embedding_jit.py:31-56` 传真实 HCU Tensor，`kernels/jit/csrc/diffusion/timestep_embedding.cuh:138` 的 `TensorMatcher` 要求 `kDLCUDA` 却收到 `rocm:0`。这是 SGLang JIT 与 HCU/DTK 的互操作问题候选，不能计为 792 个 adapter wheel 接口缺失或 size 数值错误；其他 62 个失败仍需分诊。`attention/test_minimax_decode_topk.py` 两套均 **32 failed、128 passed**，30 个失败集中 `max_ctx=131072`（另有 2 个对抗输入），属于 SGLang 自有 JIT 的数值/语义调查项，尚未判 adapter 缺陷。`attention/test_topk_v2.py` 源码 wheel **288 passed、18 skipped**；这是 SGLang DSV4 v2 路径测试，不能抵消 v1 native 接口缺失。原始逐文件日志均在 `amd-*-single/`。

为核对另外两个看似“缺算子”的文件，另在两容器设置 `HCU_PLATFORM_SEMANTICS=hip` 并分别执行 `python3 -m pytest /work/sglang/test/registered/kernels/ops/attention/test_dsv4_indexer_quant.py -q --import-mode=importlib -p no:cacheprovider --tb=line -rs` 和同参数的 `test_dsv32_indexer_fusion.py`；四条命令均退出 **0**，前者各 **19 skipped**（12 个 gfx942 规则、7 个 CUDA-specific），后者各 **7 skipped**（CUDA-specific）。日志 `dsv4-indexer-hip-{source,image}.log`、`dsv32-indexer-hip-{source,image}.log`。默认 cuda 语义批次中的 19 与 4 个失败因此属于测试平台分支不一致，**HIP 语义下的跳过也不能算算子通过**。

`layernorm/test_fused_rms_fp8_group_quant.py` 在两套默认配置下各 **12 failed、3 passed**，失败均为 HCU `aiter.ops.triton.fused_fp8_quant.fused_rms_fp8_group_quant` 占位函数抛 `NotImplementedError`；再以 HIP 语义单独运行 `-k test_fused_rms_fp8_group_quant`，两容器仍退出 **1**，同一错误，日志 `fused-rms-fp8-hip-{source,image}.log`。但生产源码 `srt/models/deepseek_v4.py:381-383,1758-1759,1898-1899` 与 `srt/layers/layer_boundary/residual/add_norm.py:64-99` 对该 aiter 路径设置 gfx95/gfx1250 条件，本机为 gfx938。当前仅证明**直接上游测试调用失败**，默认 BW1101 生产调用可达性尚未证明，暂保留矩阵“待确认”，不把 12 个用例当成 12 个必需接口缺陷。该测试包含 `[32,128]`、`[128,7168]` 等形状及 bf16/fp16，均在占位函数处停下，不能判数值或 size 上限。

批次启动时源码 wheel 的输出参数为相对路径，子进程 `cwd=/tmp` 使 trace 落到 `/tmp/results/daily-20261201/amd-source-single/`；已将脚本入口改为先解析绝对路径，但运行中的进程仍使用旧代码。完成后必须复制 trace 并校正索引，保留原始记录。镜像 wheel 输出原本就是绝对路径。此项是归档问题，不是算子错误。

### 步骤 26：90 个单卡 AMD 注册文件完成、双 wheel 对比与 trace 归档

两容器后台 driver 均退出运行，`amd-source-single-driver.log` 和 `amd-image-single-driver.log` 各有 **90 条**逐文件记录；对应 `results.json` 各有 90 项，文件顺序、退出码及 pytest 摘要逐项相同：**67 文件退出 0、18 文件退出 1、5 文件退出 5；每套 5448 passed、6613 failed、491 skipped**。5 个退出 5 的文件只有跳过/未收集，不能算通过。运行对象是 SGLang commit `baa9befa` 的当日 AMD 注册单卡测试，来源/镜像 wheel 均在步骤 1 与进展报告记录；并未覆盖两个多卡注册文件。这里的数量是参数化用例和文件数，**不是独立算子数**。

执行 `docker cp yjl_adapter_ops_image_1201:/tmp/amd-image-single /tmp/amd-image-single-archive`，再复制至源码容器 `results/daily-20261201/amd-image-single/`；退出均 0，镜像原始日志/trace 保留。源码容器用 `cp -n /tmp/results/daily-20261201/amd-source-single/*.trace.json results/daily-20261201/amd-source-single/` 归档误落的 trace；随后执行 `python3 results/daily-20261201/finalize_amd_source_traces.py`，退出 0，输出 `files=90, traces_archived=90, missing=0`，生成 `amd-source-single/results-with-archived-traces.json`。原始 `results.json` 未覆盖，便于审查路径修正。

进一步核对 `moe/test_sigmoid_gate_mul_broadcast.py`：两 wheel 同一 6 例在 `[32,8192]`、`[16,16384]` 的 bf16/fp16/fp32 输入报 Triton `Required: 2048 threads, Hardware limit: 1024`；较小输入在同文件通过。源码 `kernels/ops/moe/triton_sigmoid_gate_mul.py` 是 SGLang 自有实现，故记录为 **HCU 尺寸/资源不适配，但未归因于 adapter wheel 接口**。`moe/test_int8_kernel.py` 的 8 例失败定位在已安装 `aiter/fused_moe_c.py:2480` 的 assert，实际约束和 adapter 路由仍待核。报告已把这些与已确认的 adapter 四项缺口分列。生产算子代码与 CI 配置尚未在 nmz108 改动。

对两套 `amd-*-single` 逐文件 trace 运行 `sglang_hcu_trace_summary.py`，两次退出 0、各 `observed_python_symbols=19, traces_missing=0`。两个 JSON 的函数名集合和次数逐项相同，例如 `sgl_kernel.layernorm.rmsnorm` 各 4032 次、`sgl_kernel.moe.moe_align_block_size` 各 152 次、`sgl_kernel.sampling.top_k_renorm_prob` 各 24 次。19 个名字混有私有 helper，且失败文件中的调用不能判数值通过；此数仅证明 Python wrapper 的 HCU Tensor 路由。结果为 `amd-{source,image}-observed-python-calls.json`。

### 每日手动执行步骤（无自动定时）

本日已经验证的三个脚本入口及参数如下；将 `20261201` 改为执行日期，并先核对两容器挂载、wheel 身份及 SGLang HEAD：

```bash
# 在源码 wheel 容器重新扫描当日 SGLang 源码
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 \
  python3 tools/sglang_hcu_daily_verify.py discover \
  --sglang /work/sglang --adapter /work/adapter-das \
  --out /work/adapter-das/results/daily-20261201/discovery

# 在两套隔离容器分别核对安装态接口；镜像容器结果写入其 /tmp，之后复制归档
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_1130 \
  python3 tools/sglang_hcu_daily_verify.py probe \
  --inventory results/daily-20261201/discovery/discovery.json \
  --out results/daily-20261201/source-wheel-probe.json
docker exec -w / -e HCU_ADAPTER_HOST=sglang \
  -e PYTHONPATH=/work/sglang/python yjl_adapter_ops_image_1201 \
  python3 /work/adapter-das/tools/sglang_hcu_daily_verify.py probe \
  --inventory /work/adapter-das/results/daily-20261201/discovery/discovery.json \
  --out /tmp/image-wheel-probe.json

# 将镜像 probe 归档后，在源码 wheel 容器汇总矩阵
docker exec -w /work/adapter-das -e HCU_ADAPTER_HOST=none yjl_adapter_ops_1130 \
  python3 tools/sglang_hcu_daily_verify.py compare \
  --inventory results/daily-20261201/discovery/discovery.json \
  --source-probe results/daily-20261201/source-wheel-probe.json \
  --image-probe results/daily-20261201/image-wheel-probe.json \
  --evidence results/daily-20261201/daily-20261201-evidence.json \
  --out results/daily-20261201/compatibility-matrix.csv
```

`probe` 不执行算子。上游与 L1 的 pytest 命令、输入文件和调用跟踪参数见步骤 8、9、11、12；每次人工选定测试范围时必须将未选接口列为未验证。以上**不自动抓取远端新 commit、不自动选择合法张量输入、不自动形成全覆盖**。这样设计是为了让缺口显式存在，不用猜测输入或伪造通过。

1. 人工连接 nmz108，检查容器、镜像 digest、GPU、Torch/DTK/vendor wheel、两 adapter wheel 的版本/安装路径，检查两个 Git 仓库的分支、HEAD、未提交文件。更新当日选定的 SGLang 分支/commit；若 adapter 分支更新，先从该源码重建双 wheel 并在隔离容器安装，绝不能把旧 wheel 当新源码测试。镜像原装 wheel 保持在独立容器，不与源码 wheel 混装。
2. 在当前源码 wheel 容器手动执行 `python3 /work/adapter-das/tools/sglang_hcu_daily_verify.py discover --sglang /work/sglang --adapter /work/adapter-das --out /work/adapter-das/results/daily-YYYYMMDD/discovery`。脚本每次重新解析当日源码，无固定算子清单；保存 commit、候选、动态点及解析错误。
3. 分别在两容器执行该脚本的 `probe --inventory <当日discovery.json> --out <各自probe.json>`；设置 `HCU_ADAPTER_HOST=sglang` 和 `PYTHONPATH=/work/sglang/python`。核对版本、模块路径及签名。解析失败仍标待分诊。
4. 根据 discovery 的 `upstream_test_files`、调用点和参数约束选择需要执行的算子用例；两套 wheel 用**同一批**上游文件、dtype、shape 跑 L1/L1.5。调用跟踪使用 `-p sglang_hcu_route_trace`、`PYTHONPATH=/work/adapter-das/tools:/work/sglang/python` 和 `HCU_DAILY_TRACE_OUT=<各自路径>`。对需要桥接的专项接口，可运行 `python3 tests/tools/hcu_dsa_topk_bridge_probe.py`，但必须标注这是直接桥接验证，不能冒充上游路由。保存 pytest 原始日志、退出码、输入、oracle 和 trace。对无合法输入 fixture 的候选保持 `unverified`，建立 owner 与补测任务。本任务不以 L2 模型运行结果验收。
5. 复核每个失败，把经人工核实的事实写入当日 evidence JSON，再运行 `compare --inventory ... --source-probe ... --image-probe ... --evidence ... --out .../compatibility-matrix.csv`。若有前一日矩阵，运行 `python3 tools/sglang_hcu_daily_verify.py diff --previous <昨日矩阵.csv> --current <当日矩阵.csv> --out <当日diff.json>`，检查新增、消失、签名、状态、调用位置和覆盖变化。首日无历史矩阵，标明“无前日可比”，不得造一个全绿基线。
6. 将本日期的操作前/后、命令、退出码、问题及处理、L1/L1.5 状态和未覆盖项追加到本文件。不要覆盖旧日期；只通过人工手动运行，不增加 cron 或自动 schedule。

**当前验收状态**：已建立手动入口、双 wheel 隔离、动态候选清单、两套解析比较、选定 L1/L1.5 执行和部分真实调用证据；**未达到“全部 HCU 可达接口逐项执行”**。目前 654 是跨多个 provider 的静态候选表达式，`sgl_kernel.*` 的 132 个直接调用候选也尚非 HCU 必需接口数；当前矩阵 **623 项待确认、7 项部分适配、4 项不适配、20 项有依据的范围外**，不能宣称全量算子兼容性完成。四处已复现不适配是 top-k 并列值语义、QSA 2048 子模块导入失败、DSV4 top-k v1 native op 缺失与 Hunyuan QKNorm 可选融合占位函数。下一步需补平台分支、bridge/分发、合法输入和 oracle，逐项获得独立执行证据。L2 模型测试不在本任务范围内。

## 2026-12-02：每日 CI 方案与组织仓库分支交付

用户本日明确要求改为每日 CI 自动触发，因此上述“每日手动、无定时”仅记录 12-01 既有实现，后续以本日要求为准。目标仓库由用户纠正为 `HYGON-AI/adapter-das`，不向个人 fork 推送。查看组织 `main` 最新 commit `3a259c5b7a2e04f580271088164aa33709cecb24` 与 `.github/workflows/hcu-nightly-test.yml`：该 workflow 已有 `schedule` 和 HCU 单卡容器，且自身构建安装源码 wheel。基于最新 `main` 建本地分支 `feature/hcu-adapter-daily-verification-20261202`，只加入动态发现、两套 wheel 探测、AMD 注册测试逐文件运行、静态/执行报告、前次 artifact diff 及历史进展文档；不改生产算子或 L2 工作流逻辑。

本地执行 `python -m py_compile` 检查新增工具，通过；PyYAML 加载 workflow，通过；`git diff --check` 通过。在本地 SGLang `baa9befa` 源码上运行 `python tools/sglang_hcu_daily_verify.py discover --sglang ../sglang --adapter . --out ../../outputs/daily-ci-local-discovery-latest`，退出 0，结果仍为 **654 候选、509 直接调用等、145 仅导入、0 解析错误**；`sglang_amd_test_inventory.py` 退出 0，得到 **92 文件、687 测试函数**；报告生成器退出 0。Windows 沙箱初次 git 读取 SGLang 时遇到 dubious ownership，改为仅给该命令设置 `GIT_CONFIG_COUNT/KEY/VALUE` 的 `safe.directory` 环境，未更改用户全局 Git 配置后重跑成功。

CI 设计：在卸载镜像原装 wheel 前 fresh clone 当日 SGLang 并生成 inventory、镜像 probe；复用现有 nightly 源码双 wheel 构建安装步骤后生成源码 probe/比较矩阵；L1.5 gate 后用 HCU 单卡逐文件跑当日 AMD 注册测试，生成日志、trace、Markdown；尝试读取前一次已完成运行的 artifact，缺历史时明确记录无基线；当前结果单独上传 `hcu-daily-operator-<run_id>-<attempt>` artifact，保留 30 天。测试失败不会被放宽容差或涂成通过；测试文件级失败与独立算子缺陷由报告分开说明。GitHub `schedule` 只读取默认分支，故新分支必须合入 `main` 才会每日执行，分支本身不能证明自动调度已生效。

组织仓库最初拒绝写入：GitHub 连接身份 `yuanxiaotian123` 的 repo 元数据为 `push=false`，`create_branch` 与本地 `git push` 均返回 HTTP 403。用户随后确认已授予写权限。重试本地 `git push -u origin feature/hcu-adapter-daily-verification-20261202` 成功；组织仓库分支 API 再次读取证实远端 commit 为 `8371d6e7828cb417c7fd01064730be0eb07e45a2`，与本地一致。GitHub 连接器创建 draft PR 仍返回 `Resource not accessible by integration` / HTTP 403；此权限与 Git push 凭据不同，分支已交付，但 PR 尚未创建、定时任务尚未合入默认分支，也尚无组织 runner 上的新 CI 执行结果。

### 多卡注册文件补测与留证

在两套 wheel 容器内以 `HCU_PLATFORM_SEMANTICS=hip`、`--mode multi --gpu 0,1,2,3,4,5,6,7` 运行同一份动态 AMD inventory。源码 wheel 命令为 `python3 tools/sglang_hcu_amd_suite_run.py --inventory results/daily-20261201/amd-test-inventory.json --sglang /work/sglang --out results/daily-20261201/amd-source-multi --mode multi --gpu 0,1,2,3,4,5,6,7`；镜像 wheel 使用相同脚本和 inventory、输出 `/tmp/amd-image-multi`。镜像容器第一次误传本地新版脚本才支持的 `--platform-semantics hip`，CLI 退出 2，未生成结果；改用环境变量后脚本运行完成。将镜像容器 `/tmp/amd-image-multi` 通过 `docker cp` 归档到宿主机同一 `results/daily-20261201/amd-image-multi`。

两套各自的 `results.json` 均记录 2 文件退出码 0、pytest 各 `1 skipped`，trace 无实际调用。`test_all_reduce_mhc_hip.py:100` 跳过原因为需要 4 张 gfx950 GPU；`test_quick_allreduce_bf16_range.py:84` 跳过原因为需要至少 4 张受支持 ROCm GPU。当前 8 张 gfx938 不满足架构条件，因此这是**硬件未覆盖**，不能写为接口适配或失败。原始日志在 nmz108 `/public/home/yuanjl1/2026/1130_op_adapter-das/adapter-das-codex-cf9ca37/results/daily-20261201/amd-{source,image}-multi/`，后续须在支持的硬件上复测。
