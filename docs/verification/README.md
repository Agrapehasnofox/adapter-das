# SGLang HCU 算子兼容性日报

## 范围与判定

该流程检查当日 `release/v0.5.22` 分支的 SGLang 源码与本次 adapter-das CI checkout。L2 模型测试不属于本报告。GitHub Actions 的 `HCU Nightly (K8s)` 已按日调度；本分支的新增步骤需合入默认分支后，才会由 `schedule` 每日执行。每次运行的结果上传为 `hcu-daily-operator-<run_id>-<attempt>` artifact，保留 30 天。

报告分三层，不可混为“全部适配”：

1. `discovery/discovery.json`、`static-discovery-report.md`：AST 从当日 SGLang 源码重新发现 `sgl_kernel`、`torch.ops.sgl_kernel`、`aiter`、`flashinfer`、`flash_attn`、`deep_gemm` 和 `tilelang` 引用，记录调用点及分支条件。候选表达式含非 HCU 路径，不是必需算子数。
2. `image-wheel-probe.json`、`source-wheel-probe.json`、`compatibility-matrix.csv`：在同一容器中，先探测镜像原装 wheel，再从当前 adapter checkout 构建并安装 wheel 后探测。`resolved` 只证明入口存在；安装路径、版本及签名均写入探测结果。未执行的接口保持待确认。
3. `amd-source-single/results.json`、`amd-suite-report.md`、逐文件日志及 trace：动态找出当日 SGLang `register_amd_ci` 的单卡算子测试文件，逐文件用源码 wheel 在 HCU 上执行，使用 `HCU_PLATFORM_SEMANTICS=hip` 选择上游 ROCm 参考分支。pytest 参数化用例数不等于独立算子数；跳过、无用例、超时和失败均不是通过。测试文件中的 CUDA 专用、gfx95 专用或 SGLang 自有 JIT 路径需要人工归因。

`observed-python-calls.json` 汇总 trace 中真实收到 HCU Tensor 的 `sgl_kernel` Python 函数名与尺寸样本；它包含内部 helper，不等于独立算子数，也不证明下层 kernel 数值正确。

`previous-fetch.json` 记录是否取到前一次已完成运行的 artifact；有基线时另生成 `compatibility-diff.json`，比较接口新增、消失、位置及状态变化。首次运行或历史 artifact 不可用时明确写“无基线”。

本流程使用 `ci/ci_docker_image` 选择的镜像和现有 nightly L1.5 容器/构建步骤。源码 wheel 来自本次 adapter checkout，不能用镜像预装 wheel 冒充。HCU 逐项“适配”还需要确认生产路径可达、合法 dtype/shape/stride、数值或语义参考与底层路由；CI 不会根据 `hasattr` 或测试文件总体退出码自动宣告全覆盖。

## 手动复现

在具备 DTK、HCU、两套 wheel 环境的容器中运行：

```bash
python3 tools/sglang_hcu_daily_verify.py discover --sglang /path/to/sglang --adapter . --out results/daily-operator/discovery
python3 tools/sglang_amd_test_inventory.py --sglang /path/to/sglang --out results/daily-operator/amd-test-inventory.json
HCU_ADAPTER_HOST=sglang PYTHONPATH=/path/to/sglang/python python3 tools/sglang_hcu_daily_verify.py probe --inventory results/daily-operator/discovery/discovery.json --out results/daily-operator/source-wheel-probe.json
python3 tools/sglang_hcu_amd_suite_run.py --inventory results/daily-operator/amd-test-inventory.json --sglang /path/to/sglang --out results/daily-operator/amd-source-single --mode single --gpu 0 --platform-semantics hip
python3 tools/sglang_hcu_amd_suite_report.py --results results/daily-operator/amd-source-single/results.json --out results/daily-operator/amd-suite-report.md
```

`probe` 应从源码树外运行，以免 `sgl_kernel/`、`hcu_adapter/` 或 egg-info 遮蔽已安装 wheel。CI 在 `/` 工作目录执行 probe；镜像 wheel 的 probe 必须在卸载/重装前完成。两套 wheel 的比较通过 `sglang_hcu_daily_verify.py compare` 完成。

2026-12-01 的人工基线、已复现问题、尺寸与未覆盖清单见本目录的 `SGLANG_HCU_ADAPTER_TEST_PROGRESS_20261201.md` 和 `SGLANG_HCU_ADAPTER_DAILY_VERIFICATION_LOG.md`。该基线的 SGLang 为 `baa9befa`、adapter 为 `cf9ca37`；其结论不可直接外推到后续提交。
