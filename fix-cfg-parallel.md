# MOVA 与 ParallelExecutor 修改说明


---

## 一、`python/sglang/multimodal_gen/runtime/models/model_stages/mova.py`

### 1. CFG 并行分支修复（MOVADenoisingStage.forward）

- **问题**：`do_classifier_free_guidance=True` 且 `enable_cfg_parallel=True` 时，只计算了 `pos`（rank 0）或 `neg`（rank 1），没有通过 `_cfg_combine` 得到 `visual_noise_pred` / `audio_noise_pred`，后续 `scheduler.step_from_to(...)` 会因变量未定义而报错。
- **修改**：
  - 在 CFG 并行分支内增加对 `_cfg_combine` 的调用，得到 `visual_noise_pred`、`audio_noise_pred`。
  - 在 CFG 并行分支内增加可选的 `_apply_guidance_rescale` 调用。
  - 将 `scheduler.step_from_to` 及下一对 timestep 的解析提到 `else:  # do_classifier_free_guidance` 的同一层级，使**串行 CFG** 与 **CFG 并行**共用同一段“更新 latents”的逻辑，避免并行分支漏掉 step。

### 2. 设备迁移（CFG 并行下 broadcast 后）

- **修改**：在 `forward` 开头、使用 `paired_timesteps` 之后，增加将 batch 内张量迁到本进程设备的逻辑（`batch.latents`、`batch.audio_latents`、`batch.y` / `batch.image_latent`、`batch.prompt_embeds`、`batch.negative_prompt_embeds`、`batch.paired_timesteps`）。
- **原因**：CFG 并行下 `broadcast_pyobj` 反序列化后的张量可能仍在发送方设备，需统一迁到 `get_local_torch_device()`。

### 3. _cfg_combine

- **修改**：all-reduce 前对局部结果调用 `.contiguous()`，即
  `return cfg_model_parallel_all_reduce(partial.contiguous())`。
- **原因**：保证传入通信 op 的显存连续，避免潜在错误或性能问题。

### 4. inference_single_step 中的 device

- **修改**：`device = get_local_torch_device()`，不再使用 `device = visual_latents.device`。
- **原因**：在 CFG 并行等场景下，传入的 latent 可能来自 broadcast，设备可能与本进程不一致，统一用本进程设备更稳妥。

### 5. 注释与调试输出

- **新增**：在文件内增加一段 CODE REVIEW 注释，说明原逻辑下 no_cfg 不更新 latents、CFG 并行分支缺少 _cfg_combine 导致 NameError、串行 CFG 正确。
- **新增**：若干 `print(..., flush=True)` 用于推理过程排查（forward 开始、每步路径 no_cfg/cfg_parallel/cfg_serial、cfg_parallel 下 _cfg_combine 完成后、即将调用 step_from_to、forward 结束）。
  若不需要可后续删除或改为 `logger.debug`。

---

## 二、`python/sglang/multimodal_gen/runtime/pipelines_core/executors/parallel_executor.py`

### 1. CFG_PARALLEL 分支中的 broadcast 与 rank

- **修改**：
  - 使用 **CFG 组内的 rank** 判断谁持有 batch：`cfg_rank = rank`（`rank` 来自 `get_classifier_free_guidance_rank()`），`obj_list = [batch] if cfg_rank == 0 else []`。
  - 调用 `broadcast_pyobj` 时传入 **全局 rank**：`global_rank = get_world_group().rank`，参数为 `rank=global_rank`。
  - 广播源使用 CFG 组的 rank 0：`src=cfg_group.ranks[0]`，不再使用 `src=0`。
- **原因**：`broadcast_pyobj` 的 `rank` 参数应为进程在 `dist_group` 中的 rank；若 CFG 组是 world 的子集，用“全局 rank”才能和 `cfg_group.cpu_group` 正确对应。`src=cfg_group.ranks[0]` 明确指定 CFG 组内 0 号为源。

### 2. 接收 broadcast 后的 batch

- **修改**：仅当 `cfg_rank != 0` 时用广播结果覆盖 batch：`if cfg_rank != 0: batch = broadcasted_list[0]`。
- **原因**：与“仅 cfg_rank==0 提供 batch”的约定一致，避免 rank 0 误覆盖。

### 3. 依赖

- **修改**：从 `sglang.multimodal_gen.runtime.distributed` 增加导入 `get_world_group`，用于在 CFG_PARALLEL 分支中取 `global_rank`。

---

## 三、修改汇总表

| 文件 | 位置 | 修改内容 |
|------|------|----------|
| mova.py | MOVADenoisingStage.forward | CFG 并行分支内增加 _cfg_combine、guidance_rescale；scheduler.step_from_to 与 next timestep 解析提到 do_cfg 分支共用 |
| mova.py | MOVADenoisingStage.forward 开头 | 将 batch 张量迁到本进程设备（适配 CFG broadcast 后反序列化） |
| mova.py | _cfg_combine | all-reduce 前对 partial 调用 .contiguous() |
| mova.py | inference_single_step | device 改为 get_local_torch_device() |
| mova.py | 注释/print | 增加 CODE REVIEW 注释与若干推理过程 print |
| parallel_executor.py | _execute CFG_PARALLEL | 使用 cfg_rank 与 global_rank；broadcast_pyobj 使用 global_rank、src=cfg_group.ranks[0]；仅 cfg_rank!=0 时覆盖 batch |
| parallel_executor.py | 导入 | 增加 get_world_group |
