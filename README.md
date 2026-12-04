# 中文文本决策模型微调实验

给定一段材料、一个问题和若干候选项，输出一个选项及每项的概率。底座为 Qwen3-0.6B，训练 LoRA 和选定的决策头。一次前向中，批大小为 B 就编码 B 条序列，每条序列包含这道题的所有候选项。标签只用于计算损失。

## 第一次运行

在本机用 PowerShell 设置项目目录和解释器。已有两套处理好的数据及共享底座，无需安装新框架。其他机器需按 `requirements.txt` 准备环境，并修改 `model.base_path`。路径设为 `null` 时按模型编号和固定版本从 Hugging Face 加载。

```powershell
$p = "D:/Workspace/work/AIBox/Text/decision-peft"
$py = "D:/Workspace/conda_envs/unsloth/python.exe"
& $py -B "$p/infer.py" --set head.type=marker --text "把客厅的灯调亮" --question "这条请求属于哪种场景？" --options "智能家居" "交通出行" "知识问答"
```

默认头为 Pointer。首次体验单条推理建议选 Marker，直接使用底座已有的词表知识。Pointer 和 MLP 的打分层从随机权重开始。

## 微调前推理、训练、重载比较

下列命令可以连续执行。只需替换头类型和数据目录。各步骤在独立进程中运行，输出目录必须是新的。

```powershell
$head = "marker"          # marker、slot、pointer 或 mlp
$data = "data/choice"    # 默认 MASSIVE，改为 data/c3 即独立训练阅读理解
$run = "$p/runs/$head-$(Get-Date -Format yyyyMMdd-HHmmss)"
$common = @("--set","data.directory=$data","--set","runtime.device=cuda")
$dataset = if ($data -eq "data/c3") { "c3" } else { "massive" }
$test = "$p/$data/test.jsonl"
$batch = if ($dataset -eq "massive") { 16 } else { 4 }
$accum = [int](16 / $batch)
$init = @("--set","head.type=$head","--set","training.seed=42","--set","training.batch_size=$batch","--set","training.accumulation_steps=$accum")

& $py -B "$p/train.py" @common @init --set training.epochs=3 --output "$run/train"
& $py -B "$p/infer.py" @common --input $test --limit 400 --checkpoint "$run/train/initial" --check-order --output "$run/before"
& $py -B "$p/infer.py" @common --input $test --limit 400 --checkpoint "$run/train" --check-order --output "$run/after"
& $py -B "$p/decision.py" compare --before "$run/before/predictions.jsonl" --after "$run/after/predictions.jsonl" --output "$run/comparison"
```

训练前自动保存 `train/initial`，训练完成后在同一批测试样本上分别加载初始模型和最佳模型。若要在训练前立即看初始预测，用 `infer.py` 指定同样的头、参数和种子，不传检查点即可。

- `demo` 默认用 2000 条训练、400 条验证、400 条测试。可用 `--train-limit`、`--validation-limit` 和推理的 `--limit` 修改数量。
- 示例按配置中的数据种子从当前测试分区抽取同样的 400 题，用于前后对比。历史结果使用当时固化的测试样本，可从项目外的清理备份恢复。若需要完整分区，移除 `--input` 和所有数量上限，训练与推理均加 `--mode full`。
- `--checkpoint` 指向训练目录时读取 `best.json`，也可以直接指定某轮目录。训练时加载检查点会新建优化器和调度器。模型结构、模板和长度上限从检查点恢复，冲突的显式结构覆盖会报错。**数据目录由命令或当前配置指定**，比较前后应使用同一份数据。
- 自备训练和验证分别用 `--train-data`、`--validation-data`。自备推理文件用 `--input`，默认读取全部。命令 `decision.py` 的 `--config` 和 `--set` 要放在子命令前。

可选的温度校准只调整候选概率，默认关闭。首次训练要在验证分区中预留样本。用原数据目录和训练目录执行以下命令，脚本会排除训练或选模用过的 ID 和正文。用完整验证分区选模或历史权重继续微调时，脚本会拒绝自动校准。每次更换权重都需重新拟合，测试集仅用于评估。

```powershell
& $py -B "$p/calibration.py" @common --checkpoint "$run/train" --output "$run/temperature.json"
& $py -B "$p/infer.py" @common --checkpoint "$run/train" --calibration "$run/temperature.json" --input $test --output "$run/calibrated"
```

温度文件保存校准样本 ID 和检查点摘要。推理时省略 `--calibration` 即使用原始分数。评估新增平均最高概率 `mean_confidence` 和 10 个等宽区间的校准误差 `ece`。校准后应在独立样本上复查 NLL、Brier 和阈值下的错误比例。

## 数据

标准格式 v1 使用 UTF-8 JSONL，每行一道题。字段定义见 [schema.json](data/typed/schema.json)。JSON Schema 描述结构，跨字段、顺序与训练标签校验由 settings.py 执行。以下三个示例分别是无序单选、是非判断和有序评分。

```jsonl
{"id":"ticket-1","state":"订单重复扣款","questions":{"department":{"type":"choice","instructions":"交给哪个部门？","labels":["billing","shipping"],"criteria":{"billing":"扣款与退款","shipping":"物流与配送"}}},"targets":{"department":{"label":"billing"}},"meta":{"source":"example"}}
{"id":"ticket-2","state":"同一笔订单扣了两次","questions":{"duplicate":{"type":"noul","instructions":"是否重复扣款？","labels":["no","yes"],"criteria":{"no":"否","yes":"是"}}},"targets":{"duplicate":{"label":"yes"}}}
{"id":"ticket-3","state":"订单延迟一天","questions":{"urgency":{"type":"score","instructions":"紧急程度为几级？","labels":["0","1","2"],"criteria":{"0":"低","1":"中","2":"高"}}},"targets":{"urgency":{"label":"0"}}}
```

- `labels` 决定顺序，`criteria` 提供可见描述，`label` 指向候选键。模型输入只包含正文、指令、描述和位置标记。标签、ID、来源以及业务键本身不会追加到提示文本中。
- 仅 choice 可打乱顺序。noul 固定 no、yes，输出 p_yes。score 使用严格递增的整数字符串，允许非等距等级。输出最可能等级 predicted 和按实际数值加权的 expected_score。MAE、RMSE 按期望分计算，只汇总可比较的同一量表。默认三类均用候选内交叉熵，训练损失没有额外的等级距离惩罚。
- 训练和评估要求 targets。无标签推理省去整个 targets。输出包含 id、sample 和 answers，sample 保留原题用于复核。概率按候选键返回。暂不支持一行多题、结构化 state、软标签与多模态。旧版预测文件仍可参与比较。
- [三类数据](data/typed/manifest.json)分别来自本地 MASSIVE 中文、[LCQMC](https://aclanthology.org/C18-1166/) 和 [中文 STS-B](https://github.com/pluto-junzeng/CNSD)。后两者读取 [text2vec 汇编](https://github.com/shibing624/text2vec/releases/tag/1.1.2) 的既有分区，保留其中的二元和整数标签。评分描述由本项目编写。仅用于本地学习，分发前应分别核实来源许可。
- 每类固定 2000 / 400 / 400 条，种子 42。MASSIVE 在场景与片段两个任务内均衡抽样，句对按来源分区随机抽样，按规范化的无序句对去重。三类合并后洗牌。按 ID 和规范化正文检查分片独立性，不保证单句或语义近似文本不重复。
- 默认配置仍指向旧 MASSIVE 数据。以下命令使用现成的三类分片。重建数据时可运行 prepare_typed.py 并指定新的 --output，默认读取 data/choice，汇编 ZIP 经 SHA-256 验证后在内存中读取。

```powershell
& $py -B "$p/verify_typed.py" --output "$p/runs/typed-repeat"
& $py -B "$p/infer.py" --set runtime.device=cuda --checkpoint "$p/runs/typed-2000-b8/pointer/train" --input "$p/runs/typed-2000-b8/inputs.jsonl" --output "$p/runs/typed-predict"
```

旧格式仍可读取。单选 JSONL 每行一道题。`task` 用于抽样和分项评估，默认 `choice`。`id` 在文件内唯一。选项不可重复，标签必须与其中一个选项完全一致。无标签推理可以省略 `label`。以下是格式示例。

```jsonl
{"id":"1","task":"scenario","text":"改成暖光","question":"这条请求属于哪种场景？","options":["智能家居","娱乐播放","日程管理"],"label":"智能家居"}
{"id":"2","task":"span","text":"周五去昆明","question":"哪个片段表示地点？","options":["周五","昆明"],"label":"昆明"}
{"id":"3","task":"reading","text":"甲：几点出发？\n乙：六点到车站，提前半小时出发。","question":"他们几点出发？","options":["五点","五点半","六点"],"label":"五点半"}
```

| 目录 | 任务 | 训练 / 验证 / 测试 | 三个 JSONL 合计 |
|---|---|---|---:|
| `data/choice` | MASSIVE 简体中文，场景分类和片段选择各半 | 4000 / 600 / 1000 | 1,390,083 字节 |
| `data/c3` | C³-D 中文对话阅读理解，每题 3 或 4 项 | 4000 / 600 / 1000 | 2,439,312 字节 |

- [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) 由 Jack FitzGerald 等人发布，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目选取 zh-CN，重命名六个场景类别，并从官方字段标注派生片段题。片段题的候选已经给出，评估的是候选选择能力。每条话语最多生成一题。
- [C³](https://github.com/nlpdata/c3) 由 Kai Sun、Dian Yu、Dong Yu 和 Claire Cardie 发布，[仅限非商业研究](https://github.com/nlpdata/c3/blob/master/license.txt)。每篇对话随机保留一道有效题，过滤部分引用选项顺序的题目。该子集结果不能当作完整 C³ 榜单成绩。项目集成时只复用代码，不随平台分发 C³ 语料及相关实验产物。
- 两套数据分别保留官方分区，先按 ID 和规范化正文去重，优先保留测试、验证、训练分区。固定种子在各任务内随机抽样，再混排。任务配额尽量相同，类别与候选数的配额不固定。未排除所有语义近重复或原始标注错误。
- 来源、固定版本、文件摘要和实际构成见各目录的 `manifest.json`。旧 CIC 保留作资料，历史实验已移出项目。

已有分区可直接训练。需要重建时指定新的目录。MASSIVE 重建使用 PyArrow。离线可加 `--raw-dir`，提供 `train.parquet`、`validation.parquet`、`test.parquet` 或 C³ 官方的三个 `c3-d-*.json` 文件。

```powershell
& $py -B "$p/decision.py" --set data.directory=data/massive-new prepare --source massive
& $py -B "$p/decision.py" --set data.directory=data/c3-new prepare --source c3
```

## 可以调整的参数

`config.yaml` 列出默认值。命令行用 `--set 组.字段=值` 覆盖。输入采用统一的“材料 → 问题 → 带符号的候选 → 答案前缀”模板。一次只训练一种头，其他头的默认值不参与计算。

| head.type | 读取的特征 | 可调参数和训练起点 |
|---|---|---|
| marker | 最后一个输入位置的向量，与冻结词表中 A、B 等对应行做点积 | `head.symbols`、`marker.loss_scope`。默认仅对候选计算交叉熵，切为 `full_vocab` 则以答案 token 为目标计算全词表交叉熵。推理始终只对有效候选归一化。 |
| slot | 最后一个位置的向量，与可训练的槽位矩阵相乘 | `slot.num_slots`、`slot.init`、`slot.bias`。默认复制词表行、偏置置零，也可选 `random`。槽位对应位置，不能直接当业务标签。 |
| pointer | 最后一个位置的向量和各选项最后一个文本 token 的向量 | `pointer.projection_dim`、`pointer.bias`、`pointer.normalize`。分别投影为查询和键，点积后除以投影维度的平方根。 |
| mlp | 问题与选项各自的文本区间均值 | `mlp.hidden_dim`、`mlp.dropout`、`mlp.normalize`。拼接问题、选项和两者的逐元素乘积，用共享的两层网络打分。 |

- 默认符号表为 A–Z。Marker 要求每个符号对应一个独立普通 token，最多支持符号表长度。Slot 默认 16 个槽位，词表初始化要求有足够的符号。输入超过配置容量会报错。如果训练只见过前 6 个槽位，第 7 个起没有受过候选监督。
- Pointer、MLP 和随机初始化的 Slot 在字母表用完后继续用带括号的位置序号。样本协议最多 255 项，实际容量还受序列长度限制。Qwen 是因果底座，MLP 的问题表示看不到后续选项，较早的选项看不到较晚的选项。
- Pointer 和 MLP 默认启用无可训练参数的 LayerNorm。关闭 `normalize` 可复核原始向量的影响。词表读出目前要求输入和输出权重共享，已验证 Qwen2.5-0.5B 和 Qwen3-0.6B。
- LoRA 可调 `r`、`alpha`、`dropout` 和 `target_modules`。默认冻结底座、仅在 q_proj 和 v_proj 上加 LoRA。Marker 只有 LoRA 参数可训练，`training.head_learning_rate` 必须为空。其余三种头可设独立学习率。
- `training.metric_for_best_model` 默认取 `accuracy`，同分时选 Brier 更低的轮次。选 `nll` 或 `brier` 时，以损失更低为优，同分时看准确率。
- 训练参数包括学习率、批大小、累积步数、轮数、调度器、预热比例、权重衰减、梯度裁剪、早停、梯度检查点和选项洗牌。默认每批 4 条、每 4 批更新一次。选项换序后根据标签文本重新定位正确下标。
- `runtime.max_length` 默认 512，只截断材料尾部。如果题目和选项本身已占满预算就报错。本轮实际截断数量见实验结果表下方。

## 已完成的小规模验证

**标准三类数据混合微调** · [四头结果](runs/typed-2000-b8/summary.json) · [无标签示例](runs/typed-2000-b8/inputs.jsonl)

2026 年 12 月 4 日使用 RTX 4060 Laptop GPU、Qwen3-0.6B BF16 和 LoRA。每个头训练两轮，训练批 8、累积 2、评估批 16，6000 题每轮更新 375 次。验证集 NLL 最低的均为第 2 轮。下表按每类 400 道测试题比较初始与重载最佳模型。分数误差按期望分数计算，等级误差按最高概率的等级计算。

| 头 | 单选准确率 | 是非准确率 | 评分精确命中率 | 评分 MAE | 最终等级偏差 ≤1 分 |
|---|---|---|---|---|---|
| Marker | 70.00% → 95.25% | 59.00% → 84.25% | 15.00% → 51.50% | 1.310 → 0.619 | 92.25% |
| Slot | 70.00% → 95.25% | 59.00% → 84.75% | 15.00% → 51.25% | 1.310 → 0.617 | 92.50% |
| Pointer | 38.50% → 96.00% | 49.25% → 83.25% | 18.25% → 51.50% | 1.321 → 0.627 | 92.25% |
| MLP | 28.25% → 95.50% | 49.25% → 84.00% | 20.75% → 50.50% | 1.320 → 0.634 | 92.50% |

四组逐题结果重算通过，各组 16 条无标签推理与带标签预测的概率完全一致。按训练集评分中位数 3 恒定预测，测试 MAE 为 1.3225。训练批 16 的试跑因显存余量低主动停止，正式运行用批 8。新旧 MASSIVE 测试集重合 118 题，不能用两次分数差比较协议效果。

单独调整参数训练时使用完整三类分片，示例如下。

```powershell
& $py -B "$p/train.py" --set data.directory=data/typed --set head.type=pointer --set runtime.device=cuda --set training.metric_for_best_model=nll --mode full --output "$p/runs/typed-custom"
& $py -B "$p/infer.py" --set runtime.device=cuda --checkpoint "$p/runs/typed-custom" --input "$p/data/typed/test.jsonl" --output "$p/runs/typed-custom-test"
```

**历史单选实验**

2026 年 12 月 4 日在 RTX 4060 Laptop GPU 上运行。Qwen3-0.6B 底座 BF16，独立决策头 FP32。每组训练 2000 条、验证 400 条、测试 400 条。每组 3 轮，375 次优化器更新。MASSIVE 每批 16 条，C³-D 每批 4 条、累积 4 批。两套数据分别训练，同一数据集各头共用相同题目和顺序。仅验证集参与选模，先比较准确率，打平时取 Brier 较低的一轮。

三份官方分区不混用，随机种子 42。测试先排除上次实验的 128 道题，再抽 400 道。MASSIVE 每种任务分别为 1000 / 200 / 200 条。历史测试样本、权重、逐题结果和汇总已归档到项目外的清理备份。

| 数据 | 决策头 | 最佳轮次 | 测试准确率（前 → 后） | Brier（前 → 后） | 错转对 / 对转错 | 训练后逆序一致率 |
|---|---|---:|---|---|---|---|
| MASSIVE | marker | 3 | 70.25% → 98.75% | 0.3750 → 0.0194 | 115 / 1 | 99.00% |
| MASSIVE | slot | 1 | 70.25% → 97.00% | 0.3750 → 0.0443 | 112 / 5 | 97.00% |
| MASSIVE | pointer | 3 | 38.50% → 98.50% | 0.6756 → 0.0231 | 241 / 1 | 97.50% |
| MASSIVE | mlp | 3 | 29.00% → 98.25% | 0.6889 → 0.0246 | 278 / 1 | 98.00% |
| C³-D | marker | 1 | 63.75% → 75.50% | 0.5016 → 0.3442 | 70 / 23 | 81.00% |
| C³-D | slot | 2 | 63.75% → 76.00% | 0.5016 → 0.3325 | 70 / 21 | 83.00% |
| C³-D | pointer | 3 | 28.00% → 72.75% | 0.7364 → 0.3883 | 202 / 23 | 86.00% |
| C³-D | mlp | 3 | 21.25% → 73.00% | 0.7332 → 0.4113 | 230 / 23 | 86.00% |

MASSIVE 在训练、验证、测试中分别截断 0、0、0 条。测试均匀随机选择的期望准确率为 31.65%。 C³-D 在训练、验证、测试中分别截断 14、3、0 条。测试均匀随机选择的期望准确率为 26.96%。

本轮原样使用统一单选模板，无生成或思考步骤。Marker 和 Slot 起点使用词表知识，Pointer 和 MLP 的独立打分层随机初始化。对比上一版时，底座、样本量、测试题和更新步数都发生了变化，不能用前后两轮实验推断单个因素的贡献。

新格式兼容性和校准验证的明细随旧实验归档。校准实验每个头使用 C³-D 剩余 200 条验证题拟合，在排除前两次实验用题后剩余的 472 道题上评估。与上表的 400 题不同，准确率不宜直接比较。

## 看懂代码和结果

1. `settings.py` 校验配置和 JSONL，`prepare_data.py` 提供两套独立的数据转换。
2. `tasks/choice.py` 编码题目，记录问题及选项文本区间，调用底座提取特征。`tasks/heads.py` 把特征转换成每项的原始分数。混批时补齐的位置被屏蔽。
3. `train.py` 对原始分数计算交叉熵，按累积组内实际样本数缩放梯度。`run.json` 保存实际训练和验证样本 ID、设备及可训练参数量。检查点由 `decision.json`、`head.safetensors` 和标准 PEFT 适配器构成。Marker 的头文件只存符号编号。共享底座和分词器不重复保存，重载时校验底座编号、版本及分词器摘要。
4. `infer.py` 对每道题的有效选项做 Softmax。打开 `--check-order` 会额外执行一次逆序推理，只检查 choice，以候选键对齐结果，写入 `order.json`。
5. `evaluation.py` 输出准确率、Brier 和负对数似然。后两项越小越好。同一任务的固定类别及描述额外计算 Macro-F1。查看 `by_type`、 `by_task` 和 `by_option_count` 可分开分析任务与候选数。比较时核对样本、顺序和截断状态，汇总到 `comparison/summary.json`，逐题结果在 `comparison/samples.jsonl`。

新检查点采用 `choice-v2`，推理所需的配置与训练记录分开保存。完整运行配置仍在实验目录中。分享模型时只导出单轮检查点，另行提供相同版本的底座和 Fast 分词器。新建模型按原文编码 Qwen 的尖括号标记。读取或继续微调 `choice-v1` 时沿用旧编码，保证旧权重的输入语义一致。

打分原理可对照 [Intern-Decision](https://github.com/InternLM/Intern-Decision)、[train-jev](https://github.com/shibing624/train-jev)、[Pointer 参考实现](https://github.com/jaredpalmer/kev/blob/0588f85f17efe63b02b759afce26e2a40e5fad52/kev/model.py#L205) 和 [typed-decisions](https://github.com/mithril-lang/typed-decisions/blob/60143eb553f44982bdf0165ed23b7be018d8492b/src/typed_decisions/encoder.py)。项目使用自有的统一输入模板和检查点规范，不直接加载这些项目的成品权重。
