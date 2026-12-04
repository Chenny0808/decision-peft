# 中文文本单选决策模型微调实验

给定一段材料、一个问题和若干候选项，输出一个选项及每项的概率。底座为 Qwen3-0.6B，训练 LoRA 和选定的决策头。一次前向中，批大小为 B 就编码 B 条序列，每条序列包含这道题的所有候选项。标签只用于计算损失。

## 第一次运行

进入项目根目录，在已配置的 Python 环境中按 `requirements.txt` 安装依赖。如需使用本地底座，在 `config.yaml` 设置 `model.base_path`。该值为 `null` 时按固定版本从 Hugging Face 加载。

```powershell
$p = (Get-Location).Path
$py = "python"
& $py -B "$p/infer.py" --set head.type=marker --text "把客厅的灯调亮" --question "这条请求属于哪种场景？" --options "智能家居" "交通出行" "知识问答"
```

默认头为 Pointer。首次体验单条推理建议选 Marker，直接使用底座已有的词表知识。Pointer 和 MLP 的打分层从随机权重开始。

## 微调前推理、训练、重载比较

先按下方「数据」部分生成所用数据，再运行训练和评估。可以修改头类型和数据目录。各步骤在独立进程中运行，输出目录必须是新的。

```powershell
$head = "marker"          # marker、slot、pointer 或 mlp
$data = "data/choice"    # 默认 MASSIVE，改为 data/c3 即独立训练阅读理解
$run = "$p/runs/$head-$(Get-Date -Format yyyyMMdd-HHmmss)"
$common = @("--set","data.directory=$data","--set","runtime.device=cuda")
$dataset = if ($data -eq "data/c3") { "c3" } else { "massive" }
$batch = if ($dataset -eq "massive") { 16 } else { 4 }
$accum = [int](16 / $batch)
$init = @("--set","head.type=$head","--set","training.seed=42","--set","training.batch_size=$batch","--set","training.accumulation_steps=$accum")

& $py -B "$p/train.py" @common @init --set training.epochs=3 --output "$run/train"
& $py -B "$p/infer.py" @common --checkpoint "$run/train/initial" --check-order --output "$run/before"
& $py -B "$p/infer.py" @common --checkpoint "$run/train" --check-order --output "$run/after"
& $py -B "$p/decision.py" compare --before "$run/before/predictions.jsonl" --after "$run/after/predictions.jsonl" --output "$run/comparison"
```

训练前自动保存 `train/initial`，训练完成后在同一批测试样本上分别加载初始模型和最佳模型。若要在训练前立即看初始预测，用 `infer.py` 指定同样的头、参数和种子，不传检查点即可。

- `demo` 默认用 2000 条训练、400 条验证、400 条测试。可用 `--train-limit`、`--validation-limit` 和推理的 `--limit` 修改数量。
- 推理命令按固定种子从生成的 `test.jsonl` 抽样。两次推理使用同一批样本。若已有固定测试文件，可在两条命令中都加入 `--input`。如需完整分区，移除数量上限并加 `--mode full`。
- `--checkpoint` 指向训练目录时读取 `best.json`，也可以直接指定某轮目录。训练时加载检查点会新建优化器和调度器。模型结构、模板和长度上限从检查点恢复，冲突的显式结构覆盖会报错。**数据目录由命令或当前配置指定**，比较前后应使用同一份数据。
- 自备训练和验证分别用 `--train-data`、`--validation-data`。自备推理文件用 `--input`，默认读取全部。命令 `decision.py` 的 `--config` 和 `--set` 要放在子命令前。

## 数据

单选 JSONL 每行一道题。`task` 用于抽样和分项评估，默认 `choice`。`id` 在文件内唯一。选项不可重复，标签必须与其中一个选项完全一致。无标签推理可以省略 `label`。以下是格式示例。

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
- 来源、固定版本、文件摘要和实际构成见准备数据后生成的 `manifest.json`。

首次训练前需生成分区。MASSIVE 重建使用 PyArrow。离线可加 `--raw-dir`，提供 `train.parquet`、`validation.parquet`、`test.parquet` 或 C³ 官方的三个 `c3-d-*.json` 文件。

```powershell
& $py -B "$p/decision.py" --set data.directory=data/choice prepare --source massive
& $py -B "$p/decision.py" --set data.directory=data/c3 prepare --source c3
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
- 训练参数包括学习率、批大小、累积步数、轮数、调度器、预热比例、权重衰减、梯度裁剪、早停、梯度检查点和选项洗牌。默认每批 4 条、每 4 批更新一次。选项换序后根据标签文本重新定位正确下标。
- `runtime.max_length` 默认 512，只截断材料尾部。如果题目和选项本身已占满预算就报错。本轮实际截断数量见实验结果表下方。

## 已完成的小规模验证

2026 年 12 月 4 日在 RTX 4060 Laptop GPU 上运行。Qwen3-0.6B 底座 BF16，独立决策头 FP32。每组训练 2000 条、验证 400 条、测试 400 条。每组 3 轮，375 次优化器更新。MASSIVE 每批 16 条，C³-D 每批 4 条、累积 4 批。两套数据分别训练，同一数据集各头共用相同题目和顺序。仅验证集参与选模，先比较准确率，打平时取 Brier 较低的一轮。

三份官方分区不混用，随机种子 42。测试先排除上次实验的 128 道题，再抽 400 道。MASSIVE 每种任务分别为 1000 / 200 / 200 条。下表为历史实验的汇总。固定测试样本、训练输出和权重均保留在本地。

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

## 看懂代码和结果

1. `settings.py` 校验配置和 JSONL，`prepare_data.py` 提供两套独立的数据转换。
2. `tasks/choice.py` 编码题目，记录问题及选项文本区间，调用底座提取特征。`tasks/heads.py` 把特征转换成每项的原始分数。混批时补齐的位置被屏蔽。
3. `train.py` 对原始分数计算交叉熵，按累积组内实际样本数缩放梯度。`run.json` 保存实际训练和验证样本 ID、设备及可训练参数量。检查点由 `decision.json`、`head.safetensors` 和标准 PEFT 适配器构成。Marker 的头文件只存符号编号。共享底座和分词器不重复保存，重载时校验底座编号、版本及分词器摘要。
4. `infer.py` 对每道题的有效选项做 Softmax。打开 `--check-order` 会额外执行一次逆序推理，以选项文本对齐结果，写入 `order.json`。
5. `evaluation.py` 输出准确率、Brier 和负对数似然。后两项越小越好。固定标签集合额外计算 Macro-F1。查看 `by_task` 和 `by_option_count` 可分开分析任务与候选数。比较时核对样本、顺序和截断状态，汇总到 `comparison/summary.json`，逐题结果在 `comparison/samples.jsonl`。

打分原理可对照 [Intern-Decision](https://github.com/InternLM/Intern-Decision)、[train-jev](https://github.com/shibing624/train-jev)、[Pointer 参考实现](https://github.com/jaredpalmer/kev/blob/0588f85f17efe63b02b759afce26e2a40e5fad52/kev/model.py#L205) 和 [typed-decisions](https://github.com/mithril-lang/typed-decisions/blob/60143eb553f44982bdf0165ed23b7be018d8492b/src/typed_decisions/encoder.py)。项目使用自有的统一输入模板和检查点规范，不直接加载这些项目的成品权重。
