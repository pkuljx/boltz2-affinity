# script_boltz2 — Boltz-2 亲和力批量预测工具集

一套三个脚本,基于 [Boltz-2](https://github.com/jwohlwend/boltz) 的 affinity head,对**蛋白 × 小分子配体**做批量结合亲和力预测。三者共享同一套工程化体系(受体 MSA 复用、多 GPU 调度、断点续跑、直接汇总、结构自动命名),区别只在**蛋白侧怎么组织**。

全部在 conda `boltz2` 环境运行:

```bash
conda activate boltz2
```

```
script_boltz2/
├── general/batch_boltz.py          # 单蛋白 (可同源多聚体) × 多配体
├── matrix/
│   ├── batch_boltz_matrix.py       # 多蛋白 × 多配体 (笛卡尔积矩阵)
│   └── affinity_plot.py            # 矩阵结果 -> 热图
├── multi/batch_boltz_multi.py      # 异源多聚体复合物 × 多配体
├── README.md
└── 使用说明.html                    # 同内容的网页版
```

**怎么选脚本?**
- 只有**一个**靶点(单体或它的同源多聚体)→ `general`
- **多个独立**靶点想一次跑完、并做选择性对比 → `matrix`
- 多条**不同**链拼成**一个复合物**(异源多聚体),想在复合物上打分 → `multi`

---

## 目录
1. [输入文件格式](#输入文件格式)
2. [general 详解](#1-generalbatch_boltzpy--单蛋白--多配体)
3. [matrix 详解](#2-matrixbatch_boltz_matrixpy--多蛋白--多配体)
4. [multi 详解](#3-multibatch_boltz_multipy--异源多聚体复合物--多配体)
5. [三者差异对比](#三者差异对比)
6. [共用参数速查](#共用参数速查)
7. [输出结构与结果列](#输出结构与结果列)
8. [常用配方](#常用配方)
9. [离线节点 / MSA](#离线节点--msa)
10. [注意事项](#注意事项)

---

## 输入文件格式

**蛋白 FASTA**(`-r`)—— 标准 FASTA,`>` 后第一个空白前的字符串作为蛋白名(会出现在结果和结构文件名里)。
```fasta
>TNIK
FELVELVGNGTYGQVYKGRHVKTGQLAAIKVMDVTGDEE...
>TGFB
IARTIVLQESIGKGRFGEVWRGKWRGEEVAVKIFSSREE...
```
- `general`:只用**第一条**记录(多条会警告);同源多聚体靠 `-t N` 复制成 N 条链。
- `matrix`:每条记录是一个**独立**靶点。
- `multi`:每条记录是复合物的**一条链**;要同源二聚体就把同一序列写两个不同 header。

**配体 CSV**(`-l`)—— 必须有 `ID` 列 + SMILES 列(列名 `ligand` 或 `SMILES`,大小写不限)。其余列(如实验值)原样带入结果。
```csv
ID,SMILES,exp_IC50_nM
CMPD-001,O=C(N...)C3=CC=C(Cl)C=C3,12.5
CMPD-002,ClC(C=C1)=CC=C1C2=CC...,340
```

---

## 1. `general/batch_boltz.py` — 单蛋白 × 多配体

一个蛋白(可 `-t N` 指定为 N 聚体,N 条**同序列**链)对一批配体逐一算亲和力。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `-r, --receptor` | 必填 | 蛋白 FASTA(取第一条记录) |
| `-l, --ligand` | 必填 | 配体 CSV |
| `-o, --output` | 必填 | 输出根目录 |
| `-t, --oligomer` | `1` | 几聚体:同源蛋白链数(2=同源二聚体…) |
| `-restrain` | 无 | pocket 约束残基编号,空格或逗号分隔,如 `-restrain 154 97 90` |
| `-rc, --restrain-chains` | 所有蛋白链 | 约束加在哪些链上,如 `-rc A B` |
| `--gpu_id` | 自动探测 | GPU 编号列表 `0,1,2`(优先于 `--nGPU`) |
| `--nGPU` | — | GPU 数量,取 0..N-1 |
| `--workers-per-gpu` | `1` | 每卡并发任务数 |
| `--receptor-msa` | 无 | 指定 `.a3m` 文件,或 `empty` 单序列模式 |
| `--use-msa-server` | 关 | 每次现算 MSA(不推荐) |
| `--override` | 关 | 已有结果也重算 |
| `--extract-only` | 关 | 只重建汇总 CSV,不预测 |
| `--limit N` | `0` | 只跑前 N 个配体(测试) |
| `--no-kernels` | 关 | CUDA kernel 报错时加 |
| `--results` | `<out>/<配体表名>_results.csv` | 覆盖汇总路径 |

### 示例

```bash
# (a) 最简单:单体蛋白,自动用全部可见 GPU
python general/batch_boltz.py -r protein.fasta -l ligands.csv -o out

# (b) 同源二聚体 + 口袋约束(154/97 号残基,加在 A、B 两条链上),用 3 张卡
python general/batch_boltz.py -r protein.fasta -l ligands.csv -o out \
    -t 2 -restrain 154 97 -rc A B --gpu_id 0,1,2

# (c) 离线:用预计算好的 a3m;每卡跑 2 个任务
python general/batch_boltz.py -r protein.fasta -l ligands.csv -o out \
    --receptor-msa receptor.a3m --nGPU 2 --workers-per-gpu 2

# (d) 跑到一半中断后,重跑同一命令即可续跑(已完成的 [skip])
```

### 结果
`<out>/<配体表名>_results.csv`,列:配体原始列 + `affinity_pred_value` + `affinity_kcal_per_mol` + `confidence_score` + `structure_file`。结构在 `<out>/structures/<蛋白名>_<配体>_model_0.cif`。

---

## 2. `matrix/batch_boltz_matrix.py` — 多蛋白 × 多配体

FASTA 里每个蛋白 × CSV 里每个配体两两组合(M×N),各自是**独立的单蛋白 + 配体**。适合一组配体对多靶点做选择性/脱靶对比。

### 参数
与 general 相同的通用参数(GPU / MSA / override / extract-only / limit / results),不同点:

| 参数 | 默认 | 说明 |
|---|---|---|
| `-restrain` | 无 | **按蛋白**指定 pocket 约束,如 `--restrain TNIK:154,97 TGFB:88`;加在各蛋白的链 A 上;未列出的蛋白不加 |
| `--receptor-msa-dir` | 无 | 按蛋白名匹配的 MSA 目录(内含 `<蛋白名>.a3m`) |
| `--receptor-msa` | 无 | 仅接受 `empty`(所有蛋白单序列) |

> 无 `-t`(多聚体由 general/multi 负责);其余 `--gpu_id/--nGPU/--workers-per-gpu/--override/--extract-only/--limit/--results` 同 general。

### 示例

```bash
# (a) 2 蛋白 × N 配体,2 张卡
python matrix/batch_boltz_matrix.py -r proteins.fasta -l ligands.csv -o out --nGPU 2

# (b) 按蛋白分别加口袋约束
python matrix/batch_boltz_matrix.py -r proteins.fasta -l ligands.csv -o out \
    --gpu_id 0,1 --restrain TNIK:154,97 TGFB:88,90

# (c) 离线:每个蛋白用各自的 a3m(目录内 TNIK.a3m、TGFB.a3m)
python matrix/batch_boltz_matrix.py -r proteins.fasta -l ligands.csv -o out \
    --receptor-msa-dir msa/ --nGPU 2
```

### 出热图 —— `affinity_plot.py`

```bash
python matrix/affinity_plot.py -i out            # 或 -i out/<配体表名>_results.csv
python matrix/affinity_plot.py -i out -o figs/   # 指定图片输出目录
```
| 参数 | 默认 | 说明 |
|---|---|---|
| `-i, --input` | 必填 | 结果 CSV 文件,或包含它的文件夹(自动找 `*_results.csv`) |
| `-o, --output` | 与输入同目录 | 图片输出目录 |

生成蛋白(行)× 配体(列)的两张热图 + 对应透视 CSV:`affinity_kcal_per_mol_matrix.png/.csv`、`confidence_score_matrix.png/.csv`(缺失组合显示灰色)。

### 结果
`results.csv` 最前面多一列 `protein`;结构命名 `<蛋白名>_<配体>_model_0.cif`。

---

## 3. `multi/batch_boltz_multi.py` — 异源多聚体复合物 × 多配体

FASTA 里**每条记录 = 复合物的一条链**,折叠成一个异源多聚体复合物(链 A/B/C…)+ 1 个配体。每个配体对同一复合物各跑一次。

### 两类可选约束

| 约束 | 含义 | Boltz 类型 | 写法 |
|---|---|---|---|
| `--restrain` | 小分子 ↔ 蛋白残基(把配体拉到这些残基附近) | `pocket`(binder=配体) | `--restrain TNIK:154,97 TGFB:88` |
| `--constraint` | 多聚体之间的 PPI(两条链的残基对靠近) | `contact` | `--constraint TNIK:154-TGFB:88` |

- 距离阈值:`--restrain-dist`(默认 6.0 Å)、`--constraint-dist`(默认 6.0 Å)。
- 都**可选**;约束里引用的蛋白名必须在 FASTA 中,否则报错退出。

### 参数(在通用参数之外)

| 参数 | 默认 | 说明 |
|---|---|---|
| `--complex-name` | 蛋白名用 `-` 连接 | 复合物名,用于结构命名 |
| `-restrain` | 无 | 小分子↔蛋白 pocket 约束(按蛋白),`NAME:res,res` |
| `--restrain-dist` | `6.0` | restrain 距离阈值 Å |
| `-constraint` | 无 | PPI contact 约束,`NAME1:r1-NAME2:r2`(每对一个约束) |
| `--constraint-dist` | `6.0` | constraint 距离阈值 Å |
| `--receptor-msa-dir` | 无 | 按蛋白名匹配的 MSA 目录 |
| `--receptor-msa` | 无 | `empty` = 所有蛋白单序列 |

> GPU / override / extract-only / limit / results 同 general。

### 示例

```bash
# (a) 两条链的复合物 × N 配体,无约束
python multi/batch_boltz_multi.py -r protein_multi.fasta -l ligands.csv -o out --nGPU 2

# (b) 小分子口袋约束 + PPI 约束(PPI 阈值放宽到 8Å)
python multi/batch_boltz_multi.py -r protein_multi.fasta -l ligands.csv -o out \
    --nGPU 2 \
    --restrain TNIK:154,97 TGFB:88 \
    --constraint TNIK:154-TGFB:88 --constraint-dist 8

# (c) 自定义复合物名 + 离线按名匹配 MSA
python multi/batch_boltz_multi.py -r protein_multi.fasta -l ligands.csv -o out \
    --complex-name TNIK_TGFB --receptor-msa-dir msa/ --nGPU 2
```
> 想做同源二聚体:把同一序列用两个不同 header 写两遍(变成两条链)。

### 结果
`results.csv` 列同 general;结构命名 `<复合物名>_<配体>_model_0.cif`。

---

## 三者差异对比

| 维度 | general | matrix | multi |
|---|---|---|---|
| 蛋白组织 | 单蛋白(可同源多聚体) | 多蛋白**各自独立** | 多蛋白**组成一个复合物** |
| 蛋白 × 配体 | 1 蛋白 × N 配体 | M 蛋白 × N 配体(笛卡尔积) | 1 复合物 × N 配体 |
| 链构成 | `-t` 条同序列链 + 配体 | 单蛋白 A + 配体(每组合) | 各不同序列 A/B/C… + 配体 |
| 多聚体 | `-t N`(同源) | 不适用 | 每条 fasta 记录=一条链(异源) |
| 小分子↔蛋白约束 | `-restrain 154 97` + `-rc A B` | `--restrain NAME:res,res` | `--restrain NAME:res,res` |
| PPI 约束 | — | — | `--constraint N1:r1-N2:r2` |
| 距离阈值 | 默认 6 Å | 默认 6 Å | `--restrain-dist` / `--constraint-dist` |
| 手动 MSA | `--receptor-msa <a3m\|empty>` | `--receptor-msa-dir <dir>` / `empty` | `--receptor-msa-dir <dir>` / `empty` |
| 结构命名 | `<protein>_<ligand>_model_0.cif` | `<protein>_<ligand>_model_0.cif` | `<complex>_<ligand>_model_0.cif` |
| 汇总额外列 | — | 前置 `protein` 列 | — |
| 配套出图 | — | `affinity_plot.py` 热图 | — |

**约束都是偏置**(把目标拉近)而非硬锁;都可选。

---

## 共用参数速查

| 参数 | 说明 |
|---|---|
| `--gpu_id 0,1,2` / `--nGPU 3` | 指定 GPU 编号或数量;都不给自动探测全部 |
| `--workers-per-gpu N` | 每卡并发 N 个任务 |
| `--use-msa-server` | 每次现算 MSA(不推荐;默认按唯一序列预计算一次并复用) |
| `--receptor-msa` / `--receptor-msa-dir` | 手动提供 MSA;`empty`=单序列 |
| `--msa-server-url` | 自定义 MSA 服务器地址 |
| `--override` | 已有结果也重算 |
| `--extract-only` | 只从已有结果重建汇总 |
| `--limit N` | 只跑前 N 个配体(测试) |
| `--no-kernels` | CUDA kernel 报错时传给 boltz |
| `--results <path>` | 覆盖汇总 CSV 路径 |

首个任务会先单独跑一次**预热**(模型权重只下载一次),之后按并发槽 = GPU 数 × workers-per-gpu 铺开。

---

## 输出结构与结果列

```
<out>/
├── _receptor_msa/receptor_<hash>.a3m   # 受体 MSA(按序列哈希命名,复用)
├── yamls/<job>.yaml                    # 每个任务的输入 YAML
├── <job>/boltz.log                     # 每个任务的 boltz 日志
├── boltz_raw/boltz_results_<job>/...   # boltz 原始输出
├── structures/…_model_0.cif            # 收集并更名的最优结构
└── <配体表名>_results.csv               # 汇总
```

汇总列:`affinity_pred_value`、`affinity_kcal_per_mol`(= `1.364*(6-affinity_pred_value)`)、`confidence_score`、`structure_file`;matrix 另在最前面带 `protein` 列,配体 CSV 的额外列原样带入。

> `affinity_pred_value` 越小 → `affinity_kcal_per_mol` 越大(结合越强);`confidence_score` 越高越可信。

---

## 常用配方

```bash
# 先小规模试跑(只跑 2 个配体)确认能跑通
python general/batch_boltz.py -r r.fasta -l l.csv -o out --limit 2 --receptor-msa empty

# 多卡 + 每卡多槽,吃满 GPU
python matrix/batch_boltz_matrix.py -r r.fasta -l l.csv -o out --gpu_id 0,1,2,3 --workers-per-gpu 2

# 中断后续跑:重跑同一命令,已完成的自动 [skip]
python multi/batch_boltz_multi.py -r r.fasta -l l.csv -o out --nGPU 2

# 只重建汇总表 / 重新收集结构(不重算)
python multi/batch_boltz_multi.py -r r.fasta -l l.csv -o out --extract-only

# 强制全部重算
python general/batch_boltz.py -r r.fasta -l l.csv -o out --override
```

---

## 离线节点 / MSA

若计算节点无外网,ColabFold MSA 服务器不可达,默认的 MSA 预计算会失败。可选:
- `--receptor-msa empty` 单序列跑(功能可用,**精度较低**,适合快速验证);
- 在有网机器上生成 `.a3m` 后拷回:
  - general:`--receptor-msa receptor.a3m`
  - matrix / multi:`--receptor-msa-dir 目录/`(文件命名 `<蛋白名>.a3m`)
- 或把整个 `_receptor_msa/` 目录拷到 `<out>` 下,按序列哈希自动命中缓存。

---

## 注意事项

- **残基编号是序列位置**(第 N 个氨基酸,从 1 起),不是 PDB 作者编号 —— FASTA 输入时需自己对齐,且不要越界。
- 约束是**偏置**而非硬锁;affinity 值按**相对排序**解读,不是标定的 IC50/Kd。
- 配体 CSV 必须含 `ID` + SMILES 列;`ID` 会用作 boltz 输出目录名和结构文件名,请用文件名安全的字符。
- 断点续跑安全:重跑同一命令,已完成的会 `[skip]`。
