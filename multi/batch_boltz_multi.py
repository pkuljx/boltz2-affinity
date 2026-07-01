#!/usr/bin/env python
"""异源多聚体复合物 × 多配体 的 Boltz-2 亲和力批量预测 (工程化版)。

与 general(单蛋白/同源多聚体)、matrix(多蛋白各自独立) 的区别:
本脚本把 protein_multi.fasta 里的**每一条记录当作复合物的一条链**,一次性折叠成
一个异源多聚体复合物 (链 A/B/C...),再加 1 个小分子配体 (下一条链) 做 affinity。
CSV 里的每个配体都对同一个复合物各跑一次。

两类可选约束 (都不是必须的):
  1. --restrain  小分子 ↔ 蛋白残基 (pocket 约束, binder=配体):
       --restrain TNIK:154,97 TGFB:88   把配体拉到这些蛋白残基附近。
  2. --constraint  多聚体之间的 PPI (contact 约束, 两条蛋白链的残基对):
       --constraint TNIK:154-TGFB:88    约束两条链的这两个残基相互靠近。
两者的距离阈值分别用 --restrain-dist / --constraint-dist 指定 (默认 6.0 Å)。

其余工程化特性与 general/matrix 一致:
  - 受体 MSA 按唯一序列各算一次并复用 (--receptor-msa-dir 按蛋白名复用离线a3m,
    --receptor-msa empty 单序列, --use-msa-server 每次现算)。
  - GPU: --gpu_id 0,1,2 或 --nGPU 3; --workers-per-gpu 每卡并发。
  - 预测完直接提取汇总到 <out>/<配体表名>_results.csv,
    affinity_kcal_per_mol = 1.364*(6-affinity_pred_value)。
  - 断点续跑 (--override 重算, --extract-only 仅重建汇总)。
  - 最优结构复制为 <复合物名>_<配体>_model_0.cif。

在 boltz2 conda 环境中运行:
    conda activate boltz2
    python batch_boltz_multi.py -r protein_multi.fasta -l ligands.csv -o out --nGPU 2
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

CHAIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEFAULT_SERVER = "https://api.colabfold.com"


# --------------------------------------------------------------------------- #
# YAML: 让链 id 列表 / contact 对内联渲染成 [A, 154]
# --------------------------------------------------------------------------- #
class _FlowList(list):
    """YAML 中以 [a, b, c] 形式内联渲染的列表。"""


def _flow_list_rep(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


yaml.SafeDumper.add_representer(_FlowList, _flow_list_rep)


# --------------------------------------------------------------------------- #
# 输入解析
# --------------------------------------------------------------------------- #
def parse_fasta(fasta_path):
    """解析FASTA,返回有序 {蛋白名: 序列} (支持多行序列; 名字取 '>' 后首个空白前)。
    保留记录顺序 —— 决定复合物的链顺序 (第一条=A, 第二条=B, ...)。
    要做同源二聚体, 把同一序列用两个不同的 header 写两遍即可。"""
    proteins = {}
    current_name = None
    current_seq = []
    try:
        with open(fasta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_name is not None:
                        proteins[current_name] = "".join(current_seq)
                    current_name = line[1:].split()[0] if len(line) > 1 else "protein"
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_name is not None:
                proteins[current_name] = "".join(current_seq)
    except FileNotFoundError:
        print(f"错误: 找不到FASTA文件 {fasta_path}")
        return {}
    except Exception as e:
        print(f"读取FASTA文件时出错: {e}")
        return {}
    return proteins


def read_ligands(csv_path):
    """读取配体CSV。ID 列固定为 'ID', SMILES 列名为 'ligand'/'SMILES' (均不区分大小写)。
    额外列原样保留。返回 (rows, id_col, smiles_col) 或 (None, None, None)。"""
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"错误: 找不到配体CSV文件 {csv_path}")
        return None, None, None
    except Exception as e:
        print(f"读取配体CSV文件时出错: {e}")
        return None, None, None

    id_col = next((c for c in df.columns if str(c).strip().lower() == "id"), None)
    smiles_col = next(
        (c for c in df.columns if str(c).strip().lower() in ("ligand", "smiles")), None
    )
    if id_col is None or smiles_col is None:
        print("错误: 配体CSV文件中缺少 'ID' 列或 SMILES 列('ligand'/'SMILES')")
        print(f"当前列名: {list(df.columns)}")
        return None, None, None

    rows = []
    for index, row in df.iterrows():
        ligand_id = str(row[id_col]).strip()
        smiles = str(row[smiles_col]).strip()
        if pd.isna(row[id_col]) or pd.isna(row[smiles_col]) or ligand_id == "" or smiles == "":
            print(f"跳过第{index + 1}行: ID或SMILES为空")
            continue
        rows.append(row.to_dict())
    return rows, id_col, smiles_col


def parse_restrain_map(restrain_args):
    """解析小分子↔蛋白的 pocket 约束: 'TNIK:154,97 TGFB:88' ->
    {'TNIK': [154, 97], 'TGFB': [88]}。缺少 '蛋白名:' 前缀的项会被跳过。"""
    if not restrain_args:
        return {}
    m = {}
    for token in restrain_args:
        token = str(token).strip()
        if not token:
            continue
        if ":" not in token:
            print(f"警告: --restrain 项 '{token}' 缺少 '蛋白名:' 前缀,已跳过")
            continue
        name, rest = token.split(":", 1)
        name = name.strip()
        residues = []
        for part in rest.replace(",", " ").split():
            try:
                residues.append(int(part))
            except ValueError:
                print(f"警告: 跳过无法解析的残基编号 '{part}'")
        if name and residues:
            m.setdefault(name, []).extend(residues)
    return m


def _parse_side(s):
    """'TNIK:154' -> ('TNIK', 154);解析失败返回 None。"""
    s = s.strip()
    if ":" not in s:
        return None
    name, resid = s.split(":", 1)
    name = name.strip()
    try:
        resid = int(resid.strip())
    except ValueError:
        return None
    return (name, resid) if name else None


def parse_constraint_pairs(constraint_args):
    """解析 PPI 的 contact 约束: 'TNIK:154-TGFB:88' -> [(('TNIK',154), ('TGFB',88))]。
    每项格式 蛋白1:残基-蛋白2:残基 (蛋白名内不能含 '-' 或 ':')。"""
    if not constraint_args:
        return []
    pairs = []
    for token in constraint_args:
        token = str(token).strip()
        if not token:
            continue
        if "-" not in token:
            print(f"警告: --constraint 项 '{token}' 格式应为 蛋白1:残基-蛋白2:残基,已跳过")
            continue
        left, right = token.split("-", 1)
        a, b = _parse_side(left), _parse_side(right)
        if a is None or b is None:
            print(f"警告: --constraint 项 '{token}' 解析失败,已跳过")
            continue
        pairs.append((a, b))
    return pairs


# --------------------------------------------------------------------------- #
# 受体 MSA: 每条唯一序列只算一次并复用
# --------------------------------------------------------------------------- #
def precompute_receptor_msa(unique_seqs, out_root: Path, server_url: str):
    """对每条唯一蛋白序列用 MMseqs2 服务器算一次 MSA,按 SHA1 缓存为 .a3m。
    返回 {sequence: a3m_path}。"""
    from boltz.data.msa.mmseqs2 import run_mmseqs2

    msa_dir = out_root / "_receptor_msa"
    msa_dir.mkdir(parents=True, exist_ok=True)

    seq_to_path = {}
    todo = []
    for s in sorted(set(unique_seqs)):
        h = hashlib.sha1(s.encode()).hexdigest()[:12]
        p = msa_dir / f"receptor_{h}.a3m"
        seq_to_path[s] = p
        if not p.exists() or p.stat().st_size == 0:
            todo.append(s)

    if todo:
        print(f"[msa] 通过 {server_url} 为 {len(todo)} 条唯一蛋白序列计算 MSA ...", flush=True)
        a3ms = run_mmseqs2(
            todo, prefix=str(msa_dir / "tmp"), use_env=True, use_pairing=False,
            host_url=server_url,
        )
        for s, a3m in zip(todo, a3ms):
            seq_to_path[s].write_text(a3m)
            print(f"[msa]   写入 {seq_to_path[s].name} ({a3m.count('>')} 条序列)", flush=True)
    else:
        print("[msa] 受体 MSA 已缓存,直接复用。", flush=True)
    return seq_to_path


# --------------------------------------------------------------------------- #
# 复合物 YAML
# --------------------------------------------------------------------------- #
def build_yaml_dict(proteins, chain_of, ligand_chain, smiles, seq_to_msa,
                    restrain_map, constraint_pairs, restrain_dist, constraint_dist,
                    version=1):
    """构建异源多聚体复合物 + 单配体的 Boltz YAML dict。

    proteins:        有序 {蛋白名: 序列}
    chain_of:        {蛋白名: 链字母}
    ligand_chain:    配体链字母 (affinity binder)
    seq_to_msa:      {序列: msa值} 或 None(用 --use_msa_server)
    restrain_map:    {蛋白名: [残基]} -> pocket 约束 (小分子↔蛋白)
    constraint_pairs:[((n1,r1),(n2,r2)), ...] -> contact 约束 (PPI)
    """
    sequences = []
    for name, seq in proteins.items():
        prot = {"id": chain_of[name], "sequence": seq}
        if seq_to_msa is not None:
            prot["msa"] = str(seq_to_msa[seq])
        sequences.append({"protein": prot})
    sequences.append({"ligand": {"id": ligand_chain, "smiles": smiles}})

    doc = {
        "version": version,
        "sequences": sequences,
        "properties": [{"affinity": {"binder": ligand_chain}}],
    }

    constraints = []
    # 维度 2: 小分子 ↔ 蛋白残基 (pocket, binder = 配体)
    if restrain_map:
        contacts = _FlowList(
            _FlowList([chain_of[name], res])
            for name in restrain_map for res in restrain_map[name]
        )
        pocket = {"binder": ligand_chain, "contacts": contacts}
        if restrain_dist is not None:
            pocket["max_distance"] = restrain_dist
        constraints.append({"pocket": pocket})
    # 维度 1: 多聚体之间的 PPI (contact, 两条蛋白链的残基对)
    for (n1, r1), (n2, r2) in constraint_pairs:
        c = {"token1": _FlowList([chain_of[n1], r1]),
             "token2": _FlowList([chain_of[n2], r2])}
        if constraint_dist is not None:
            c["max_distance"] = constraint_dist
        constraints.append({"contact": c})

    if constraints:
        doc["constraints"] = constraints
    return doc


# --------------------------------------------------------------------------- #
# 结果发现 / 提取
# --------------------------------------------------------------------------- #
def find_prediction_dir(job_name, results_root):
    for sub in ("predictions", "prediction"):
        expected = Path(results_root) / f"boltz_results_{job_name}" / sub / job_name
        if expected.exists():
            return expected
    patterns = [
        f"boltz_results_{job_name}/predictions/{job_name}",
        f"boltz_results_{job_name}/prediction/{job_name}",
        f"boltz_results_{job_name}/predictions/*",
        f"boltz_results_{job_name}/prediction/*",
    ]
    for pattern in patterns:
        matches = glob.glob(os.path.join(str(results_root), pattern))
        if matches:
            return Path(matches[0])
    return None


def extract_affinity(pred_dir, job_name):
    if pred_dir is None:
        return None
    aj = pred_dir / f"affinity_{job_name}.json"
    if not aj.exists():
        return None
    try:
        with open(aj, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "affinity_pred_value" in data:
            return data["affinity_pred_value"]
        for v in data.values():
            if isinstance(v, dict) and "affinity_pred_value" in v:
                return v["affinity_pred_value"]
    except Exception:
        pass
    return None


def extract_confidence(pred_dir, job_name):
    if pred_dir is None or not pred_dir.exists():
        return None
    candidates = sorted(pred_dir.glob(f"confidence_{job_name}_model_*.json"))
    if not candidates:
        candidates = sorted(pred_dir.glob("confidence_*.json"))
    if not candidates:
        return None
    best = next((c for c in candidates if "model_0" in c.name), candidates[0])
    try:
        with open(best, "r", encoding="utf-8") as f:
            return json.load(f).get("confidence_score")
    except Exception:
        return None


def affinity_to_kcal(value):
    """boltz affinity_pred_value -> 结合能 (kcal/mol): y = 1.364 * (6 - x)。"""
    if value is None:
        return None
    try:
        return 1.364 * (6 - float(value))
    except (TypeError, ValueError):
        return None


def collect_structure(pred_dir, job_name, structure_dir, out_name):
    if pred_dir is None or not pred_dir.exists():
        return None, "  未找到预测结果文件夹"
    cif_files = sorted(pred_dir.glob("*.cif"))
    if not cif_files:
        return None, f"  未找到CIF文件在: {pred_dir}"
    best = next((c for c in cif_files if "model_0" in c.name), cif_files[0])
    target = structure_dir / out_name
    try:
        shutil.copy2(best, target)
        return target.name, f"  ✓ 结构已保存: {target.name}  (源: {best.name})"
    except Exception as e:
        return None, f"  ✗ 复制结构文件失败: {e}"


def is_done(results_root, job_name):
    return extract_affinity(find_prediction_dir(job_name, results_root), job_name) is not None


# --------------------------------------------------------------------------- #
# 运行 boltz
# --------------------------------------------------------------------------- #
def build_cmd(yaml_path, results_root, args, use_server):
    cmd = [
        "boltz", "predict", str(yaml_path),
        "--out_dir", str(results_root),
        "--accelerator", "gpu", "--devices", "1",
        "--output_format", "mmcif",
    ]
    if args.no_kernels:
        cmd.append("--no_kernels")
    if args.override:
        cmd.append("--override")
    if use_server:
        cmd += ["--use_msa_server", "--msa_server_url", args.msa_server_url]
    return cmd


def run_single_job(job, args, ctx, gpu_q, log_lock):
    job_name = job["job_name"]
    results_root = ctx["results_root"]
    structure_dir = ctx["structure_dir"]

    record = dict(job["base_record"])
    record["affinity_pred_value"] = None
    record["affinity_kcal_per_mol"] = None
    record["confidence_score"] = None
    record["structure_file"] = None

    logs = []
    with open(job["yaml_path"], "w", encoding="utf-8") as f:
        yaml.safe_dump(job["yaml_doc"], f, sort_keys=False, default_flow_style=False,
                       allow_unicode=True)

    already = is_done(results_root, job_name)
    if already and not args.override:
        logs.append(f"[skip] {job_name}: 已有 affinity 预测")
    else:
        gpu = gpu_q.get()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd = build_cmd(job["yaml_path"], results_root, args, ctx["use_server"])
            log_path = job["id_dir"] / "boltz.log"
            with log_lock:
                print(f"[run ] {job_name} on GPU {gpu}", flush=True)
            with open(log_path, "w") as logf:
                proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        finally:
            gpu_q.put(gpu)
        if proc.returncode != 0:
            logs.append(f"[FAIL] {job_name}: boltz 退出码 {proc.returncode} (见 {log_path})")
            return record, "fail", logs

    pred_dir = find_prediction_dir(job_name, results_root)
    aff = extract_affinity(pred_dir, job_name)
    if aff is None:
        logs.append(f"  警告: 未能提取 {job_name} 的 affinity")
        return record, "fail", logs
    record["affinity_pred_value"] = aff
    record["affinity_kcal_per_mol"] = affinity_to_kcal(aff)
    record["confidence_score"] = extract_confidence(pred_dir, job_name)
    sname, slog = collect_structure(
        pred_dir, job_name, structure_dir,
        f"{ctx['complex_name']}_{job['ligand_id']}_model_0.cif")
    record["structure_file"] = sname
    logs.append(f"  ✓ {job_name}: affinity={aff:.4f} -> {record['affinity_kcal_per_mol']:.3f} kcal/mol")
    logs.append(slog)
    return record, ("skip" if (already and not args.override) else "done"), logs


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_multi(args):
    proteins = parse_fasta(args.receptor)
    if not proteins:
        print("未解析到任何蛋白序列,程序退出")
        return False
    names = list(proteins)
    if len(names) + 1 > len(CHAIN_LETTERS):
        print(f"错误: 复合物链数过多, 蛋白+配体最多 {len(CHAIN_LETTERS)} 条")
        return False
    chain_of = {name: CHAIN_LETTERS[i] for i, name in enumerate(names)}
    ligand_chain = CHAIN_LETTERS[len(names)]
    complex_name = args.complex_name if args.complex_name else "-".join(names)
    print(f"复合物: {len(names)} 条蛋白链 -> "
          f"{', '.join(f'{n}={chain_of[n]}' for n in names)}; 配体链 {ligand_chain}")
    print(f"复合物命名: {complex_name}")

    rows, id_col, smiles_col = read_ligands(args.ligand)
    if not rows:
        print("未读取到任何配体,程序退出")
        return False
    print(f"配体: {len(rows)} 个 (名字列='{id_col}', SMILES列='{smiles_col}')")
    if args.limit:
        rows = rows[: args.limit]
        print(f"[info] --limit: 仅处理前 {len(rows)} 个配体")

    # ---- 解析两类约束 (可选) ----
    restrain_map = parse_restrain_map(args.restrain)
    constraint_pairs = parse_constraint_pairs(args.constraint)
    unknown = ([n for n in restrain_map if n not in proteins]
               + [n for pair in constraint_pairs for (n, _) in pair if n not in proteins])
    if unknown:
        print(f"错误: 约束里引用的蛋白名不在FASTA中: {sorted(set(unknown))}; "
              f"FASTA蛋白: {names}")
        return False
    for name, res in restrain_map.items():
        print(f"[restrain] 配体 ↔ {name}(链{chain_of[name]}) 残基 {res}  (≤{args.restrain_dist}Å)")
    for (n1, r1), (n2, r2) in constraint_pairs:
        print(f"[constraint/PPI] {n1}(链{chain_of[n1]}):{r1} ↔ {n2}(链{chain_of[n2]}):{r2}  "
              f"(≤{args.constraint_dist}Å)")

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    yaml_dir = out_root / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    structure_dir = out_root / "structures"
    structure_dir.mkdir(exist_ok=True)
    results_root = out_root / "boltz_raw"
    results_root.mkdir(exist_ok=True)
    results_csv = (Path(args.results) if args.results
                   else out_root / f"{Path(args.ligand).stem}_results.csv")

    # ---- MSA 策略 ----
    seq_to_msa, use_server = resolve_msa(args, proteins, out_root)

    # ---- 构建任务 (同一复合物 × 每个配体) ----
    tail_cols = ["affinity_pred_value", "affinity_kcal_per_mol",
                 "confidence_score", "structure_file"]
    jobs = []
    for row in rows:
        ligand_id = str(row[id_col]).strip()
        id_dir = out_root / ligand_id
        id_dir.mkdir(exist_ok=True)
        doc = build_yaml_dict(
            proteins, chain_of, ligand_chain, str(row[smiles_col]).strip(), seq_to_msa,
            restrain_map, constraint_pairs, args.restrain_dist, args.constraint_dist,
        )
        jobs.append({
            "job_name": ligand_id,
            "ligand_id": ligand_id,
            "yaml_path": yaml_dir / f"{ligand_id}.yaml",
            "id_dir": id_dir,
            "yaml_doc": doc,
            "base_record": dict(row),
        })

    ctx = {"results_root": results_root, "structure_dir": structure_dir,
           "use_server": use_server, "complex_name": complex_name}

    print_config(args, complex_name, restrain_map, constraint_pairs, seq_to_msa,
                 results_csv, jobs[0])

    if args.extract_only:
        return extract_only(jobs, ctx, results_csv, tail_cols)

    # ---- GPU 调度 ----
    gpu_ids = resolve_gpus(args)
    slots = []
    for g in gpu_ids:
        slots.extend([g] * max(1, args.workers_per_gpu))
    gpu_q = queue.Queue()
    for s in slots:
        gpu_q.put(s)
    log_lock = threading.Lock()
    print(f"[info] GPU {gpu_ids} × {args.workers_per_gpu} = {len(slots)} 个并发槽\n")

    # ---- 热身: 第一个任务单独跑,确保模型权重只下载一次 ----
    pending = list(jobs)
    counts = {"done": 0, "skip": 0, "fail": 0}
    records = {}
    if pending and not (is_done(results_root, pending[0]["job_name"]) and not args.override):
        print("[info] 先单独跑第一个配体以预热 / 下载模型 ...", flush=True)
        rec, status, logs = run_single_job(pending[0], args, ctx, gpu_q, log_lock)
        records[pending[0]["job_name"]] = rec
        counts[status] = counts.get(status, 0) + 1
        for line in logs:
            print(line)
        pending = pending[1:]

    total = len(jobs)
    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        futs = {ex.submit(run_single_job, j, args, ctx, gpu_q, log_lock): j for j in pending}
        for fut in as_completed(futs):
            j = futs[fut]
            rec, status, logs = fut.result()
            records[j["job_name"]] = rec
            counts[status] = counts.get(status, 0) + 1
            done = sum(counts.values())
            percent = done / total * 100
            with log_lock:
                print(f"[{done}/{total} | {percent:5.1f}%] {j['job_name']} -> {status}")
                for line in logs:
                    print(line)

    ordered = [records[j["job_name"]] for j in jobs if j["job_name"] in records]
    write_results(ordered, results_csv, tail_cols)
    valid = sum(1 for r in ordered if r.get("affinity_pred_value") is not None)
    print(f"\n=== 复合物批处理完成 ===")
    print(f"成功 {counts['done']} | 跳过 {counts['skip']} | 失败 {counts['fail']} | 共 {total}")
    print(f"有效 affinity: {valid}/{total}")
    print(f"汇总结果: {results_csv}")
    print(f"结构文件: {structure_dir} (命名 <复合物名>_<配体>_model_0.cif)")
    return True


def resolve_msa(args, proteins, out_root):
    """返回 (seq_to_msa, use_server)。proteins: {蛋白名: 序列}。
    seq_to_msa: {序列: msa值} 或 None(server模式)。"""
    all_seqs = list(proteins.values())
    if args.extract_only:
        return None, False
    if args.use_msa_server:
        print("[msa] 使用 --use_msa_server (每次运行现算)。", flush=True)
        return None, True
    if args.receptor_msa_dir:
        d = Path(args.receptor_msa_dir)
        seq_to_msa = {}
        missing = []
        for name, seq in proteins.items():
            f = d / f"{name}.a3m"
            if f.exists() and f.stat().st_size > 0:
                seq_to_msa[seq] = str(f.resolve())
            else:
                missing.append(name)
        if missing:
            print(f"错误: 在 {d} 下找不到这些蛋白的 .a3m (需命名为 <蛋白名>.a3m): {missing}")
            sys.exit(1)
        print(f"[msa] 按蛋白名从 {d} 载入 {len(seq_to_msa)} 份 MSA。", flush=True)
        return seq_to_msa, False
    if args.receptor_msa is not None and args.receptor_msa.lower() == "empty":
        print("[msa] 受体单序列模式 (msa: empty)。", flush=True)
        return {s: "empty" for s in all_seqs}, False
    seq_to_path = precompute_receptor_msa(all_seqs, out_root, args.msa_server_url)
    return {s: str(p) for s, p in seq_to_path.items()}, False


def extract_only(jobs, ctx, results_csv, tail_cols):
    rows = []
    n_missing = 0
    for j in jobs:
        pred_dir = find_prediction_dir(j["job_name"], ctx["results_root"])
        aff = extract_affinity(pred_dir, j["job_name"])
        rec = dict(j["base_record"])
        if aff is None:
            n_missing += 1
            rec.update({k: None for k in tail_cols})
        else:
            sname, _ = collect_structure(
                pred_dir, j["job_name"], ctx["structure_dir"],
                f"{ctx['complex_name']}_{j['ligand_id']}_model_0.cif")
            rec.update({
                "affinity_pred_value": aff,
                "affinity_kcal_per_mol": affinity_to_kcal(aff),
                "confidence_score": extract_confidence(pred_dir, j["job_name"]),
                "structure_file": sname,
            })
        rows.append(rec)
    write_results(rows, results_csv, tail_cols)
    print(f"[done] 重建 {results_csv} ({len(rows)} 行, {n_missing} 个缺失)")
    return True


def write_results(records, out_csv, tail_cols):
    df = pd.DataFrame(records)
    if len(df) == 0:
        df.to_csv(out_csv, index=False)
        return
    for c in tail_cols:
        if c not in df.columns:
            df[c] = None
    other = [c for c in df.columns if c not in tail_cols]
    df = df[other + tail_cols]
    df.to_csv(out_csv, index=False)


def print_config(args, complex_name, restrain_map, constraint_pairs, seq_to_msa,
                 results_csv, first_job):
    print("\n=== 配置 ===")
    print(f"复合物: {complex_name}")
    if restrain_map:
        print(f"restrain(小分子↔蛋白): {dict(restrain_map)}  (≤{args.restrain_dist}Å)")
    else:
        print("restrain(小分子↔蛋白): 无")
    if constraint_pairs:
        print(f"constraint(PPI): {len(constraint_pairs)} 对  (≤{args.constraint_dist}Å)")
    else:
        print("constraint(PPI): 无")
    if seq_to_msa is None:
        msa_desc = "每次现算(server)"
    else:
        vals = set(str(v) for v in seq_to_msa.values())
        msa_desc = "单序列(empty)" if vals == {"empty"} else f"复用 {len(vals)} 份 a3m"
    print(f"受体MSA: {msa_desc}")
    print(f"输出目录: {args.output}")
    print(f"汇总CSV: {results_csv}")
    print(f"\n--- 首个YAML预览 ({first_job['job_name']}.yaml) ---")
    print(yaml.safe_dump(first_job["yaml_doc"], sort_keys=False, default_flow_style=False,
                         allow_unicode=True))


def resolve_gpus(args):
    """统一的 GPU 解析: --gpu_id 优先, 否则 --nGPU, 否则自动探测。"""
    if args.gpu_id:
        return [g.strip() for g in args.gpu_id.split(",") if g.strip() != ""]
    if args.num_gpus and args.num_gpus >= 1:
        return [str(i) for i in range(args.num_gpus)]
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return [g for g in cvd.split(",") if g.strip() != ""]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return ["0"]


def main():
    parser = argparse.ArgumentParser(
        description="异源多聚体复合物 × 多配体的 boltz2 亲和力批量预测 (工程化版)")
    parser.add_argument("-r", "--receptor", required=True,
                        help="蛋白FASTA (每条记录=复合物的一条链)")
    parser.add_argument("-l", "--ligand", required=True,
                        help="配体CSV (需含 ID 列和 ligand/SMILES 列, 可附带额外列)")
    parser.add_argument("-o", "--output", required=True, help="输出根目录")
    parser.add_argument("--complex-name", dest="complex_name", default=None,
                        help="复合物名, 用于结构命名 (默认所有蛋白名用 '-' 连接)")
    parser.add_argument("-nGPU", "--nGPU", "--num_gpus", dest="num_gpus", type=int,
                        default=None, help="使用的GPU数量, 取 0..N-1 (与 --gpu_id 二选一)")
    parser.add_argument("--gpu_id", "--gpu_ids", "-gpu", "--gpu", dest="gpu_id", default=None,
                        help="指定GPU编号列表,逗号分隔,如 '0,1,2'; 优先于 --nGPU; "
                             "两者都不给则自动探测全部可见GPU")
    parser.add_argument("--workers-per-gpu", type=int, default=1, help="每张GPU并发任务数")
    # 约束 (都可选)
    parser.add_argument("-restrain", "--restrain", dest="restrain", nargs="+", default=None,
                        help="小分子↔蛋白 pocket约束, 如 'TNIK:154,97 TGFB:88'; "
                             "把配体拉到这些蛋白残基附近")
    parser.add_argument("--restrain-dist", dest="restrain_dist", type=float, default=6.0,
                        help="restrain 的距离阈值 Å (默认 6.0)")
    parser.add_argument("-constraint", "--constraint", dest="constraint", nargs="+",
                        default=None,
                        help="多聚体PPI contact约束, 如 'TNIK:154-TGFB:88'; "
                             "约束两条蛋白链的两个残基靠近")
    parser.add_argument("--constraint-dist", dest="constraint_dist", type=float, default=6.0,
                        help="constraint(PPI) 的距离阈值 Å (默认 6.0)")
    # MSA
    parser.add_argument("--use-msa-server", action="store_true",
                        help="每次运行现算MSA (不推荐,配体多时会反复打服务器)")
    parser.add_argument("--receptor-msa-dir", default=None,
                        help="按蛋白名匹配的MSA目录 (内含 <蛋白名>.a3m), 每个蛋白用各自的a3m")
    parser.add_argument("--receptor-msa", default=None,
                        help="'empty' 表示所有蛋白单序列模式 (预计算为默认行为,无需此项)")
    parser.add_argument("--msa-server-url", default=DEFAULT_SERVER)
    # boltz / 调度
    parser.add_argument("--no-kernels", action="store_true", help="传 --no_kernels 给 boltz")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前N个配体 (测试用)")
    parser.add_argument("--override", action="store_true", help="已存在结果也重算")
    parser.add_argument("--extract-only", action="store_true",
                        help="不预测,仅从已有结果重建 results.csv")
    parser.add_argument("--results", default=None,
                        help="结果CSV路径 (默认 <out>/<配体表名>_results.csv)")

    args = parser.parse_args()
    print("=== Boltz2 复合物亲和力批处理 (异源多聚体×多配体, 工程化版) ===")

    if not os.path.exists(args.receptor):
        print(f"错误: 蛋白FASTA文件不存在: {args.receptor}")
        sys.exit(1)
    if not os.path.exists(args.ligand):
        print(f"错误: 配体CSV文件不存在: {args.ligand}")
        sys.exit(1)

    ok = run_multi(args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
