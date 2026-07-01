#!/usr/bin/env python
"""单蛋白(可同源多聚体) × 多配体 的 Boltz-2 亲和力批量预测 (工程化版)。

在原 batch_boltz.py 基础上,借鉴 boltz_peptide.py 的工程化体系,新增:
  1. 受体 MSA 只算一次并复用 —— 同一受体序列通过 MMseqs2 服务器算一次 .a3m,
     写进每个 YAML 的 `msa:` 字段,之后所有配体复用,不再每次打服务器。
  2. 可指定 GPU 数量 / 编号,并支持每卡多槽并发 (--workers-per-gpu)。
  3. 预测完直接提取汇总 (affinity/kcal/confidence) 到 <out>/<配体表名>_results.csv,
     其中 affinity_kcal_per_mol = 1.364*(6-affinity_pred_value); 无需再跑 analyze_boltz.py。
  4. 断点续跑 —— 已有 affinity 预测的配体自动跳过 (除非 --override);
     --extract-only 可仅从已有结果重建 results.csv。
  5. 每个最优结构复制并更名为 <protein>_<ligand>_model_0.cif。

保留原功能: -t 同源多聚体、-restrain 口袋残基约束、-rc 约束链。

在 boltz2 conda 环境中运行:
    conda activate boltz2
    python batch_boltz.py -r protein.fasta -l ligands.csv -o run_out -gpu 0,1 \
        [-t 2] [-restrain 154 97 90] [-rc A B]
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

# 链编号字母表 (蛋白链 + 配体链都从这里按顺序取)
CHAIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DEFAULT_SERVER = "https://api.colabfold.com"


# --------------------------------------------------------------------------- #
# YAML: 让链 id 列表内联渲染成 [A, B]、contact 对渲染成 [A, 154]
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
    """解析FASTA,返回 {蛋白名: 序列} (支持多行序列; 名字取 '>' 后首个空白前)。"""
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
    额外列原样保留并带入结果。返回 (rows, id_col, smiles_col) 或 (None, None, None)。
    """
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


def parse_restrain(restrain_args):
    """解析 -restrain,兼容空格分隔 (nargs) 与逗号分隔,返回 list[int]。"""
    if not restrain_args:
        return []
    residues = []
    for token in restrain_args:
        for part in str(token).replace(",", " ").split():
            part = part.strip()
            if part == "":
                continue
            try:
                residues.append(int(part))
            except ValueError:
                print(f"警告: 跳过无法解析的残基编号 '{part}'")
    return residues


# --------------------------------------------------------------------------- #
# 受体 MSA: 只算一次并复用
# --------------------------------------------------------------------------- #
def precompute_receptor_msa(unique_seqs, out_root: Path, server_url: str):
    """对每条唯一受体序列用 MMseqs2 服务器算一次 MSA,按 SHA1 缓存为 .a3m。
    返回 {sequence: a3m_path}。
    """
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
        print(f"[msa] 通过 {server_url} 为 {len(todo)} 条唯一受体序列计算 MSA ...", flush=True)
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
# 每个配体的 YAML
# --------------------------------------------------------------------------- #
def build_yaml_dict(sequence, smiles, n_oligomer, restrain_residues, restrain_chains,
                    msa_value, version=1):
    """构建单配体的 Boltz YAML dict。

    结构: n_oligomer 条同源蛋白链 (同一序列/同一MSA) + 1 个配体 + affinity binder;
    若给了 restrain_residues 则附加 pocket 约束。
    msa_value: None (用 --use_msa_server), 'empty' (单序列), 或 .a3m 路径字符串。
    """
    chains = list(CHAIN_LETTERS[:n_oligomer])
    ligand_chain = CHAIN_LETTERS[n_oligomer]
    id_field = chains[0] if n_oligomer == 1 else _FlowList(chains)

    prot = {"id": id_field, "sequence": sequence}
    if msa_value is not None:
        prot["msa"] = str(msa_value)

    sequences = [
        {"protein": prot},
        {"ligand": {"id": ligand_chain, "smiles": smiles}},
    ]
    doc = {
        "version": version,
        "sequences": sequences,
        "properties": [{"affinity": {"binder": ligand_chain}}],
    }

    if restrain_residues:
        contact_chains = restrain_chains if restrain_chains else chains
        contacts = _FlowList(
            _FlowList([ch, res]) for res in restrain_residues for ch in contact_chains
        )
        doc["constraints"] = [{"pocket": {"binder": ligand_chain, "contacts": contacts}}]
    return doc


# --------------------------------------------------------------------------- #
# 结果发现 / 提取
# --------------------------------------------------------------------------- #
def find_prediction_dir(job_name, results_root):
    """定位 boltz 输出: {results_root}/boltz_results_{job}/predictions/{job}/
    (兼容单数 'prediction' 及通配符)。"""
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
    """从 affinity_{job}.json 提取 affinity_pred_value。"""
    if pred_dir is None:
        return None
    aj = pred_dir / f"affinity_{job_name}.json"
    if not aj.exists():
        hits = glob.glob(str(pred_dir / f"affinity_{job_name}.json"))
        if not hits:
            return None
        aj = Path(hits[0])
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
    """从 confidence_{job}_model_*.json 提取 confidence_score (优先 model_0)。"""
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
    """挑选最优结构 (含 model_0 的 .cif),复制为 structure_dir/out_name。
    返回 (目标文件名 or None, 日志)。"""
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
    """单配体: 写yaml -> boltz预测 -> 提取affinity/confidence -> 收结构。
    返回 (record, status, logs)。"""
    job_name = job["job_name"]
    results_root = ctx["results_root"]
    structure_dir = ctx["structure_dir"]

    record = dict(job["base_record"])
    record["affinity_pred_value"] = None
    record["affinity_kcal_per_mol"] = None
    record["confidence_score"] = None
    record["structure_file"] = None

    logs = []
    # 写 yaml (即使跳过也写,便于核对)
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

    # 提取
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
        f"{job['protein_name']}_{job['ligand_id']}_model_0.cif",
    )
    record["structure_file"] = sname
    logs.append(f"  ✓ {job_name}: affinity={aff:.4f} -> {record['affinity_kcal_per_mol']:.3f} kcal/mol")
    logs.append(slog)
    return record, ("skip" if (already and not args.override) else "done"), logs


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_batch(args):
    proteins = parse_fasta(args.receptor)
    if not proteins:
        print("未解析到任何蛋白序列,程序退出")
        return False
    protein_name = next(iter(proteins))
    sequence = proteins[protein_name]
    if len(proteins) > 1:
        print(f"警告: FASTA含 {len(proteins)} 条记录,仅使用第一条: {protein_name}")
    print(f"蛋白: {protein_name}  (长度 {len(sequence)} aa)")

    rows, id_col, smiles_col = read_ligands(args.ligand)
    if not rows:
        print("未读取到任何配体,程序退出")
        return False
    print(f"配体: {len(rows)} 个 (名字列='{id_col}', SMILES列='{smiles_col}')")
    if args.limit:
        rows = rows[: args.limit]
        print(f"[info] --limit: 仅处理前 {len(rows)} 个配体")

    restrain_residues = parse_restrain(args.restrain)
    restrain_chains = resolve_restrain_chains(args, sequence, args.oligomer)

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
    msa_value, use_server = resolve_msa(args, [sequence], out_root)

    # ---- 构建任务 ----
    jobs = []
    for row in rows:
        ligand_id = str(row[id_col]).strip()
        id_dir = out_root / ligand_id
        id_dir.mkdir(exist_ok=True)
        doc = build_yaml_dict(
            sequence, str(row[smiles_col]).strip(), args.oligomer,
            restrain_residues, restrain_chains, msa_value,
        )
        jobs.append({
            "job_name": ligand_id,
            "ligand_id": ligand_id,
            "protein_name": protein_name,
            "yaml_path": yaml_dir / f"{ligand_id}.yaml",
            "id_dir": id_dir,
            "yaml_doc": doc,
            "base_record": dict(row),
        })

    ctx = {
        "results_root": results_root,
        "structure_dir": structure_dir,
        "use_server": use_server,
    }

    # ---- 配置回显 + 首个 YAML 预览 ----
    print_config(args, protein_name, restrain_residues, restrain_chains, msa_value,
                 results_csv, jobs[0])

    if args.extract_only:
        return extract_only(jobs, ctx, results_csv)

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
            with log_lock:
                print(f"[{done}/{total}] {j['job_name']} -> {status}")
                for line in logs:
                    print(line)

    # ---- 汇总 (保持配体输入顺序) ----
    ordered = [records[j["job_name"]] for j in jobs if j["job_name"] in records]
    write_results(ordered, results_csv,
                  tail_cols=["affinity_pred_value", "affinity_kcal_per_mol",
                             "confidence_score", "structure_file"])
    valid = sum(1 for r in ordered if r.get("affinity_pred_value") is not None)
    print(f"\n=== 批处理完成 ===")
    print(f"成功 {counts['done']} | 跳过 {counts['skip']} | 失败 {counts['fail']} | 共 {total}")
    print(f"有效 affinity: {valid}/{total}")
    print(f"汇总结果: {results_csv}")
    print(f"结构文件: {structure_dir} (命名 <protein>_<ligand>_model_0.cif)")
    return True


def resolve_restrain_chains(args, sequence, oligomer):
    if not args.restrain_chains:
        return None
    valid = list(CHAIN_LETTERS[:oligomer])
    chains = []
    for token in args.restrain_chains:
        for part in str(token).replace(",", " ").split():
            ch = part.strip().upper()
            if ch == "":
                continue
            if ch not in valid:
                print(f"错误: -rc 指定的链 '{ch}' 不在蛋白链范围内 {valid}")
                sys.exit(1)
            if ch not in chains:
                chains.append(ch)
    return chains


def resolve_msa(args, unique_seqs, out_root):
    """返回 (msa_value, use_server)。msa_value 用于写进 YAML 的 protein.msa。
    单蛋白场景所有链共用一条 MSA,故返回单一值。"""
    if args.extract_only:
        return None, False
    if args.use_msa_server:
        print("[msa] 使用 --use_msa_server (每次运行现算)。", flush=True)
        return None, True
    if args.receptor_msa is not None:
        if args.receptor_msa.lower() == "empty":
            print("[msa] 受体单序列模式 (msa: empty)。", flush=True)
            return "empty", False
        p = str(Path(args.receptor_msa).resolve())
        print(f"[msa] 使用指定的受体 MSA: {p}", flush=True)
        return p, False
    seq_to_path = precompute_receptor_msa(unique_seqs, out_root, args.msa_server_url)
    return str(seq_to_path[unique_seqs[0]]), False


def extract_only(jobs, ctx, results_csv):
    rows = []
    n_missing = 0
    for j in jobs:
        pred_dir = find_prediction_dir(j["job_name"], ctx["results_root"])
        aff = extract_affinity(pred_dir, j["job_name"])
        rec = dict(j["base_record"])
        if aff is None:
            n_missing += 1
            rec.update({"affinity_pred_value": None, "affinity_kcal_per_mol": None,
                        "confidence_score": None, "structure_file": None})
        else:
            sname, _ = collect_structure(
                pred_dir, j["job_name"], ctx["structure_dir"],
                f"{j['protein_name']}_{j['ligand_id']}_model_0.cif")
            rec.update({
                "affinity_pred_value": aff,
                "affinity_kcal_per_mol": affinity_to_kcal(aff),
                "confidence_score": extract_confidence(pred_dir, j["job_name"]),
                "structure_file": sname,
            })
        rows.append(rec)
    write_results(rows, results_csv,
                  tail_cols=["affinity_pred_value", "affinity_kcal_per_mol",
                             "confidence_score", "structure_file"])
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


def print_config(args, protein_name, restrain_residues, restrain_chains, msa_value,
                 results_csv, first_job):
    n = args.oligomer
    print("\n=== 配置 ===")
    print(f"几聚体: {n}聚体 (链 {', '.join(CHAIN_LETTERS[:n])})")
    print(f"配体链: {CHAIN_LETTERS[n]}  (affinity binder)")
    if restrain_residues:
        eff = restrain_chains if restrain_chains else list(CHAIN_LETTERS[:n])
        print(f"pocket约束残基: {restrain_residues}  (加在链 {', '.join(eff)} 上)")
    else:
        print("pocket约束: 无")
    msa_desc = ("每次现算(server)" if msa_value is None else
                ("单序列(empty)" if msa_value == "empty" else f"复用 {msa_value}"))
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
        description="单蛋白(可同源多聚体) × 多配体的 boltz2 亲和力批量预测 (工程化版)")
    parser.add_argument("-r", "--receptor", required=True, help="蛋白FASTA文件路径")
    parser.add_argument("-l", "--ligand", required=True,
                        help="配体CSV (需含 ID 列和 ligand/SMILES 列)")
    parser.add_argument("-o", "--output", required=True, help="输出根目录")
    parser.add_argument("-nGPU", "--nGPU", "--num_gpus", dest="num_gpus", type=int,
                        default=None, help="使用的GPU数量, 取 0..N-1 (与 --gpu_id 二选一)")
    parser.add_argument("--gpu_id", "--gpu_ids", "-gpu", "--gpu", dest="gpu_id", default=None,
                        help="指定GPU编号列表,逗号分隔,如 '0,1,2'; 优先于 --nGPU; "
                             "两者都不给则自动探测全部可见GPU")
    parser.add_argument("--workers-per-gpu", type=int, default=1, help="每张GPU并发任务数")
    parser.add_argument("-t", "--oligomer", dest="oligomer", type=int, default=1,
                        help="几聚体: 同源蛋白链数 (默认 1=单体)")
    parser.add_argument("-restrain", "--restrain", dest="restrain", nargs="+", default=None,
                        help="pocket约束残基编号 (空格或逗号分隔); 不给则不加约束")
    parser.add_argument("-rc", "--restrain-chains", dest="restrain_chains", nargs="+",
                        default=None, help="约束加在哪些蛋白链上 (默认所有蛋白链)")
    # MSA
    parser.add_argument("--use-msa-server", action="store_true",
                        help="每次运行现算受体MSA (不推荐,配体多时会反复打服务器)")
    parser.add_argument("--receptor-msa", default=None,
                        help="指定预计算的受体MSA (.a3m),或 'empty' 表示单序列模式")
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
    print("=== Boltz2 亲和力批处理 (单蛋白×多配体, 工程化版) ===")

    if not os.path.exists(args.receptor):
        print(f"错误: 蛋白FASTA文件不存在: {args.receptor}")
        sys.exit(1)
    if not os.path.exists(args.ligand):
        print(f"错误: 配体CSV文件不存在: {args.ligand}")
        sys.exit(1)
    if args.oligomer < 1:
        print("错误: -t (几聚体) 必须 >= 1")
        sys.exit(1)
    if args.oligomer >= len(CHAIN_LETTERS):
        print(f"错误: -t 过大, 最多支持 {len(CHAIN_LETTERS) - 1} 聚体")
        sys.exit(1)

    ok = run_batch(args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
