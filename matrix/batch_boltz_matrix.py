#!/usr/bin/env python
"""多蛋白 × 多配体 的 Boltz-2 亲和力矩阵预测 (工程化版)。

在原 batch_boltz_matrix.py 基础上,借鉴 boltz_peptide.py 的工程化体系,新增:
  1. 每个受体只算一次 MSA 并复用 —— 按唯一蛋白序列各算一次 .a3m,写进 YAML 的
     `msa:` 字段;同名/同序列的蛋白在整个矩阵中共用一份 MSA,不再每次打服务器。
  2. 可指定 GPU 数量 / 编号 (-nGPU/--gpu_ids),并支持每卡多槽并发 (--workers-per-gpu)。
  3. 预测完直接提取汇总 (affinity/kcal/confidence) 到 <out>/<配体表名>_results.csv,
     其中 affinity_kcal_per_mol = 1.364*(6-affinity_pred_value)。
  4. 断点续跑 —— 已有 affinity 预测的组合自动跳过 (除非 --override);
     --extract-only 可仅从已有结果重建 results.csv。
  5. 每个最优结构复制并更名为 <protein>_<ligand>_model_0.cif。

保留原功能: 蛋白×配体笛卡尔积矩阵、配体CSV额外列原样带入结果。
配套 affinity_plot.py 可直接读 results.csv 出热图。

额外支持 (多蛋白特有):
  - 按蛋白指定 pocket 约束: --restrain 'TNIK:154,97 TGFB:88,90' (加在各蛋白链A上)。
  - 按蛋白名匹配 MSA 目录: --receptor-msa-dir msa/ (内含 <蛋白名>.a3m)。

在 boltz2 conda 环境中运行:
    conda activate boltz2
    python batch_boltz_matrix.py -r proteins.fasta -l ligands.csv -o out -nGPU 2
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

DEFAULT_SERVER = "https://api.colabfold.com"


# --------------------------------------------------------------------------- #
# YAML: 让 contact 对内联渲染成 [A, 154]
# --------------------------------------------------------------------------- #
class _FlowList(list):
    """YAML 中以 [a, b, c] 形式内联渲染的列表。"""


def _flow_list_rep(dumper, data):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


yaml.SafeDumper.add_representer(_FlowList, _flow_list_rep)


def parse_restrain_map(restrain_args):
    """解析按蛋白指定的 pocket 约束: 'TNIK:154,97 TGFB:88,90' ->
    {'TNIK': [154, 97], 'TGFB': [88, 90]}。缺少 '蛋白名:' 前缀的项会被跳过。"""
    if not restrain_args:
        return {}
    m = {}
    for token in restrain_args:
        token = str(token).strip()
        if not token:
            continue
        if ":" not in token:
            print(f"警告: -restrain 项 '{token}' 缺少 '蛋白名:' 前缀,已跳过")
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
                    current_name = line[1:].split()[0]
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
# YAML
# --------------------------------------------------------------------------- #
def build_yaml_dict(sequence, smiles, msa_value, restrain_residues=None, version=1):
    """蛋白链 A (带MSA) + 配体链 B + affinity binder。
    msa_value: None(用--use_msa_server) / 'empty'(单序列) / .a3m 路径。
    restrain_residues: 若给了则在蛋白链 A 上附加 pocket 约束 (配体在这些残基附近)。"""
    prot = {"id": "A", "sequence": sequence}
    if msa_value is not None:
        prot["msa"] = str(msa_value)
    doc = {
        "version": version,
        "sequences": [
            {"protein": prot},
            {"ligand": {"id": "B", "smiles": smiles}},
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }
    if restrain_residues:
        contacts = _FlowList(_FlowList(["A", res]) for res in restrain_residues)
        doc["constraints"] = [{"pocket": {"binder": "B", "contacts": contacts}}]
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
    """(6 - affinity_pred_value) * 1.364 kcal/mol。"""
    if value is None:
        return None
    try:
        return (6 - float(value)) * 1.364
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
        f"{job['protein_name']}_{job['ligand_id']}_model_0.cif")
    record["structure_file"] = sname
    logs.append(f"  ✓ {job_name}: affinity={aff:.4f} -> {record['affinity_kcal_per_mol']:.3f} kcal/mol")
    logs.append(slog)
    return record, ("skip" if (already and not args.override) else "done"), logs


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run_matrix(args):
    proteins = parse_fasta(args.receptor)
    if not proteins:
        print("未解析到任何蛋白序列,程序退出")
        return False
    print(f"成功解析 {len(proteins)} 个蛋白: {list(proteins.keys())}")

    rows, id_col, smiles_col = read_ligands(args.ligand)
    if not rows:
        print("未读取到任何配体,程序退出")
        return False
    print(f"成功读取 {len(rows)} 个配体 (名字列='{id_col}', SMILES列='{smiles_col}')")
    if args.limit:
        rows = rows[: args.limit]
        print(f"[info] --limit: 仅处理前 {len(rows)} 个配体")

    total = len(proteins) * len(rows)
    print(f"\n共需计算 {len(proteins)} × {len(rows)} = {total} 个亲和力组合")

    # ---- 按蛋白解析 pocket 约束 (可选) ----
    restrain_map = parse_restrain_map(args.restrain)
    unknown = [n for n in restrain_map if n not in proteins]
    if unknown:
        print(f"错误: -restrain 指定的蛋白名不在FASTA中: {unknown}; FASTA蛋白: {list(proteins)}")
        sys.exit(1)
    for name, res in restrain_map.items():
        print(f"[restrain] {name}: 残基 {res} (加在链 A 上)")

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

    # ---- MSA 策略: 每条唯一序列一份 ----
    seq_to_msa, use_server = resolve_msa(args, proteins, out_root)

    # ---- 构建任务矩阵 ----
    jobs = []
    for protein_name, sequence in proteins.items():
        msa_value = None if seq_to_msa is None else seq_to_msa[sequence]
        for row in rows:
            ligand_id = str(row[id_col]).strip()
            job_name = f"{protein_name}_{ligand_id}"
            id_dir = out_root / job_name
            id_dir.mkdir(exist_ok=True)
            base_record = {"protein": protein_name}
            base_record.update(row)
            jobs.append({
                "job_name": job_name,
                "protein_name": protein_name,
                "ligand_id": ligand_id,
                "yaml_path": yaml_dir / f"{job_name}.yaml",
                "id_dir": id_dir,
                "yaml_doc": build_yaml_dict(sequence, str(row[smiles_col]).strip(), msa_value,
                                            restrain_residues=restrain_map.get(protein_name)),
                "base_record": base_record,
            })

    ctx = {"results_root": results_root, "structure_dir": structure_dir,
           "use_server": use_server}

    tail_cols = ["affinity_pred_value", "affinity_kcal_per_mol",
                 "confidence_score", "structure_file"]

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

    # ---- 热身 ----
    pending = list(jobs)
    counts = {"done": 0, "skip": 0, "fail": 0}
    records = {}
    if pending and not (is_done(results_root, pending[0]["job_name"]) and not args.override):
        print("[info] 先单独跑第一个组合以预热 / 下载模型 ...", flush=True)
        rec, status, logs = run_single_job(pending[0], args, ctx, gpu_q, log_lock)
        records[pending[0]["job_name"]] = rec
        counts[status] = counts.get(status, 0) + 1
        for line in logs:
            print(line)
        pending = pending[1:]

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
    print(f"\n=== 矩阵计算完成 ===")
    print(f"成功 {counts['done']} | 跳过 {counts['skip']} | 失败 {counts['fail']} | 共 {total}")
    print(f"有效 affinity: {valid}/{total}")
    print(f"汇总结果: {results_csv}")
    print(f"结构文件: {structure_dir} (命名 <protein>_<ligand>_model_0.cif)")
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
        # 按蛋白名匹配: <dir>/<蛋白名>.a3m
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
    # 逐唯一序列预计算并复用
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
                f"{j['protein_name']}_{j['ligand_id']}_model_0.cif")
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
        description="多蛋白 × 多配体的 boltz2 亲和力矩阵预测 (工程化版)")
    parser.add_argument("-r", "--receptor", required=True, help="蛋白FASTA文件路径")
    parser.add_argument("-l", "--ligand", required=True,
                        help="配体CSV (需含 ID 列和 ligand/SMILES 列, 可附带额外列)")
    parser.add_argument("-o", "--output", required=True, help="输出根目录")
    parser.add_argument("-nGPU", "--nGPU", "--num_gpus", dest="num_gpus", type=int,
                        default=None, help="使用的GPU数量, 取 0..N-1 (与 --gpu_id 二选一)")
    parser.add_argument("--gpu_id", "--gpu_ids", "-gpu", "--gpu", dest="gpu_id", default=None,
                        help="指定GPU编号列表,逗号分隔,如 '0,1,2'; 优先于 --nGPU; "
                             "两者都不给则自动探测全部可见GPU")
    parser.add_argument("--workers-per-gpu", type=int, default=1, help="每张GPU并发任务数")
    # pocket 约束 (按蛋白指定)
    parser.add_argument("-restrain", "--restrain", dest="restrain", nargs="+", default=None,
                        help="按蛋白指定pocket约束残基, 如 'TNIK:154,97 TGFB:88,90'; "
                             "加在对应蛋白的链 A 上; 未列出的蛋白不加约束")
    # MSA
    parser.add_argument("--use-msa-server", action="store_true",
                        help="每次运行现算MSA (不推荐,组合多时会反复打服务器)")
    parser.add_argument("--receptor-msa-dir", default=None,
                        help="按蛋白名匹配的MSA目录 (内含 <蛋白名>.a3m), 每个蛋白用各自的a3m")
    parser.add_argument("--receptor-msa", default=None,
                        help="'empty' 表示所有受体单序列模式 (预计算为默认行为,无需此项)")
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
    print("=== Boltz2 亲和力矩阵预测 (多蛋白×多配体, 工程化版) ===")

    if not os.path.exists(args.receptor):
        print(f"错误: 蛋白FASTA文件不存在: {args.receptor}")
        sys.exit(1)
    if not os.path.exists(args.ligand):
        print(f"错误: 配体CSV文件不存在: {args.ligand}")
        sys.exit(1)

    ok = run_matrix(args)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
