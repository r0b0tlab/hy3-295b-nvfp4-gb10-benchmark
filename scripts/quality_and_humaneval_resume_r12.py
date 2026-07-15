#!/usr/bin/env python3
"""Atomic Hy3 quality resume and sandboxed HumanEval.

Static provenance: r0b0tlab.hy3.w4a4.v3.quality-resume.v1
"""
from __future__ import annotations
import argparse, json, os, re, resource, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Any

import requests
from datasets import load_dataset

ENDPOINT = "http://hy3-head.local:8004/v1/chat/completions"
MODEL = "hy3-w4a4-v3"
EXPECTED = {
    "gsm8k": 1319,
    "arc_challenge": 1172,
    "piqa": 1838,
    "winogrande": 1267,
    "truthfulqa_mc1": 817,
    "mmlu_abstract_algebra": 100,
    "mmlu_business_ethics": 100,
    "mmlu_clinical_knowledge": 265,
    "mmlu_college_biology": 144,
    "mmlu_computer_security": 100,
    "mmlu_conceptual_physics": 235,
    "mmlu_high_school_world_history": 237,
    "mmlu_international_law": 121,
    "ifeval": 541,
}

MMLU_CONFIGS = {
    "mmlu_business_ethics": "business_ethics",
    "mmlu_clinical_knowledge": "clinical_knowledge",
    "mmlu_college_biology": "college_biology",
    "mmlu_computer_security": "computer_security",
    "mmlu_conceptual_physics": "conceptual_physics",
    "mmlu_high_school_world_history": "high_school_world_history",
    "mmlu_international_law": "international_law",
}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def valid_item(path: Path, task: str, index: int) -> bool:
    try:
        row = json.loads(path.read_text())
        return row.get("task") == task and row.get("index") == index and isinstance(row.get("text"), str)
    except Exception:
        return False


def chat(prompt: str, max_tokens: int) -> tuple[str, dict, str, float, dict]:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    last = None
    for attempt in range(3):
        started = time.monotonic()
        try:
            response = requests.post(ENDPOINT, json=body, timeout=(10, 1800))
            elapsed = time.monotonic() - started
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or choice["message"].get("reasoning") or ""
            if not text:
                raise RuntimeError("empty response text")
            return text, data.get("usage") or {}, choice.get("finish_reason"), elapsed, data
        except Exception as exc:
            last = exc
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"request failed after 3 attempts: {last!r}")


def extract_letter(text: str) -> str | None:
    matches = re.findall(r"FINAL\s+ANSWER\s*:\s*\(?([A-D])\)?", text, flags=re.I)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"(?:answer|option)\s*(?:is|:)\s*\(?([A-D])\)?", text, flags=re.I)
    return matches[-1].upper() if matches else None


def run_mmlu(root: Path, task: str, config: str) -> dict:
    if task not in MMLU_CONFIGS or MMLU_CONFIGS[task] != config:
        raise ValueError(f"unsupported MMLU task/config: {task}/{config}")
    out = root / "quality" / task
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("cais/mmlu", config, split="test", download_mode="reuse_dataset_if_exists")
    expected = EXPECTED[task]
    if len(ds) != expected:
        raise RuntimeError(f"{task}: dataset size {len(ds)} != frozen contract {expected}")
    letters = "ABCD"
    for i, doc in enumerate(ds):
        path = out / f"{i:05d}.json"
        if valid_item(path, task, i):
            continue
        options = "\n".join(f"{letters[j]}. {choice}" for j, choice in enumerate(doc["choices"]))
        prompt = (
            "Select the best answer. You may reason briefly, but end with exactly "
            "'FINAL ANSWER: <letter>'.\n\nQuestion: " + doc["question"] + "\n\n" + options
        )
        text, usage, finish, elapsed, raw = chat(prompt, 384)
        ref = letters[int(doc["answer"])]
        pred = extract_letter(text)
        atomic_json(path, {
            "task": task, "index": i, "prompt": prompt, "reference": ref,
            "prediction": pred, "correct": pred == ref, "text": text,
            "latency_s": elapsed, "usage": usage, "finish_reason": finish,
            "raw_response_id": raw.get("id"),
        })
        print(f"{task} {i + 1}/{len(ds)}", flush=True)
    rows = [json.loads((out / f"{i:05d}.json").read_text()) for i in range(len(ds))]
    summary = {
        "task": task, "n": len(rows), "correct": sum(bool(x["correct"]) for x in rows),
        "accuracy": sum(bool(x["correct"]) for x in rows) / len(rows),
        "extraction_failures": sum(x["prediction"] is None for x in rows),
        "total_completion_tokens": sum((x.get("usage") or {}).get("completion_tokens", 0) for x in rows),
    }
    atomic_json(out / "summary.json", summary)
    return summary


def run_business_ethics(root: Path) -> dict:
    return run_mmlu(root, "mmlu_business_ethics", "business_ethics")


def run_ifeval(root: Path) -> dict:
    from lm_eval.tasks.ifeval import utils as ifeval_utils
    task = "ifeval"
    out = root / "quality" / task
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("google/IFEval", split="train", download_mode="reuse_dataset_if_exists")
    for i, doc in enumerate(ds):
        path = out / f"{i:05d}.json"
        if valid_item(path, task, i):
            continue
        text, usage, finish, elapsed, raw = chat(doc["prompt"], 1280)
        official = ifeval_utils.process_results(doc, [text])
        atomic_json(path, {
            "task": task, "index": i, "key": doc["key"], "prompt": doc["prompt"],
            "instruction_id_list": doc["instruction_id_list"], "kwargs": doc["kwargs"],
            "text": text, "official": official, "latency_s": elapsed,
            "usage": usage, "finish_reason": finish, "raw_response_id": raw.get("id"),
        })
        print(f"{task} {i + 1}/{len(ds)}", flush=True)
    rows = [json.loads((out / f"{i:05d}.json").read_text()) for i in range(len(ds))]
    strict_prompt = [bool(x["official"]["prompt_level_strict_acc"]) for x in rows]
    loose_prompt = [bool(x["official"]["prompt_level_loose_acc"]) for x in rows]
    strict_inst = [v for x in rows for v in x["official"]["inst_level_strict_acc"]]
    loose_inst = [v for x in rows for v in x["official"]["inst_level_loose_acc"]]
    summary = {
        "task": task, "n": len(rows), "metric_version": "lm_eval_ifeval_4.0",
        "prompt_level_strict_acc": sum(strict_prompt) / len(strict_prompt),
        "inst_level_strict_acc": sum(strict_inst) / len(strict_inst),
        "prompt_level_loose_acc": sum(loose_prompt) / len(loose_prompt),
        "inst_level_loose_acc": sum(loose_inst) / len(loose_inst),
        "total_instructions": len(strict_inst),
        "total_completion_tokens": sum((x.get("usage") or {}).get("completion_tokens", 0) for x in rows),
    }
    atomic_json(out / "official_results.json", summary)
    atomic_json(out / "summary.json", summary)
    return summary


def validate_quality(root: Path) -> dict:
    summaries = {}
    for task, n in EXPECTED.items():
        d = root / "quality" / task
        expected_files = {d / f"{i:05d}.json" for i in range(n)}
        files = set(d.glob("[0-9][0-9][0-9][0-9][0-9].json"))
        if files != expected_files:
            missing = sorted(p.name for p in expected_files - files)
            extra = sorted(p.name for p in files - expected_files)
            raise RuntimeError(f"{task}: file contract mismatch missing={missing[:10]} extra={extra[:10]}")
        for i in range(n):
            path = d / f"{i:05d}.json"
            if not valid_item(path, task, i):
                raise RuntimeError(f"{task}: invalid atomic row {path.name}")
        summary_path = d / "summary.json"
        if not summary_path.exists():
            raise RuntimeError(f"{task}: summary missing")
        summary = json.loads(summary_path.read_text())
        if summary.get("n") != n:
            raise RuntimeError(f"{task}: summary n mismatch: {summary.get('n')} != {n}")
        summaries[task] = summary
    if not (root / "quality" / "ifeval" / "official_results.json").exists():
        raise RuntimeError("official IFEval output missing")
    final = {"profile": "base_o0_eager_non_mtp", "expected_counts": EXPECTED, "tasks": summaries}
    atomic_json(root / "quality_final_summary.json", final)
    (root / "QUALITY_COMPLETE").touch()
    return final


def extract_python(text: str, prompt: str, entry: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    candidate = max(blocks, key=len) if blocks else text
    candidate = candidate.strip()
    if re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", candidate):
        return candidate
    return prompt + "\n" + candidate


def sandbox_preexec() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 * 1024 * 1024, 2 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_NPROC, (16, 16))


AUDIT_HOOK = r'''
import os, sys
_ALLOWED = os.path.realpath(os.getcwd()) + os.sep
_DENIED = ("socket.", "subprocess.", "os.system", "os.spawn", "os.exec", "ctypes.dlopen")
def _audit(event, args):
    if event.startswith(_DENIED):
        raise PermissionError("sandbox denied " + event)
    if event == "open" and len(args) >= 2:
        path, mode = args[0], args[1]
        if isinstance(path, (str, bytes, os.PathLike)) and isinstance(mode, str) and any(x in mode for x in "wax+"):
            real = os.path.realpath(os.fsdecode(path))
            if not (real + os.sep).startswith(_ALLOWED) and not real.startswith(_ALLOWED):
                raise PermissionError("sandbox denied write outside workdir")
sys.addaudithook(_audit)
'''


def execute_humaneval(candidate: str, test: str, entry: str, work: Path) -> dict:
    """Execute one candidate in a networkless, read-only Docker sandbox.

    The only writable host bind is the per-item directory under the run output tree.
    Static provenance: r0b0tlab.hy3.w4a4.v3.humaneval-docker-sandbox.v1
    """
    work.mkdir(parents=True, exist_ok=True)
    program = AUDIT_HOOK + "\n" + candidate + "\n" + test + f"\ncheck({entry})\n"
    script = work / "candidate.py"
    script.write_text(program)
    name = "hy3-he-" + __import__("hashlib").sha256(str(work).encode()).hexdigest()[:16]
    command = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "16",
        "--memory", "512m", "--cpus", "1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "-e", "PYTHONHASHSEED=0", "-v", f"{work.resolve()}:/work:rw",
        "-w", "/work", "python:3.11-slim", "python", "-I", "/work/candidate.py",
    ]
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=16, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
        )
        return {"passed": proc.returncode == 0, "returncode": proc.returncode,
                "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:],
                "elapsed_s": time.monotonic() - started, "timed_out": False,
                "isolation": "docker_network_none_read_only_cap_drop_all"}
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=10)
        return {"passed": False, "returncode": None, "stdout": (exc.stdout or "")[-4000:],
                "stderr": (exc.stderr or "")[-4000:], "elapsed_s": time.monotonic() - started,
                "timed_out": True, "isolation": "docker_network_none_read_only_cap_drop_all"}


def sandbox_preflight(root: Path) -> dict:
    work = root / "quality" / "humaneval" / "sandbox" / "preflight"
    good = execute_humaneval("def add(a,b): return a+b", "def check(candidate):\n    assert candidate(2,3)==5", "add", work)
    blocked = execute_humaneval("def add(a,b):\n    import socket\n    socket.socket()\n    return a+b", "def check(candidate):\n    candidate(2,3)", "add", work / "deny_socket")
    result = {"good_execution_passed": good["passed"], "socket_denial_passed": not blocked["passed"],
              "good": good, "blocked": blocked}
    atomic_json(root / "quality" / "humaneval" / "sandbox_preflight.json", result)
    if not result["good_execution_passed"] or not result["socket_denial_passed"]:
        raise RuntimeError(f"sandbox preflight failed: {result}")
    return result


def run_humaneval(root: Path) -> dict:
    task = "humaneval"
    out = root / "quality" / task
    out.mkdir(parents=True, exist_ok=True)
    preflight = sandbox_preflight(root)
    ds = load_dataset("openai/openai_humaneval", split="test", download_mode="reuse_dataset_if_exists")

    def one(i: int) -> dict:
        doc = ds[i]
        path = out / f"{i:05d}.json"
        if valid_item(path, task, i):
            return json.loads(path.read_text())
        prompt = (
            "Write a correct Python solution for the function below. Return only Python code, "
            "with no explanation.\n\n```python\n" + doc["prompt"] + "\n```"
        )
        text, usage, finish, elapsed, raw = chat(prompt, 1024)
        candidate = extract_python(text, doc["prompt"], doc["entry_point"])
        verdict = execute_humaneval(candidate, doc["test"], doc["entry_point"], out / "sandbox" / f"{i:05d}")
        row = {
            "task": task, "index": i, "task_id": doc["task_id"], "prompt": prompt,
            "text": text, "candidate": candidate, "passed": verdict["passed"],
            "sandbox": verdict, "latency_s": elapsed, "usage": usage,
            "finish_reason": finish, "raw_response_id": raw.get("id"),
        }
        atomic_json(path, row)
        print(f"{task} {i + 1}/{len(ds)} pass={verdict['passed']}", flush=True)
        return row

    canary_rows = [one(i) for i in range(5)]
    atomic_json(out / "summary-canary.json", {
        "n": 5, "passed": sum(x["passed"] for x in canary_rows),
        "sandbox_infrastructure_ok": True, "indices": list(range(5)),
    })
    for i in range(len(ds)):
        one(i)
    rows = [json.loads((out / f"{i:05d}.json").read_text()) for i in range(len(ds))]
    summary = {
        "task": task, "n": len(rows), "passed": sum(x["passed"] for x in rows),
        "pass_at_1": sum(x["passed"] for x in rows) / len(rows),
        "sandbox_infrastructure_ok": bool(preflight["good_execution_passed"] and preflight["socket_denial_passed"]),
        "total_completion_tokens": sum((x.get("usage") or {}).get("completion_tokens", 0) for x in rows),
    }
    atomic_json(out / "summary-full.json", summary)
    (root / "HUMANEVAL_COMPLETE").touch()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.run_root
    run_business_ethics(root)
    run_ifeval(root)
    for task, config in MMLU_CONFIGS.items():
        if task == "mmlu_business_ethics":
            continue
        run_mmlu(root, task, config)
    validate_quality(root)
    run_humaneval(root)


if __name__ == "__main__":
    main()
