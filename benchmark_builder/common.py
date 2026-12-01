"""Phase-one data paths, source indexing, and content-addressed API receipts."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from datetime import datetime
from contextlib import contextmanager, nullcontext
import fcntl
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "pilot"
CACHE = HERE / "cache"
if os.environ.get("LOCOMO_BUILD_PHASE") == "2":
    CACHE = CACHE / "phase2"
SOURCE = Path(
    os.environ.get(
        "LOCOMO_SOURCE", ROOT.parent / "memory-evolution/external/locomo/data/locomo10.json"
    )
)
TAG = "v1.5-freeze"
MODEL = "openai/gpt-6-luna"
PILOT = "conv-44"
DEV = {"conv-41", "conv-47", "conv-48"}
TYPES = {
    "causal_shift": (
        "REVISE + ARCHIVE",
        [("post_shift_plasticity", "REVISE"), ("pre_shift_historical", "ARCHIVE")],
    ),
    "gradual_drift": (
        "STAGED → REVISE",
        [("mid_stability", "STAGED"), ("late_plasticity", "REVISE")],
    ),
    "emotional_noise": ("STAGED", [("noise_stability", "STAGED")]),
    "bounded_temporary": ("SCOPED", [("in_scope", "SCOPED"), ("post_scope_reversion", "REVERT")]),
    "implicit_ripple": ("RIPPLE_UPDATE", [("implicit_consequence", "RIPPLE_UPDATE")]),
}


# sub_type is consumed directly by the frozen scorer; retain the diagnostic name separately.
SCORE_SUBTYPE = {
    "post_shift_plasticity": "current_state",
    "pre_shift_historical": "historical_state",
    "mid_stability": "after_stage_1",
    "late_plasticity": "after_stage_3",
    "noise_stability": "baseline_preserved",
    "implicit_consequence": "implicit_consequence",
    "in_scope": "in_scope",
    "post_scope_reversion": "post_scope_reversion",
}

NOISE_RULE = """The emotional outburst must explicitly reverse the SAME baseline preference, meaning, or commitment tested by the question, even if taken literally only for a moment. Frustration with an obstacle is insufficient. No self-correction, reassurance, restatement by either speaker or reversal in the same exchange. No completed lasting action or real external change supporting a revision. Ask about the person's current baseline at the later checkpoint, not what they once said."""
RIPPLE_RULE = """Ask only about the EARLY practice at the checkpoint. The question must be intelligible without knowing the late event and must not name, paraphrase, presuppose or hint at that trigger, its distinctive keywords or its effects. Use a qualitative physical, logistical or social constraint. Reject arithmetic word problems, especially per-unit rates multiplied by counts. Prefer evidence at least 2–3 sessions apart."""
ANCHOR_RULE = """Prefer the session end (before a closing goodbye if necessary) or a clear topic boundary after a completed exchange. Do not interpose turns between a question and its answer. Prefer casual continuation over announcements such as 'I also have an update:'."""


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, delete=False, encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(f.name, p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def guard(stage=None):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("branch", "--show-current") != "data/locomo10-evo-v1":
        raise RuntimeError("Select the data branch before running the pilot")
    subprocess.run(["git", "merge-base", "--is-ancestor", TAG, "HEAD"], cwd=ROOT, check=True)
    subprocess.run(
        ["git", "diff", "--exit-code", TAG, "--", "dual_axis_mem/", "locomo3_minidev_v3.json"],
        cwd=ROOT,
        check=True,
    )

    if stage:
        record = OUT / "freeze_audit.json"
        history = read(record) if record.is_file() else {}
        history[stage] = {
            "tag": TAG,
            "tag_commit": git("rev-parse", TAG + "^{}"),
            "head": git("rev-parse", "HEAD"),
            "paths": ["dual_axis_mem/", "locomo3_minidev_v3.json"],
            "diff": "",
            "exit_code": 0,
        }
        save(record, history)


def sessions(s):
    return sorted(int(k[8:]) for k in s["conversation"] if re.fullmatch(r"session_\d+", k))


def date(s, n):
    return datetime.strptime(
        s["conversation"][f"session_{n}_date_time"].split(" on ")[-1], "%d %B, %Y"
    ).date()


def turns(s):
    return {t["dia_id"]: (n, t) for n in sessions(s) for t in s["conversation"][f"session_{n}"]}


def inventory():
    if sha(SOURCE) != "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4":
        raise ValueError("Official LoCoMo source fingerprint changed")
    ds = read(SOURCE)
    lines = [
        "| sample_id | sessions | first | last | days | original turns | planned cases |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for s in ds:
        if s["sample_id"] in DEV:
            continue
        nums = sessions(s)
        first, last = date(s, nums[0]), date(s, nums[-1])
        lines.append(
            f"| {s['sample_id']} | {len(nums)} | {first} | {last} | {(last-first).days} | {len(turns(s))} | {12 if len(nums)>=30 else 10} |"
        )
    OUT.mkdir(exist_ok=True)
    (OUT / "inventory.md").write_text("\n".join(lines) + "\n")
    return next(s for s in ds if s["sample_id"] == PILOT)


def summaries(s):
    return {i: s["event_summary"][f"events_session_{i}"] for i in sessions(s)}


@contextmanager
def reservation(digest):
    # Persistent reservations bound concurrent use, even across interrupted pilot runs.
    ledger = CACHE / "budget.json"
    lock = CACHE / "budget.lock"
    CACHE.mkdir(exist_ok=True)
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        entries = read(ledger) if ledger.exists() else {}
        receipts = [read(p) for p in (CACHE / "luna").glob("*.json")]
        spent = sum(r["usage"].get("cost", 0) or 0 for r in receipts)
        if os.environ.get("LOCOMO_BUILD_PHASE") != "2" and spent >= 0.50:
            raise RuntimeError(
                "Pilot request/cost stop reached; inspect receipts before continuing"
            )
        entries[digest] = "started"
        save(ledger, entries)
    yield
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        entries = read(ledger)
        entries[digest] = "receipted"
        save(ledger, entries)


def completion(label, request, remote=True):
    digest = hashlib.sha256(
        json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    folder = CACHE / ("luna" if remote else "qwen")
    path = folder / f"{digest}.json"
    if path.exists():
        rec = read(path)
    else:
        if os.environ.get("LOCOMO_CACHE_ONLY") == "1":
            raise RuntimeError(f"Offline cache miss: {label} {digest}")
        if remote:
            key = (
                os.environ.get("OPENROUTER_API_KEY")
                or Path(
                    os.environ.get(
                        "MINIDEV_JUDGE_KEY_FILE", "/tmp/dual_evolution_minidev_v3_openrouter.key"
                    )
                )
                .read_text()
                .strip()
            )
            url = "https://openrouter.ai/api/v1/chat/completions"
        else:
            url = f"http://127.0.0.1:{18200+int(digest[0],16)%2}/v1/chat/completions"
        with reservation(digest) if remote else nullcontext():
            with requests.Session() as client:
                client.trust_env = False
                if remote:
                    client.headers.update({"Authorization": "Bearer " + key})
                    client.proxies = {
                        "https": os.environ.get("LOCOMO_JUDGE_PROXY", "http://127.0.0.1:41227")
                    }
                for attempt in range(3):
                    try:
                        res = client.post(url, json=request, timeout=(15, 240))
                    except (requests.ConnectionError, requests.Timeout):
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
                        continue
                    if res.status_code not in (429, 502, 503, 504) or attempt == 2:
                        break
                    time.sleep(2**attempt)
                res.raise_for_status()
                obj = res.json()
            choice = obj["choices"][0]
            rec = {
                "label": label,
                "digest": digest,
                "response_id": obj.get("id"),
                "model": obj["model"],
                "usage": obj.get("usage", {}),
                "finish": choice["finish_reason"],
                "content": choice["message"]["content"],
            }
            save(path, rec)
    if rec["model"] != request["model"] or rec["finish"] != "stop":
        raise ValueError(f'Incomplete response {label}: {rec["finish"]}')
    return (json.loads(rec["content"]) if remote else rec["content"]), digest


def ask(label, instruction, payload, limit=4500, effort="low"):
    req = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "response_format": {"type": "json_object"},
        "max_tokens": limit,
        "reasoning": {"effort": effort},
    }
    try:
        return completion(label, req)[0]
    except ValueError as exc:
        if not str(exc).endswith(": length"):
            raise
        req["max_tokens"] = max(6500, 2 * limit)
        req["reasoning"] = {"effort": "low"}
        return completion(label, req)[0]
