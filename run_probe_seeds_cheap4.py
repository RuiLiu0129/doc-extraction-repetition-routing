"""Driver: probe schema/full-text cheap-4 + CUAD seeds 2-3 cheap-4.

Dec 14, 2026. Budget ~$8.85 expected, hard total cap $11 (watchdog kills
running legs if cumulative actual spend passes the cap; per-leg caps too).
Resume-safe: each leg script skips docs already in its output file.
Ledger: logs/probe_seeds_cheap4_spend_ledger.md (append-only).
"""
import os
import re
import subprocess
import sys
import time

ROOT = os.path.expanduser("~/workspace/goals/goal/paper3-doc-extraction")
RUNNER = os.path.expanduser(
    "~/workspace/custom-connectors/custom.openrouter/bin/run_with_key.py")
LEDGER = os.path.join(ROOT, "logs/probe_seeds_cheap4_spend_ledger.md")
TOTAL_CAP = 11.0

MODELS = {
    "qwen": "openrouter/qwen/qwen3-235b-a22b-2507",
    "mini": "openrouter/openai/gpt-5-mini",
    "flash": "openrouter/google/gemini-3-flash-preview",
    "haiku": "openrouter/anthropic/claude-haiku-4.5",
}
PREFIX = {k: v.replace("/", "_") for k, v in MODELS.items()}

# (name, argv, cap, expected_docs, out)
LEGS = []
for short, model in MODELS.items():
    for arm in ("identical", "conflicting"):
        cap = {"qwen": 0.15, "mini": 0.75, "flash": 0.65, "haiku": 1.35}[short]
        LEGS.append((f"probe-{short}-{arm}",
                     [".venv/bin/python", "src/probe_schema_fulltext.py",
                      "--run", "--arm", arm, "--model", model],
                     cap, 50,
                     f"results/{PREFIX[short]}_probe_{arm}_schema_fulltext.jsonl"))
for seed in (2, 3):
    for short, model in MODELS.items():
        cap = {"qwen": 0.30, "mini": 1.50, "flash": 1.30, "haiku": 2.70}[short]
        LEGS.append((f"seed{seed}-{short}-cuad",
                     [".venv/bin/python", "src/resume_fulltext.py",
                      "--dataset", "cuad", "--split", "test",
                      "--model", model, "--schema",
                      "--out", f"results/{PREFIX[short]}_test102_fulltext_schema_seed{seed}.jsonl"],
                     cap, 102,
                     f"results/{PREFIX[short]}_test102_fulltext_schema_seed{seed}.jsonl"))


def leg_cost(logpath):
    try:
        txt = open(logpath).read()
    except FileNotFoundError:
        return 0.0
    m = re.findall(r"total cost=\$([0-9.]+)", txt)
    if m:
        return float(m[-1])
    m = re.findall(r"\$([0-9.]+) total so far", txt)
    return float(m[-1]) if m else 0.0


def doc_count(out):
    import json
    docs = set()
    p = os.path.join(ROOT, out)
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    docs.add(json.loads(line)["doc"])
                except Exception:
                    pass
    return len(docs)


def main():
    os.chdir(ROOT)
    if not os.path.exists(LEDGER):
        with open(LEDGER, "w") as fh:
            fh.write("# Probe schema/full-text + CUAD seeds cheap-4 spend ledger\n")
            fh.write(f"started: {time.strftime('%FT%TZ', time.gmtime())}\n")
            fh.write("balance before: $13.1737 (OpenRouter credits API)\n\n")
            fh.write("| leg | cap | actual | docs | status |\n|---|---|---|---|---|\n")
    done_legs = set()
    total = 0.0
    for line in open(LEDGER):
        m = re.match(r"\| ([^|]+) \| \$[0-9.]+ \| \$([0-9.]+) \|", line)
        if m and "done" in line:
            done_legs.add(m.group(1).strip())
            total += float(m.group(2))
    print(f"seeded total ${total:.4f}, done legs: {sorted(done_legs)}", flush=True)

    todo = [l for l in LEGS if l[0] not in done_legs]
    BATCH = 4
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        procs = []
        for name, argv, cap, exp, out in batch:
            log = f"logs/probe_seeds_{name}.log"
            fh = open(log, "a")
            p = subprocess.Popen(
                ["python3", RUNNER] + argv, stdout=fh, stderr=subprocess.STDOUT,
                start_new_session=True)
            procs.append([name, cap, exp, out, log, p, fh, False])
            print(f"launched {name} cap ${cap}", flush=True)
        while any(p[5].poll() is None for p in procs):
            time.sleep(15)
            running_cost = sum(leg_cost(p[4]) for p in procs)
            for p in procs:
                if p[5].poll() is None and leg_cost(p[4]) > p[1]:
                    print(f"GUARDRAIL {p[0]} cost ${leg_cost(p[4]):.4f} > cap ${p[1]}", flush=True)
                    os.killpg(os.getpgid(p[5].pid), 9)
                    p[7] = True
            if total + running_cost > TOTAL_CAP:
                print(f"TOTAL CAP ${TOTAL_CAP} exceeded "
                      f"(${total + running_cost:.4f}) — killing batch", flush=True)
                for p in procs:
                    if p[5].poll() is None:
                        os.killpg(os.getpgid(p[5].pid), 9)
                        p[7] = True
                break
        for name, cap, exp, out, log, p, fh, tripped in procs:
            p.wait()
            fh.close()
            actual = leg_cost(log)
            nd = doc_count(out)
            status = "GUARDRAIL-TRIPPED" if tripped else (
                "done" if nd >= exp - 2 else f"INCOMPLETE docs={nd}/{exp}")
            if p.returncode not in (0, None) and not tripped and nd < exp - 2:
                status += f" ec={p.returncode}"
            total += actual
            print(f"{name}: actual ${actual:.4f} docs {nd}/{exp} {status} "
                  f"cumulative ${total:.4f}", flush=True)
            with open(LEDGER, "a") as lf:
                lf.write(f"| {name} | ${cap:.2f} | ${actual:.4f} | "
                         f"{nd}/{exp} | {status} |\n")
            if tripped or total > TOTAL_CAP:
                print("STOPPED: cap breach", flush=True)
                return 1
    print(f"ALL LEGS COMPLETE. Total spend ${total:.4f} (cap ${TOTAL_CAP})")
    with open(LEDGER, "a") as lf:
        lf.write(f"\nALL LEGS COMPLETE. Total spend: ${total:.4f}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
