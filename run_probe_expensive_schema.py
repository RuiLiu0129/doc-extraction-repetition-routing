"""Driver: probe schema/full-text expensive-3 (Dec 14, 2026).

Same protocol as cheap-4 probe (src/probe_schema_fulltext.py): schema
prompt, full text, same 50 docs, identical+conflicting arms.
Budget ~$15 expected, hard total cap $18 (watchdog). Resume-safe.
Ledger: logs/probe_expensive_schema_spend_ledger.md (append-only).
"""
import os
import re
import subprocess
import sys
import time

ROOT = os.path.expanduser("~/workspace/goals/goal/paper3-doc-extraction")
RUNNER = os.path.expanduser(
    "~/workspace/custom-connectors/custom.openrouter/bin/run_with_key.py")
LEDGER = os.path.join(ROOT, "logs/probe_expensive_schema_spend_ledger.md")
TOTAL_CAP = 18.0

MODELS = {
    "sonnet": "openrouter/anthropic/claude-sonnet-4.5",
    "gpt5": "openrouter/openai/gpt-5",
    "gemini": "openrouter/google/gemini-3.1-pro-preview",
}
PREFIX = {k: v.replace("/", "_") for k, v in MODELS.items()}
CAPS = {"sonnet": 2.60, "gpt5": 3.00, "gemini": 3.90}

LEGS = []
for short, model in MODELS.items():
    for arm in ("identical", "conflicting"):
        LEGS.append((f"probe-{short}-{arm}",
                     [".venv/bin/python", "src/probe_schema_fulltext.py",
                      "--run", "--arm", arm, "--model", model],
                     CAPS[short], 50,
                     f"results/{PREFIX[short]}_probe_{arm}_schema_fulltext.jsonl"))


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
            fh.write("# Probe schema/full-text expensive-3 spend ledger\n")
            fh.write(f"started: {time.strftime('%FT%TZ', time.gmtime())}\n")
            fh.write("balance before: $25.4793 (OpenRouter credits API)\n\n")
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
    BATCH = 3
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        procs = []
        for name, argv, cap, exp, out in batch:
            log = f"logs/probe_exp_schema_{name}.log"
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
