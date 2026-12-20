import sys, runpy, json
sys.argv = ["x", "gpt/coursework/pv-precooling-rc", "1", "40000", "1"]
g = runpy.run_path("work/rl_precool.py", run_name="lib")
g["train"](40000)
Q, VISIT, ROWS, N = g["Q"], g["VISIT"], g["ROWS"], g["N"]
air = ROWS[0][5]; mass = air + g["P"]["initialMassOffset"]
unseen = tot = 0; acts = {}
for k in range(N):
    if g["decision"](k):
        s = g["sidx"](k, air, mass); tot += 1
        if VISIT[s] == 0: unseen += 1
        a = max(range(4), key=lambda a: Q[s][a]); acts[a] = acts.get(a, 0) + 1
        sp = g["ACTIONS"][a]
    else: sp = None
    air, mass, q = g["step"](k, air, mass, sp)
print("eval decisions", tot, "unseen", unseen, "action counts", acts)
