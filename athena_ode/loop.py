
history = []
code = None
for n in range(MAX_ITER):
    action = planner(problem, history, blueprint)
    code = coder(action, code)
    obs = executor.run(code, problem)
    reward = score(code, problem)
    diagnosis = critic(action, obs, blueprint)
    history.append({"action": action, "obs": obs,
                    "reward": reward, "diagnosis": diagnosis})

    if reward >= THRESHOLD:
        break