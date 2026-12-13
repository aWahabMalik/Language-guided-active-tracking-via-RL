import numpy as np

METRICS = ["in_view", "center_err", "loss_count", "reacquire_steps", "smoothness", "completion"]


def episode_metrics(in_view, center_err, actions, terminated, full_steps):
    # in_view, center_err, actions are per step lists, full_steps is the track length in steps
    n = len(in_view)
    # steps after an early termination count as out of view
    view = np.array(list(in_view) + [False] * max(full_steps - n, 0), dtype=bool)
    err = np.array(center_err, dtype=float)
    acts = np.array(actions)
    # a loss is an in view to out of view transition, reacquire counts steps until back in view
    losses, reacq, out_start = 0, [], None
    for k in range(1, n):
        if view[k - 1] and not view[k]:
            losses += 1
            out_start = k
        elif not view[k - 1] and view[k] and out_start is not None:
            reacq.append(k - out_start)
            out_start = None
    return {
        "in_view": float(view.mean()),
        "center_err": float(np.nanmean(err)) if np.any(~np.isnan(err)) else float("nan"),
        "loss_count": losses,
        "reacquire_steps": reacq,
        "smoothness": float(np.mean(acts[1:] != acts[:-1])) if n > 1 else 0.0,
        "completion": float(not terminated),
        "steps": n,
        "full_steps": full_steps,
    }


def summarize(rows):
    # mean over episodes, reacquire time pooled over all reacquisitions
    reacq = [r for row in rows for r in row["reacquire_steps"]]
    return {
        "episodes": len(rows),
        "in_view": float(np.mean([r["in_view"] for r in rows])),
        "center_err": float(np.nanmean([r["center_err"] for r in rows])),
        "loss_count": float(np.mean([r["loss_count"] for r in rows])),
        "reacquire_steps": float(np.mean(reacq)) if reacq else float("nan"),
        "smoothness": float(np.mean([r["smoothness"] for r in rows])),
        "completion": float(np.mean([r["completion"] for r in rows])),
    }
