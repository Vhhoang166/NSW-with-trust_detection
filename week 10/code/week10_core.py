"""Week 10 core: trust-based estimation on a network with malicious agents.

Standalone: nothing is imported from other weeks. The trust-score model,
histogram bins and histogram MLE are the same as Weeks 8-9.

Setting (last meeting, after the Week 9 report; whiteboard):
  * Undirected graph of legitimate (T) and malicious (M) agents. An edge means
    the two agents can talk AND can observe each other.
  * A1  every agent knows the graph, but not who is malicious;
  * A2  the legitimate agents are connected among themselves;
  * A3  every malicious agent has at least one legitimate neighbor;
  * A4  if agent i observes agent k directly, i uses only its own estimate of
        k (no estimates from other agents, legitimate or malicious).
  * Every legitimate agent estimates the attack rate of every other agent.
    For non-neighbors it uses what its neighbors send. It ignores a neighbor
    whose own estimated attack rate is above epsilon (W_ij = 0).

Array convention: trial, agent i (receiver / estimator), agent j (sender), agent k (target).
"""

import math

import numpy as np


MEAN_NO_ATTACK, MEAN_ATTACK, TRUST_SD = 0.63, 0.52, 0.14
EDGES = np.linspace(0, 1, 33)
BIN_COUNT = len(EDGES) + 1
CALIBRATION_SIZE, SMOOTHING = 4000, 0.5
EPSILON = 0.05
DISCREPANCY = 0.20      # message check: mean gap between a neighbor's reports and my own direct estimates
LIE_ABOUT_LEGIT, LIE_ABOUT_MALICIOUS = 0.5, 0.0

# Sharing rules for targets an agent does NOT observe directly: (kind, eta).
#   one_hop        Week 8 style: average what direct observers among my neighbors
#                  report this round; nothing is kept for the next round.
#   relay          neighbors forward their current value (direct estimate or
#                  their own belief); eta = 1 means no smoothing.
#   relay_smooth   same, but mix with my previous value: (1-eta) old + eta new.
#   relay_closer   our idea: listen only to neighbors that are closer to the
#                  target in the known graph, measured on paths that avoid the
#                  agents I currently believe are malicious (falls back to all
#                  kept neighbors).
RULES = {
    "one_hop": ("one_hop", 1.0),
    "relay": ("relay", 1.0),
    "relay_smooth_0.05": ("relay", 0.05),
    "relay_closer": ("closer", 1.0),
}
TRUSTS = ("detect", "check", "oracle", "none")


# ---------------------------------------------------------------- histogram model (as Weeks 8-9)

def bin_indices(scores):
    scores = np.asarray(scores)
    interior = np.clip(np.searchsorted(EDGES, scores, side="right") - 1, 0, len(EDGES) - 2) + 1
    return np.where(scores == 0, 0, np.where(scores == 1, len(EDGES), interior))


def histogram_mass(samples):
    counts = np.bincount(bin_indices(samples), minlength=BIN_COUNT)
    return (counts + SMOOTHING) / (len(samples) + SMOOTHING * BIN_COUNT)


def calibration_masses(calibration_h, calibration_g):
    cdfs = [np.cumsum(np.bincount(bin_indices(s), minlength=BIN_COUNT)) / len(s)
            for s in (calibration_h, calibration_g)]
    uncertainty = sum(np.sqrt(np.log(4 / 0.01) / (2 * len(s))) for s in (calibration_h, calibration_g))
    if np.max(np.abs(cdfs[0] - cdfs[1])) <= uncertainty:
        raise ValueError("Calibration does not support separation of H and G.")
    return np.stack([histogram_mass(calibration_h), histogram_mass(calibration_g)])


def exact_mass(mean, sd=TRUST_SD):
    phi = np.array([0.5 * (1 + math.erf((edge - mean) / (sd * math.sqrt(2)))) for edge in EDGES])
    return np.concatenate([[phi[0]], np.diff(phi), [1 - phi[-1]]])


def histogram_mle(counts, no_attack_mass, attack_mass):
    """argmax_r sum_b c_b log((1-r) h_b + r g_b) on [0,1] by bisection (Week 8)."""
    difference = attack_mass - no_attack_mass

    def score(weight):
        return np.sum(counts * difference / (no_attack_mass + weight[..., None] * difference), axis=-1)

    lower = np.zeros(counts.shape[:-1])
    upper = np.ones_like(lower)
    at_zero, at_one = score(lower) <= 0, score(upper) >= 0
    for _ in range(40):
        middle = (lower + upper) / 2
        increasing = score(middle) > 0
        lower = np.where(increasing, middle, lower)
        upper = np.where(increasing, upper, middle)
    return np.where(at_zero, 0.0, np.where(at_one, 1.0, (lower + upper) / 2))


# ---------------------------------------------------------------- networks

def make_network(name, legit, malicious, edges, rates, positions):
    labels = list(legit) + list(malicious)
    index = {label: i for i, label in enumerate(labels)}
    size = len(labels)
    adjacency = np.zeros((size, size), dtype=bool)
    for a, b in edges:
        adjacency[index[a], index[b]] = adjacency[index[b], index[a]] = True
    is_malicious = np.array([label in malicious for label in labels])
    rate = np.zeros(size)
    for label, value in rates.items():
        rate[index[label]] = value
    network = dict(name=name, labels=labels, adjacency=adjacency, malicious=is_malicious,
                   rates=rate, positions=np.array([positions[label] for label in labels], dtype=float))
    check_assumptions(network)
    return network


def connected(adjacency):
    if len(adjacency) == 0:
        return True
    seen = np.zeros(len(adjacency), dtype=bool)
    seen[0] = True
    for _ in range(len(adjacency)):
        seen = seen | (adjacency[seen].any(axis=0))
    return bool(seen.all())


def check_assumptions(network):
    """A2 and A3 from the meeting, plus a simple undirected graph."""
    adjacency, malicious = network["adjacency"], network["malicious"]
    if not (adjacency == adjacency.T).all() or adjacency.diagonal().any():
        raise ValueError("The graph must be undirected and without self-loops.")
    legit = ~malicious
    if legit.sum() < 2 or not connected(adjacency[np.ix_(legit, legit)]):
        raise ValueError("A2 fails: legitimate agents must be connected among themselves.")
    if malicious.any() and not adjacency[np.ix_(malicious, legit)].any(axis=1).all():
        raise ValueError("A3 fails: every malicious agent needs a legitimate neighbor.")
    if (network["rates"][legit] != 0).any():
        raise ValueError("Legitimate agents never attack.")


def distances(adjacency):
    """Hop distance in the known graph (A1); inf if unreachable."""
    size = len(adjacency)
    dist = np.full((size, size), np.inf)
    np.fill_diagonal(dist, 0)
    frontier = np.eye(size, dtype=bool)
    reached = frontier.copy()
    for hop in range(1, size):
        frontier = (frontier.astype(int) @ adjacency.astype(int) > 0) & ~reached
        if not frontier.any():
            break
        dist[frontier] = hop
        reached |= frontier
    return dist


def whiteboard_network():
    """Network A: small network in the spirit of the whiteboard sketch (edges are our choice)."""
    legit = ["T1", "T2", "T3", "T4"]
    malicious = ["M1", "M2", "M3", "M4", "M5"]
    edges = [("T1", "T2"), ("T1", "T3"), ("T3", "T4"),
             ("T2", "M1"), ("T2", "M2"), ("T1", "M3"), ("T3", "M4"), ("T3", "M5"), ("T4", "M5"),
             ("M1", "M2"), ("M4", "M5")]
    rates = {"M1": 0.10, "M2": 0.20, "M3": 0.30, "M4": 0.40, "M5": 0.50}
    positions = {"T1": (0, 0), "T2": (1.3, 1.1), "T3": (-0.2, -1.4), "T4": (1.3, -2.3),
                 "M1": (1.0, 2.5), "M2": (2.6, 1.6), "M3": (-1.6, 0.6), "M4": (-1.7, -2.1), "M5": (0.0, -3.0)}
    return make_network("A_whiteboard", legit, malicious, edges, rates, positions)


def ring_network():
    """Network B: eight legitimate agents in a ring (long paths) and four malicious agents."""
    legit = [f"T{i}" for i in range(1, 9)]
    malicious = ["M1", "M2", "M3", "M4"]
    edges = [(legit[i], legit[(i + 1) % 8]) for i in range(8)]
    edges += [("M1", "T1"), ("M1", "T2"), ("M2", "T3"), ("M3", "T5"), ("M3", "T6"), ("M4", "T7"),
              ("M1", "M3"), ("M2", "M4")]
    rates = {"M1": 0.10, "M2": 0.20, "M3": 0.30, "M4": 0.40}
    positions = {label: (math.cos(math.pi / 2 - 2 * math.pi * i / 8), math.sin(math.pi / 2 - 2 * math.pi * i / 8))
                 for i, label in enumerate(legit)}
    for label, (a, b) in {"M1": ("T1", "T2"), "M2": ("T3", "T4"), "M3": ("T5", "T6"), "M4": ("T7", "T8")}.items():
        x, y = (np.array(positions[a]) + np.array(positions[b])) / 2
        norm = math.hypot(x, y)
        positions[label] = (1.6 * x / norm, 1.6 * y / norm)
    return make_network("B_ring", legit, malicious, edges, rates, positions)


def random_network(seed=7):
    """Network C: random graph with 12 legitimate and 6 malicious agents (A2, A3 enforced)."""
    rng = np.random.default_rng(seed)
    legit = [f"T{i}" for i in range(1, 13)]
    malicious = [f"M{i}" for i in range(1, 7)]
    while True:
        edges = []
        for a in range(12):
            for b in range(a + 1, 12):
                if rng.random() < 0.22:
                    edges.append((legit[a], legit[b]))
        for m in malicious:
            for target in rng.choice(12, size=rng.integers(1, 4), replace=False):
                edges.append((m, legit[target]))
        for a in range(6):
            for b in range(a + 1, 6):
                if rng.random() < 0.3:
                    edges.append((malicious[a], malicious[b]))
        rates = dict(zip(malicious, (0.08, 0.10, 0.20, 0.30, 0.40, 0.50)))
        angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        positions = {label: (math.cos(a), math.sin(a)) for label, a in zip(legit, angle)}
        positions.update({label: (1.75 * math.cos(a), 1.75 * math.sin(a))
                          for label, a in zip(malicious, np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3)})
        try:
            return make_network("C_random", legit, malicious, edges, rates, positions)
        except ValueError:
            continue


# ---------------------------------------------------------------- simulation

def generate(network, schedule, trials, seed):
    """Attack actions, trust-score noise and per-agent calibration for every trial.

    schedule: (agents, rounds) attack probability p_k(t); zero for legitimate agents.
    One attack decision per agent and round, seen by all its neighbors (as Week 8).
    Each legitimate agent has its own labeled calibration sample.
    """
    adjacency, malicious = network["adjacency"], network["malicious"]
    observer, observed = np.nonzero(adjacency & ~malicious[:, None])
    size, rounds = schedule.shape
    if (schedule[~malicious] != 0).any():
        raise ValueError("Legitimate agents never attack.")
    actions = np.empty((trials, size, rounds), dtype=bool)
    noise = np.empty((trials, len(observer), rounds))
    masses = np.empty((trials, size, 2, BIN_COUNT))
    for trial in range(trials):
        cal_rng, action_rng, noise_rng = map(np.random.default_rng,
                                             np.random.SeedSequence([seed, trial]).spawn(3))
        samples = np.clip(cal_rng.normal(np.array([MEAN_NO_ATTACK, MEAN_ATTACK])[None, :, None], TRUST_SD,
                                         (size, 2, CALIBRATION_SIZE)), 0, 1)
        masses[trial] = [calibration_masses(*samples[i]) for i in range(size)]
        actions[trial] = action_rng.random((size, rounds)) < schedule
        noise[trial] = noise_rng.normal(size=(len(observer), rounds))
    return dict(actions=actions, noise=noise, masses=masses, observer=observer, observed=observed,
                schedule=schedule)


def lies(network):
    """What a malicious agent reports about each target: frame honest agents, cover malicious ones."""
    return np.where(network["malicious"], LIE_ABOUT_MALICIOUS, LIE_ABOUT_LEGIT)


def allowed_sources(network, kind):
    """allowed[i, j, k]: may legitimate agent i use neighbor j's message about target k?"""
    adjacency = network["adjacency"]
    dist = distances(adjacency)
    neighbor = adjacency[:, :, None]
    if kind == "one_hop":
        return neighbor & adjacency[None, :, :]             # j must observe k directly (known from A1)
    if kind == "relay":
        return np.broadcast_to(neighbor, (len(adjacency),) * 3).copy()
    if kind == "closer":
        return neighbor & (dist[None, :, :] < dist[:, None, :])
    raise ValueError(kind)


def belief_distances(adjacency, blocked):
    """dist[t, i, n, k]: hops from n to k in agent i's view, never passing THROUGH an agent that
    i currently believes is malicious (blocked[t, i, a]); such agents can still be an endpoint."""
    trials, size = blocked.shape[:2]
    a = adjacency.astype(np.float32)
    eye = np.eye(size, dtype=bool)
    reached = np.broadcast_to(eye, (trials, size, size, size)).copy()     # [t, i, k(source), n]
    frontier = reached.copy()
    dist = np.where(reached, 0.0, np.inf).astype(np.float32)
    passable = ~blocked[:, :, None, :] | eye[None, None]                    # the source k is always expanded
    for hop in range(1, size):
        expand = (frontier & passable).astype(np.float32)
        frontier = ((expand.reshape(-1, size) @ a).reshape(frontier.shape) > 0) & ~reached
        if not frontier.any():
            break
        dist[frontier] = hop
        reached |= frontier
    return dist.transpose(0, 1, 3, 2)


def sharing_weights(keep, allowed, defined, previous_defined, kind, eta, fallback=None):
    """Weights for one round, for every legitimate receiver i and non-observed target k.

    Returns (w_own_prev[t,i,k], w_msg[t,i,j,k]); they sum to 1 where a value exists.
    keep[t,i,j]: i still trusts neighbor j. defined[t,j,k]: j sends a value about k.
    """
    if allowed.ndim == 3:
        allowed = allowed[None]
    sources = keep[:, :, :, None] & allowed & defined[:, None, :, :]
    if kind == "closer":
        empty = ~sources.any(axis=2, keepdims=True)
        sources = np.where(empty, keep[:, :, :, None] & fallback[None] & defined[:, None, :, :], sources)
    count = sources.sum(axis=2)
    has_new = count > 0
    if kind == "one_hop":
        step = np.where(has_new, 1.0, 0.0)
        own_prev = np.zeros_like(step)
    else:
        step = np.where(has_new, np.where(previous_defined, eta, 1.0), 0.0)
        own_prev = np.where(previous_defined, 1.0 - step, 0.0)
    w_msg = sources * (step / np.maximum(count, 1))[:, :, None, :]
    return own_prev, w_msg


def simulate(network, data, rules=tuple(RULES), trusts=TRUSTS, forget=1.0, epsilon=EPSILON,
             trajectory=False, example_agent=None, example_rounds=(), exact_inputs=False):
    """Run every (rule, trust) pair round by round on the same data.

    trust 'detect': i ignores neighbor j when its own estimate r_ij > epsilon (rechecked every round);
          'check':  as 'detect', and also ignores j when j's reports about agents that i observes
                    directly differ from i's own estimates by more than DISCREPANCY on average;
          'oracle': i ignores exactly the malicious neighbors (best case, for comparison);
          'none':   i listens to every neighbor.
    forget: counts are multiplied by this factor every round (1 = keep all history).
    exact_inputs: direct observers use and send the TRUE rate of each neighbor instead of the MLE.
          Who is kept (detect) is still decided by the MLE, so the trust decisions are the same as in
          the normal run on the same data; only the values that flow through the network change.
          This isolates the error added by the network (consensus) from the statistical error.
    Labels are fixed: an agent is "malicious" if it is one of the M agents, whatever epsilon is.
          epsilon is only the decision threshold.
    """
    adjacency, malicious = network["adjacency"], network["malicious"]
    legit = ~malicious
    size = len(adjacency)
    schedule = data["schedule"]
    trials, pairs, rounds = data["noise"].shape
    observer, observed = data["observer"], data["observed"]
    h = data["masses"][:, observer, 0, :]
    g = data["masses"][:, observer, 1, :]
    lie = lies(network)
    combos = [(rule, trust) for rule in rules for trust in trusts]
    allowed = {rule: allowed_sources(network, RULES[rule][0]) for rule in rules}
    relay_allowed = allowed_sources(network, "relay")
    direct = adjacency & legit[:, None]
    receiver = np.broadcast_to(legit[:, None], (size, size)) & ~np.eye(size, dtype=bool)
    relayed = receiver & ~adjacency
    malicious_target = np.broadcast_to(malicious[None, :], (size, size))
    observer_of = adjacency & legit[:, None]                      # [j, k]: legit j observes k

    counts = np.zeros((trials, pairs, BIN_COUNT))
    beliefs = {combo: np.full((trials, size, size), np.nan) for combo in combos}
    keys = ("mae_direct_legit", "mae_direct_mal", "mae_relay_legit", "mae_relay_mal", "coverage_relay",
            "consensus_part", "accuracy", "accuracy_direct", "accuracy_relay", "false_accuse", "miss",
            "undecided", "spread_legit", "spread_mal")
    out = {key: np.full((len(combos), rounds), np.nan) for key in keys}
    flag_fraction = np.full((len(combos), size, rounds), np.nan)
    stat_part = np.full(rounds, np.nan)
    for key in ("honest_dropped", "liar_kept"):
        out[key] = np.full((len(combos), rounds), np.nan)
    neighbor_honest = direct & ~malicious[None, :]
    neighbor_liar = direct & malicious[None, :]
    check_mask = adjacency[:, None, :] & ~np.eye(size, dtype=bool)[None, :, :]   # [i, j, k]: k my neighbor, k != j
    paths = np.full((len(combos), size, size, rounds), np.nan, dtype=np.float32) if trajectory else None
    keep_path = np.zeros((size, size, rounds), dtype=bool) if trajectory else None
    examples = {}
    final = np.full((len(combos), trials, size, size), np.nan)
    trial_idx = np.arange(trials)[:, None]
    pair_idx = np.arange(pairs)[None, :]

    for step in range(rounds):
        truth = schedule[:, step]
        scores = np.clip(np.where(data["actions"][:, observed, step], MEAN_ATTACK, MEAN_NO_ATTACK)
                         + TRUST_SD * data["noise"][:, :, step], 0, 1)
        counts *= forget
        counts[trial_idx, pair_idx, bin_indices(scores)] += 1.0
        own = np.full((trials, size, size), np.nan)
        own[:, observer, observed] = histogram_mle(counts, h, g)
        value = own
        if exact_inputs:
            value = own.copy()
            value[:, observer, observed] = truth[observed][None, :]

        keep = {}
        for trust in trusts:
            mask = np.zeros((trials, size, size), dtype=bool)
            if trust in ("detect", "check"):
                mask[:, observer, observed] = own[:, observer, observed] <= epsilon
            elif trust == "oracle":
                mask[:, observer, observed] = ~malicious[observed]
            else:
                mask[:, observer, observed] = True
            keep[trust] = mask

        # Statistical part: average of the legitimate direct observers' estimates of each target.
        with np.errstate(invalid="ignore"):
            observer_mean = (np.where(observer_of[None], value, 0).sum(1) / observer_of.sum(0))
        stat_part[step] = np.abs(observer_mean - truth)[:, None, :].repeat(size, 1)[:, relayed].mean()

        for index, combo in enumerate(combos):
            rule, trust = combo
            kind, eta = RULES[rule]
            previous = beliefs[combo]
            messages = np.where(adjacency[None], value, previous)          # legitimate senders
            messages[:, malicious, :] = lie[None, None, :]                  # malicious senders lie
            messages[:, np.arange(size), np.arange(size)] = np.nan          # nobody reports on itself
            defined = ~np.isnan(messages)
            prev_defined = ~np.isnan(previous)
            trusted = keep[trust]
            if trust == "check":
                gap = np.abs(messages[:, None, :, :] - own[:, :, None, :])          # [t, i, j, k]
                usable = check_mask[None] & ~np.isnan(gap)
                with np.errstate(invalid="ignore"):
                    mean_gap = np.where(usable, gap, 0).sum(-1) / usable.sum(-1)
                trusted = trusted & ~(mean_gap > DISCREPANCY)
            out["honest_dropped"][index, step] = (~trusted[:, neighbor_honest]).mean()
            out["liar_kept"][index, step] = trusted[:, neighbor_liar].mean() if neighbor_liar.any() else np.nan
            if trajectory and trust == "detect" and rule == rules[0]:
                keep_path[..., step] = trusted[0]
            rule_allowed = allowed[rule]
            if kind == "closer":
                believed_bad = np.where(np.isnan(previous), False, previous > epsilon)
                dist = belief_distances(adjacency, believed_bad)
                rule_allowed = adjacency[None, :, :, None] & (dist < np.diagonal(dist, axis1=1, axis2=2)[:, :, None, :])
            own_prev, w_msg = sharing_weights(trusted, rule_allowed, defined, prev_defined, kind, eta,
                                              relay_allowed)
            # A4: for a target i observes directly, weight 1 on i's own new estimate and 0 on everything else.
            w_own = np.broadcast_to(direct[None], own_prev.shape).astype(float)
            own_prev = np.where(direct[None], 0.0, own_prev)
            w_msg = np.where(direct[None, :, None, :], 0.0, w_msg)
            mixed = (w_own * np.nan_to_num(value) + own_prev * np.nan_to_num(previous)
                     + np.einsum("tijk,tjk->tik", w_msg, np.nan_to_num(messages)))
            total = w_own + own_prev + w_msg.sum(axis=2)
            new = np.where(total > 0, mixed, np.nan)
            new[:, malicious, :] = np.nan
            new[:, np.arange(size), np.arange(size)] = np.nan
            beliefs[combo] = new

            if example_agent is not None and (step + 1) in example_rounds:
                examples[(rule, trust, step + 1)] = dict(w_own=w_own[0, example_agent],
                                                         own_prev=own_prev[0, example_agent],
                                                         w_msg=w_msg[0, example_agent],
                                                         keep=trusted[0, example_agent],
                                                         value=new[0, example_agent],
                                                         own=own[0, example_agent])
            error = np.abs(new - truth[None, None, :])
            flagged = new > epsilon
            is_bad = malicious
            correct = ~np.isnan(new) & (flagged == is_bad[None, None, :])
            with np.errstate(invalid="ignore"), _quiet():
                out["mae_direct_legit"][index, step] = np.nanmean(error[:, direct & ~malicious_target])
                out["mae_direct_mal"][index, step] = np.nanmean(error[:, direct & malicious_target])
                out["mae_relay_legit"][index, step] = np.nanmean(error[:, relayed & ~malicious_target])
                out["mae_relay_mal"][index, step] = np.nanmean(error[:, relayed & malicious_target])
                out["coverage_relay"][index, step] = (~np.isnan(new[:, relayed])).mean()
                out["consensus_part"][index, step] = np.nanmean(
                    np.abs(new - observer_mean[:, None, :])[:, relayed])
                out["accuracy"][index, step] = correct[:, receiver].mean()
                out["accuracy_direct"][index, step] = correct[:, direct].mean()
                out["accuracy_relay"][index, step] = correct[:, relayed].mean()
                bad_target = receiver & is_bad[None, :]
                good_target = receiver & ~is_bad[None, :]
                out["false_accuse"][index, step] = (flagged[:, good_target]).mean() if good_target.any() else np.nan
                out["miss"][index, step] = (~flagged[:, bad_target]).mean() if bad_target.any() else np.nan
                out["undecided"][index, step] = np.isnan(new[:, receiver]).mean()
                spread = np.nanmax(np.where(receiver[None], new, np.nan), axis=1) - \
                    np.nanmin(np.where(receiver[None], new, np.nan), axis=1)
                out["spread_legit"][index, step] = np.nanmean(spread[:, ~malicious])
                out["spread_mal"][index, step] = np.nanmean(spread[:, malicious])
                flag_fraction[index, :, step] = np.where(receiver[None], flagged, False).sum(1).mean(0) \
                    / receiver.sum(0).clip(1)
            if trajectory:
                paths[index, ..., step] = new[0]
            if step == rounds - 1:
                final[index] = new
    result = dict(combos=np.array([f"{r}|{t}" for r, t in combos]), final=final, flag_fraction=flag_fraction,
                  stat_part=stat_part, schedule=schedule, **out,
                  trusts=np.array(trusts))
    if trajectory:
        result.update(paths=paths, keep_path=keep_path)
    return result, examples


class _quiet:
    def __enter__(self):
        import warnings
        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._catch.__exit__(*exc)
