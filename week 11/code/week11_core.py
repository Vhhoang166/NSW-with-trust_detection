"""Week 11 core: the Week 10 network experiment, run ten times longer.

Standalone: nothing is imported from other weeks. The model, the networks, the
sharing rules and the trust modes are those of Week 10. What is new:
  * scores are generated in blocks of 2,000 rounds, so a long run needs little
    memory and its first 2,000 rounds are exactly the Week 10 data;
  * results are kept per trial at selected rounds, so we can show uncertainty;
  * long_run_estimates() gives what each agent's own estimate tends to when the
    number of rounds goes to infinity (its calibration sample stays fixed);
  * one_hop_ceiling() counts the pairs that can ever get a value with one hop.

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

BLOCK = 2000        # the Week 10 run length; do not change, or the first block is no longer the Week 10 data


class ScoreStream:
    """Attack actions and trust-score noise, block by block, for a list of trial numbers.

    One attack decision per malicious agent and round, seen by all its neighbors.
    Each legitimate agent has its own labeled calibration sample.
    """

    def __init__(self, network, trial_numbers, seed, calibration_size=CALIBRATION_SIZE):
        adjacency, malicious = network["adjacency"], network["malicious"]
        self.rates = network["rates"]
        self.observer, self.observed = np.nonzero(adjacency & ~malicious[:, None])
        size = len(adjacency)
        self.streams, masses = [], []
        for trial in trial_numbers:
            cal_rng, action_rng, noise_rng = map(np.random.default_rng,
                                                 np.random.SeedSequence([seed, trial]).spawn(3))
            samples = np.clip(cal_rng.normal(np.array([MEAN_NO_ATTACK, MEAN_ATTACK])[None, :, None], TRUST_SD,
                                             (size, 2, calibration_size)), 0, 1)
            masses.append([calibration_masses(*samples[i]) for i in range(size)])
            self.streams.append((action_rng, noise_rng))
        self.masses = np.array(masses)

    def next_block(self):
        """Bin index of every score in the next BLOCK rounds: [trial, pair, round]."""
        bins = np.empty((len(self.streams), len(self.observer), BLOCK), dtype=np.int8)
        for t, (action_rng, noise_rng) in enumerate(self.streams):
            actions = action_rng.random((len(self.rates), BLOCK)) < self.rates[:, None]
            noise = noise_rng.normal(size=(len(self.observer), BLOCK))
            bins[t] = bin_indices(np.clip(np.where(actions[self.observed], MEAN_ATTACK, MEAN_NO_ATTACK)
                                          + TRUST_SD * noise, 0, 1))
        return bins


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


class NetworkStep:
    """Steps 3-5 of the procedure (choose whom to listen to, update, send) for one round."""

    def __init__(self, network, epsilon=EPSILON):
        self.adjacency, self.malicious = network["adjacency"], network["malicious"]
        self.size = len(self.adjacency)
        self.epsilon = epsilon
        self.observer, self.observed = np.nonzero(self.adjacency & ~self.malicious[:, None])
        self.lie = lies(network)
        self.allowed = {rule: allowed_sources(network, kind) for rule, (kind, _) in RULES.items()}
        self.relay_allowed = allowed_sources(network, "relay")
        self.direct = self.adjacency & ~self.malicious[:, None]
        # [i, j, k]: k is a neighbor of i other than j (used by the message check)
        self.check_mask = self.adjacency[:, None, :] & ~np.eye(self.size, dtype=bool)[None, :, :]

    def keep(self, own, trust):
        mask = np.zeros(own.shape, dtype=bool)
        o, d = self.observer, self.observed
        if trust in ("detect", "check"):
            mask[:, o, d] = own[:, o, d] <= self.epsilon
        elif trust == "oracle":
            mask[:, o, d] = ~self.malicious[d]
        else:
            mask[:, o, d] = True
        return mask

    def __call__(self, own, previous, rule, trust, kept=None):
        """One round. own[t,i,k]: own estimates (nan if not observed). Returns (new beliefs, who is kept)."""
        kind, eta = RULES[rule]
        diagonal = np.arange(self.size)
        messages = np.where(self.adjacency[None], own, previous)            # legitimate senders
        messages[:, self.malicious, :] = self.lie[None, None, :]            # malicious senders lie
        messages[:, diagonal, diagonal] = np.nan                            # nobody reports on itself
        prev_defined = ~np.isnan(previous)
        trusted = self.keep(own, trust) if kept is None else kept
        if trust == "check":
            gap = np.abs(messages[:, None, :, :] - own[:, :, None, :])      # [t, i, j, k]
            usable = self.check_mask[None] & ~np.isnan(gap)
            with np.errstate(invalid="ignore"):
                mean_gap = np.where(usable, gap, 0).sum(-1) / usable.sum(-1)
            trusted = trusted & ~(mean_gap > DISCREPANCY)
        allowed = self.allowed[rule]
        if kind == "closer":
            believed_bad = np.where(prev_defined, previous > self.epsilon, False)
            dist = belief_distances(self.adjacency, believed_bad)
            allowed = self.adjacency[None, :, :, None] & (dist < np.diagonal(dist, axis1=1, axis2=2)[:, :, None, :])
        own_prev, w_msg = sharing_weights(trusted, allowed, ~np.isnan(messages), prev_defined, kind, eta,
                                          self.relay_allowed)
        self.weights = (own_prev, w_msg)            # kept so that week11_correction can trace where a value comes from
        mixed = own_prev * np.nan_to_num(previous) + np.einsum("tijk,tjk->tik", w_msg, np.nan_to_num(messages))
        new = np.where(own_prev + w_msg.sum(axis=2) > 0, mixed, np.nan)
        new = np.where(self.direct[None], own, new)                         # A4: own estimate for neighbors
        new[:, self.malicious, :] = np.nan
        new[:, diagonal, diagonal] = np.nan
        return new, trusted


def recorded_rounds(rounds):
    """Rounds at which results are saved: dense on a log scale, plus every 100th round."""
    log = np.unique(np.round(np.geomspace(1, rounds, 260)).astype(int))
    return np.unique(np.concatenate([log, np.arange(100, rounds + 1, 100)]))


def pair_masks(network):
    adjacency, malicious = network["adjacency"], network["malicious"]
    receiver = ~malicious[:, None] & ~np.eye(len(adjacency), dtype=bool)
    return dict(receiver=receiver, direct=receiver & adjacency, far=receiver & ~adjacency)


RESTART_EVERY = 100     # not tuned
FIXES = ("keep", "forget", "restart")


def simulate(network, trial_numbers, seed, rounds, combos, snapshots=()):
    """Run every (rule, trust) or (rule, trust, fix) on the same scores. All results are per trial.

    fix says what happens to old far values (rules without smoothing only, except "keep"):
      keep      Week 10: an agent that keeps no useful neighbor holds its last value;
      forget    such an agent has no value (and sends none) until it listens to someone again;
      restart   every RESTART_EVERY rounds all agents clear their far values and rebuild them from the
                neighbors they trust now. The trust scores are never cleared.
    """
    combos = [tuple(c) + ("keep",) * (3 - len(c)) for c in combos]
    if any(fix != "keep" and RULES[rule][1] != 1.0 for rule, _, fix in combos):
        raise ValueError("forget and restart are only defined for rules without smoothing.")
    if rounds % BLOCK:
        raise ValueError(f"rounds must be a multiple of {BLOCK}.")
    malicious, size = network["malicious"], len(network["adjacency"])
    stream = ScoreStream(network, trial_numbers, seed)
    step_network = NetworkStep(network)
    observer, observed = stream.observer, stream.observed
    trials, pairs = len(trial_numbers), len(observer)
    h, g = stream.masses[:, observer, 0, :], stream.masses[:, observer, 1, :]
    masks = pair_masks(network)
    honest_link = masks["direct"] & ~malicious[None, :]
    liar_link = masks["direct"] & malicious[None, :]
    record = recorded_rounds(rounds)
    where = {int(r): n for n, r in enumerate(record)}
    keys = ("accuracy", "accuracy_direct", "accuracy_far", "error_far", "undecided", "false_accuse", "miss",
            "honest_dropped", "liar_kept")
    out = {key: np.full((len(combos), trials, len(record)), np.nan) for key in keys}
    saved = np.full((len(snapshots), len(combos), trials, size, size), np.nan)
    saved_own = np.full((len(snapshots), trials, size, size), np.nan)
    beliefs = [np.full((trials, size, size), np.nan) for _ in combos]
    counts = np.zeros((trials, pairs, BIN_COUNT))
    trial_idx, pair_idx = np.arange(trials)[:, None], np.arange(pairs)[None, :]
    truth = network["rates"][None, None, :]
    good_target, bad_target = masks["receiver"] & ~malicious[None, :], masks["receiver"] & malicious[None, :]

    for step in range(rounds):
        if step % BLOCK == 0:
            bins = stream.next_block()
        counts[trial_idx, pair_idx, bins[:, :, step % BLOCK]] += 1.0
        own = np.full((trials, size, size), np.nan)
        own[:, observer, observed] = histogram_mle(counts, h, g)
        n = where.get(step + 1)
        for c, (rule, trust, fix) in enumerate(combos):
            if fix == "restart" and step and step % RESTART_EVERY == 0:
                beliefs[c] = np.full_like(beliefs[c], np.nan)
            new, trusted = step_network(own, beliefs[c], rule, trust)
            if fix == "forget":             # with eta = 1 the old value has weight only if nobody could be used
                new = np.where(masks["far"][None] & (step_network.weights[0] > 0), np.nan, new)
            beliefs[c] = new
            if n is None:
                continue
            flagged = new > EPSILON
            known = ~np.isnan(new)
            correct = known & (flagged == malicious[None, None, :])
            out["accuracy"][c, :, n] = correct[:, masks["receiver"]].mean(1)
            out["accuracy_direct"][c, :, n] = correct[:, masks["direct"]].mean(1)
            out["accuracy_far"][c, :, n] = correct[:, masks["far"]].mean(1)
            far = known[:, masks["far"]]
            out["error_far"][c, :, n] = (np.where(far, np.abs(new - truth)[:, masks["far"]], 0).sum(1)
                                         / np.where(far.any(1), far.sum(1), np.nan))
            out["undecided"][c, :, n] = (~known[:, masks["receiver"]]).mean(1)
            out["false_accuse"][c, :, n] = flagged[:, good_target].mean(1)
            out["miss"][c, :, n] = (~flagged[:, bad_target]).mean(1)
            out["honest_dropped"][c, :, n] = (~trusted[:, honest_link]).mean(1)
            out["liar_kept"][c, :, n] = trusted[:, liar_link].mean(1)
        if step + 1 in snapshots:
            s = list(snapshots).index(step + 1)
            saved[s], saved_own[s] = np.stack(beliefs), own
    return dict(rounds=record, snapshots=np.array(snapshots), beliefs=saved, own=saved_own, masses=stream.masses,
                combos=np.array([f"{r}|{t}" + ("" if fix == "keep" else f"|{fix}") for r, t, fix in combos]), **out)


# ---------------------------------------------------------------- what happens after infinitely many rounds

def long_run_estimates(network, masses):
    """Limit of the own estimates: the bin shares tend to the true mixture, the calibration error stays."""
    observer, observed = np.nonzero(network["adjacency"] & ~network["malicious"][:, None])
    p = network["rates"][observed][:, None]
    shares = (1 - p) * exact_mass(MEAN_NO_ATTACK) + p * exact_mass(MEAN_ATTACK)
    size = len(network["adjacency"])
    own = np.full((len(masses), size, size), np.nan)
    own[:, observer, observed] = histogram_mle(np.broadcast_to(shares, (len(masses),) + shares.shape),
                                               masses[:, observer, 0, :], masses[:, observer, 1, :])
    return own


def one_hop_ceiling(network):
    """Share of (agent, target) pairs that can ever get a value with the one-hop rule and honest sources."""
    adjacency, malicious = network["adjacency"], network["malicious"]
    legit = ~malicious
    helped = (adjacency[:, legit].astype(int) @ adjacency[legit].astype(int)) > 0
    receiver = pair_masks(network)["receiver"]
    return (adjacency | helped)[receiver].mean()
