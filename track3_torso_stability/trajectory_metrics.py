"""Track 3 running metrics matched by episode and 0.5 m/s speed bins."""

import numpy as np


DT = 0.05
SPEED_BIN_WIDTH = 0.5


def wrapped_pitch(traces):
    return np.rad2deg((traces[..., 2] + np.pi) % (2 * np.pi) - np.pi)


def upright_samples(traces, pitch, angle_limit, speed_limit, settle_steps):
    speed = traces[:, :, 0]
    angle_change = np.abs((np.diff(pitch, axis=1) + 180) % 360 - 180) / DT
    forward = (np.abs(pitch) <= angle_limit) & (speed >= speed_limit)
    paired_phase = forward[:, 1:] & forward[:, :-1]
    if settle_steps > 0:
        paired_phase[:, :settle_steps] = False
    # Sample time has both previous and current frames in the regime.
    return [
        np.column_stack((speed[ep, 1:][mask], np.abs(pitch[ep, 1:][mask]),
                         traces[ep, 1:, 3][mask], angle_change[ep][mask]))
        for ep, mask in enumerate(paired_phase)
    ]


def metrics(values, weights=None):
    if not len(values):
        return None
    if weights is None:
        pitch_p90 = np.quantile(values[:, 1], .9)
    else:
        order = np.argsort(values[:, 1])
        cdf = np.cumsum(weights[order])
        pitch_p90 = values[order[np.searchsorted(cdf, .9 * cdf[-1])], 1]
    return {
        "mean_speed_m_s": float(np.average(values[:, 0], weights=weights)),
        "pitch_abs_p90_deg": float(pitch_p90),
        "mean_action_change_l2": float(np.average(values[:, 2], weights=weights)),
        "pitch_abs_change_deg_s": float(np.average(values[:, 3], weights=weights)),
    }


def match_speed_groups(samples):
    groups = tuple(samples)
    values = {group: [] for group in groups}
    weights = {group: [] for group in groups}
    shared_episodes = 0
    for episode in zip(*samples.values(), strict=True):
        bins = [np.floor(group[:, 0] / SPEED_BIN_WIDTH).astype(int) for group in episode]
        shared_bins = sorted(set(bins[0]).intersection(*bins[1:]))
        shared_episodes += bool(shared_bins)
        for speed_bin in shared_bins:
            chunks = [group[indices == speed_bin] for group, indices in zip(episode, bins)]
            count = min(map(len, chunks))
            for name, chunk in zip(groups, chunks):
                values[name].append(chunk)
                weights[name].append(np.full(len(chunk), count / len(chunk)))
    if not shared_episodes:
        return {"paired_episodes": 0, "matched_step_mass_per_group": 0}
    combined_weights = {group: np.concatenate(weights[group]) for group in groups}
    mass = combined_weights[groups[0]].sum()
    assert all(np.isclose(group.sum(), mass) for group in combined_weights.values())
    return {
        "paired_episodes": shared_episodes,
        "matched_step_mass_per_group": round(float(mass)),
        **{group: metrics(np.concatenate(values[group]), combined_weights[group]) for group in groups},
    }


def match_speed(samples_a, samples_b):
    return match_speed_groups({"reference": samples_a, "candidate": samples_b})
