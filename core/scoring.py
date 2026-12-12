"""The score: percentiles against a national peer set, four pillars, a weighted sum.

    score = sum over the pillars of (weight x pillar score)

1. Each metric becomes a percentile: the share of peer airports with the same value or
   lower, from 0 to 100. So metrics in different units (passengers, %, minutes) share a scale.
2. A pillar's score is the average percentile of its metrics.
3. The score is the weighted sum of the pillar scores. The weights come from
   config/scoring.yaml, or from the user, and always sum to 1.

Every number can be traced back: the breakdown shows each metric's raw value and
percentile, and each pillar's weight and its contribution to the score.

Run it to see the result:  python -m core.scoring
"""
import numpy as np
import pandas as pd
import yaml

from core.metrics import METRICS
from ingest.common import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "config" / "scoring.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_weights(config: dict, profile: str = "expansion", changes: dict[str, float] | None = None) -> dict[str, float]:
    """A profile's weights, with the user's changes applied, scaled to sum to 1.

    Checked in code, whatever the model sends: only known pillars, no negative weights,
    and at least one weight above 0.
    """
    if profile not in config["profiles"]:
        raise ValueError(f"Unknown profile {profile!r}. Profiles: {list(config['profiles'])}")
    weights = {**config["profiles"][profile], **(changes or {})}
    unknown = set(weights) - set(config["pillars"])
    if unknown:
        raise ValueError(f"Unknown pillars {sorted(unknown)}. Pillars: {list(config['pillars'])}")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Weights cannot be negative")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one weight must be above 0")
    return {pillar: weights.get(pillar, 0) / total for pillar in config["pillars"]}


def percentile_against(values: pd.Series, reference: pd.Series) -> pd.Series:
    """For each value, the percent of reference values at or below it (0 to 100). Missing stays missing.

    The reference is the peer set, so an airport outside it (a small one, say) is still
    placed on the national scale, and the result does not depend on which airports are being ranked.
    """
    ref = np.sort(reference.dropna().to_numpy(dtype=float))
    if len(ref) == 0:
        return pd.Series(np.nan, index=values.index)
    at_or_below = np.searchsorted(ref, values.to_numpy(dtype=float), side="right")
    return pd.Series(100 * at_or_below / len(ref), index=values.index).where(values.notna())


def pillar_scores(metrics: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every scored metric as a percentile, and every pillar as the average of its metrics' percentiles.

    The average skips a missing metric. A pillar is missing only if all its metrics are.
    """
    peers = metrics[metrics["in_peer_set"]]
    names = [name for pillar in config["pillars"].values() for name in pillar]
    percentiles = pd.DataFrame({name: percentile_against(metrics[name], peers[name]) for name in names})
    pillars = pd.DataFrame({
        pillar: percentiles[names].mean(axis=1) for pillar, names in config["pillars"].items()
    })
    return percentiles, pillars


def combine(pillars: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """The weighted sum of pillar scores, one row per airport.

    A pillar with no data is left out for that airport, the other weights are scaled up
    to sum to 1, and the airport is flagged low-confidence. Never filled with a guess or a zero.
    """
    w = pd.Series(weights)[pillars.columns]
    has_data = pillars.notna()
    weight_with_data = has_data.mul(w, axis=1).sum(axis=1)
    score = pillars.fillna(0).mul(w, axis=1).sum(axis=1) / weight_with_data.where(weight_with_data > 0)

    missing = ~has_data & (w > 0)  # a pillar with weight 0 does not count as missing
    result = pd.DataFrame({"score": score, "weight_with_data": weight_with_data})
    result["missing_pillars"] = [list(row[row].index) for _, row in missing.iterrows()]
    result["low_confidence"] = result["missing_pillars"].str.len() > 0
    return result


def score_airports(metrics: pd.DataFrame, config: dict, weights: dict[str, float]) -> pd.DataFrame:
    """Score, pillar scores, percentiles and flags for every airport, best score first.

    Columns: score, weight_with_data, missing_pillars, low_confidence,
    <pillar>_score for each pillar, <metric>_pctile for each scored metric.
    """
    percentiles, pillars = pillar_scores(metrics, config)
    scored = pd.concat(
        [combine(pillars, weights), pillars.add_suffix("_score"), percentiles.add_suffix("_pctile")], axis=1
    )
    # sort_index first, then a stable sort: airports with the same score stay in alphabetical order.
    return scored.sort_index().sort_values("score", ascending=False, kind="stable")


def breakdown(scored: pd.DataFrame, metrics: pd.DataFrame, iata: str, config: dict, weights: dict[str, float]) -> dict:
    """Where one airport's score comes from. The contributions add up to the score."""
    row = scored.loc[iata]
    pillars = []
    for pillar, names in config["pillars"].items():
        score = row[f"{pillar}_score"]
        has_data = pd.notna(score)
        weight_used = weights[pillar] / row["weight_with_data"] if has_data and row["weight_with_data"] > 0 else 0.0
        pillars.append({
            "pillar": pillar,
            "score": score if has_data else None,
            "weight": weights[pillar],
            "weight_used": weight_used,  # after scaling up for missing pillars
            "contribution": weight_used * score if has_data else None,
            "metrics": [
                {
                    "metric": name,
                    "label": METRICS[name][0],
                    "value": metrics.at[iata, name],
                    "unit": METRICS[name][1],
                    "source": METRICS[name][2],
                    "percentile": row[f"{name}_pctile"],
                }
                for name in names
            ],
        })
    return {
        "iata": iata,
        "score": row["score"],
        "low_confidence": bool(row["low_confidence"]),
        "missing_pillars": row["missing_pillars"],
        "pillars": pillars,
    }


def largest_contribution(row: pd.Series, weights: dict[str, float]) -> dict | None:
    """The pillar that adds the most points to one airport's score, as breakdown computes them:
    pillar score x weight, the weights scaled up for missing pillars. With unequal weights it is
    often not the pillar with the highest score. None when the airport has no pillar with data."""
    total = row["weight_with_data"]
    points = {pillar: weight / total * row[f"{pillar}_score"]
              for pillar, weight in weights.items() if pd.notna(row[f"{pillar}_score"]) and total > 0}
    if not points:
        return None
    pillar = max(points, key=points.get)
    return {"pillar": pillar, "points": points[pillar]}


def shifted_weights(weights: dict[str, float], pillar: str, step: float) -> dict[str, float] | None:
    """Move one pillar's weight by `step` and scale the others so the total stays 1.

    None if the move is not possible: the weight would go below 0 or above 1.
    """
    new = round(weights[pillar] + step, 9)
    rest = 1 - weights[pillar]
    if new < 0 or new > 1 or rest <= 0:
        return None
    scale = (1 - new) / rest
    return {name: new if name == pillar else weight * scale for name, weight in weights.items()}


def sensitivity(scored: pd.DataFrame, weights: dict[str, float], candidates: list[str], step: float, top_n: int) -> dict:
    """Rerun the ranking of `candidates` with each weight moved `step` up and then down.

    Reports the top N under each change, and in how many of the changes the top N stayed
    the same airports. Pillar scores do not depend on the weights, so only the sum is redone.
    """
    pillars = scored.loc[candidates, [f"{pillar}_score" for pillar in weights]]
    pillars.columns = list(weights)

    def top(w: dict[str, float]) -> list[str]:
        ranked = combine(pillars.sort_index(), w)["score"].sort_values(ascending=False, kind="stable")
        return list(ranked.dropna().index[:top_n])

    base = top(weights)
    changes = []
    for pillar in weights:
        for sign in (+1, -1):
            moved = shifted_weights(weights, pillar, sign * step)
            if moved is None:
                continue
            new_top = top(moved)
            changes.append({
                "change": f"{pillar} {'+' if sign > 0 else '-'}{step * 100:.0f} points",
                "top": new_top,
                "same_airports": set(new_top) == set(base),
                "same_order": new_top == base,
            })
    return {
        "top": base,
        "changes": changes,
        "held": sum(change["same_airports"] for change in changes),
        "tried": len(changes),
        # For each airport in the top N: in how many of the changes it is still in the top N.
        "stays_in_top": {iata: sum(iata in change["top"] for change in changes) for iata in base},
    }


if __name__ == "__main__":
    from core.metrics import airport_metrics, load_tables

    config = load_config()
    metrics = airport_metrics(load_tables(), config)
    weights = resolve_weights(config, "expansion")
    scored = score_airports(metrics, config, weights)
    peers = scored[metrics.loc[scored.index, "in_peer_set"]]
    pillar_columns = [f"{pillar}_score" for pillar in config["pillars"]]

    print("Top 10 in the peer set, equal weights:")
    print(peers[["score", *pillar_columns, "low_confidence"]].head(10).round(1).to_string())

    new_england = [i for i in peers.index if metrics.at[i, "state"] in config["regions"]["new_england"]]
    print("\nNew England, peer set only:")
    print(peers.loc[new_england, ["score", *pillar_columns, "low_confidence"]].round(1).to_string())

    check = sensitivity(scored, weights, new_england, config["sensitivity"]["step"], config["sensitivity"]["top_n"])
    print(f"\nSensitivity, New England: top 3 {check['top']} held in {check['held']} of {check['tried']} changes")
    print(f"   Changes in which each stays in the top 3: {check['stays_in_top']}")
    for change in check["changes"]:
        if not change["same_airports"]:
            print(f"   {change['change']}: {change['top']}")

    unmet_weights = resolve_weights(config, "unmet_demand")
    unmet = score_airports(metrics, config, unmet_weights)
    unmet_peers = unmet[metrics.loc[unmet.index, "in_peer_set"]]
    rank = list(unmet_peers.index).index("SFO") + 1
    print(f"\nUnmet demand: SFO scores {unmet.at['SFO', 'score']:.1f}, rank {rank} of {len(unmet_peers)}")
    for pillar in breakdown(unmet, metrics, "SFO", config, unmet_weights)["pillars"]:
        if pillar["weight"] > 0:
            print(f"   {pillar['pillar']}: score {pillar['score']:.1f} x weight {pillar['weight_used']:.2f} = {pillar['contribution']:.1f}")
            for m in pillar["metrics"]:
                print(f"      {m['label']}: {m['value']:.1f} {m['unit']} (percentile {m['percentile']:.0f})")
