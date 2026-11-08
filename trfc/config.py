import json
from pathlib import Path

BASE_FEATURES = [
    "speed_kmh", "ax_g", "ay_g", "yaw_rate_dps", "steering_angle_deg",
    "wheel_fl_kmh", "wheel_fr_kmh", "wheel_rl_kmh", "wheel_rr_kmh",
    "slip_fl", "slip_fr", "slip_rl", "slip_rr",
]
TORQUE_FEATURES = ["torque_fl_nm", "torque_fr_nm", "torque_rl_nm", "torque_rr_nm"]
FULL_FEATURES = BASE_FEATURES + TORQUE_FEATURES
UPSTREAM_COMMIT = "e49671ba9980980d10621d5d85ca84e637ddab3c"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def merge(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError("Circular config inheritance")
    seen.add(path)
    config = read_json(path)
    parent = config.pop("extends", None)
    if parent:
        config = merge(load_config(path.parent / parent, seen), config)
    # common.json is also read during inheritance; validate after features are present.
    if "features" in config:
        validate_config(config)
    return config


def validate_config(config):
    features = config["features"]
    if not features or len(features) != len(set(features)):
        raise ValueError("Features must be nonempty and unique")
    unknown = set(features) - set(FULL_FEATURES)
    if unknown:
        raise ValueError(f"Unknown/unapproved feature(s): {unknown}")
    if "speed_kmh" not in features and any(f.startswith("slip_") for f in features):
        raise ValueError("Removing speed also requires removing speed-derived slip features")
    data = config["data"]
    if data["label"] in features or data["time_column"] in features:
        raise ValueError("Label/time must not be model inputs")
    if data["seq_len"] < 2 or data["stride"] < 1 or data["sample_period_s"] <= 0 or data["time_tolerance_s"] < 0:
        raise ValueError("Invalid window/time configuration")
    model = config["model"]
    if model["d_model"] % model["nhead"] or model["d_model"] % 2:
        raise ValueError("d_model must be even and divisible by nhead")
    training = config["training"]
    if training["epochs"] < 1 or training["batch_size_per_gpu"] < 1 or training["num_workers"] < 0:
        raise ValueError("Invalid training sizes")
