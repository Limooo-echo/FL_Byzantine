"""Study dimensions and inclusion rules shared with the standalone offline index."""

SEEDS = tuple(range(45, 55))
ATTACKS = {
    "none": "Clean", "sign_flip": "Sign Flip", "whitebox_copy_norm": "Copy Norm",
    "alie": "ALIE", "min_max": "Min-Max",
}
AGGREGATORS = {
    "mean": "Mean", "median": "Median", "krum": "Krum", "bulyan": "Bulyan",
    "norm_clipping": "Norm Clipping", "centered_clipping": "Centered Clipping",
}
BUCKETED = ("median", "krum")
MODES = ("raw", "standard", "capped")
BATCHES = {"base": ("", "train01"), "additional": ("additional", "supplement01"),
           "strong_attacks": ("strong_attacks", "strong_attacks")}


def is_history(c):
    return c["attack"] == "whitebox_copy_raw" or c["momentum_beta"] != 0


def matched(c):
    """One common experimental setting, except for the three pipeline choices."""
    return (c["seed"] in SEEDS and not is_history(c)
            and c["partition_type"] == "dirichlet" and c["alpha"] == 0.1
            and c["system_mode"] == "hetero" and c["dropout_k"] == 0
            and c["num_clients"] == 30 and c["byzantine_bound"] == 6
            and c["num_rounds"] == 100 and c["batch_size"] == 64
            and c["eta_l"] == 0.05 and c["eta_s"] == 1 and c["e_ref"] == 5
            and c["norm_cap"] == 2.5 and c["step_norm"] == (c["norm_mode"] != "raw")
            and c["clip_radius_scale"] == 1 and c["clip_iterations"] == 3
            and c["attack"] in ATTACKS
            and c["num_malicious"] == (0 if c["attack"] == "none" else 6))


def is_main(c):
    """The balanced grid includes six unbucketed and two paired pipelines."""
    return (matched(c) and c["norm_mode"] == "standard"
            and ((c["bucket_size"] == 1 and c["aggregator"] in AGGREGATORS)
                 or (c["bucket_size"] == 2 and c["aggregator"] in BUCKETED)))


def is_scaling(c):
    return (matched(c) and c["bucket_size"] == 1 and c["aggregator"] == "krum"
            and c["norm_mode"] in MODES)


def design_cells():
    """Only the combinations actually scheduled, no imputation of missing cells."""
    for attack in ATTACKS:
        for agg in AGGREGATORS:
            yield "standard", 1, agg, attack
        for agg in BUCKETED:
            yield "standard", 2, agg, attack
    for attack in ("none", "sign_flip"):
        yield "raw", 1, "krum", attack
    for attack in ("none", "sign_flip", "alie", "min_max"):
        yield "capped", 1, "krum", attack
