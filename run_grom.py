#!/usr/bin/env python
"""Run GROM with a benchmark configuration.

    python run_grom.py configs/tofu10.yaml --out checkpoints/tofu10

The YAML files under `configs/` hold the exact settings reported in the paper. Any
field can be overridden from the command line with `--set key=value`, which is meant
for pointing at local data paths rather than for tuning.
"""
import argparse
import dataclasses

import yaml

from grom import EditConfig, apply_grom, load_model, save


def parse_overrides(pairs, cfg_dict):
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        if key not in cfg_dict:
            raise SystemExit(f"unknown config key {key!r}")
        cur = cfg_dict[key]
        if isinstance(cur, bool):
            cfg_dict[key] = value.lower() in ("1", "true", "yes")
        elif isinstance(cur, int) and not isinstance(cur, bool):
            cfg_dict[key] = int(value)
        elif isinstance(cur, float):
            cfg_dict[key] = float(value)
        elif isinstance(cur, list):
            cfg_dict[key] = [int(x) if x.strip().lstrip("-").isdigit() else x.strip()
                             for x in value.split(",")]
        else:
            cfg_dict[key] = value
    return cfg_dict


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="path to a YAML config under configs/")
    ap.add_argument("--out", required=True, help="directory for the unlearned checkpoint")
    ap.add_argument("--device", default=None, help="override the config device")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override individual config fields")
    args = ap.parse_args()

    with open(args.config) as f:
        raw = yaml.safe_load(f)

    known = {f.name for f in dataclasses.fields(EditConfig)}
    unknown = set(raw) - known
    if unknown:
        raise SystemExit(f"unknown key(s) in {args.config}: {sorted(unknown)}")
    raw = parse_overrides(args.set, raw)
    if args.device:
        raw["device"] = args.device

    cfg = EditConfig(**raw)
    print(f"=== GROM: {cfg.name} ===", flush=True)
    print(f"  base={cfg.base}", flush=True)
    print(f"  layers={cfg.layers} target={cfg.target} strength={cfg.strength} "
          f"w_r={cfg.w_r} rho={cfg.rho}", flush=True)

    model, tok = load_model(cfg)
    apply_grom(cfg, model, tok)
    save(model, tok, args.out)


if __name__ == "__main__":
    main()
