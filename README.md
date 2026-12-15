# GEN_GAN_cGAN

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | FashionLetters36 object crops (Crop36), 64 px |
| Verdict | **pass** - converged |
| Metric | FD = **3.489** (reference: chance / trivial baseline = 584.4215) |
| Training loss, first 10 % → last 10 % | 1.87136 → 4.51306 |
| Compute | 0.16 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)
![samples](results/samples.png)

## Notes

steps 10000/10000, FD curve [8.1, 2.1, 1.6, 3.5], class match of generated samples 0.775 (chance 0.028)

## Method and Workshop deviations

See the docstring at the top of `code/gen.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/gen.py --model cgan
python - <<'EOF'
import json; print(json.load(open("runs/gen_cgan/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
