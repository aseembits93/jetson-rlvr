# Harbor task verification and evaluation on Jetson

**The supported model workflow is T4 training → frozen Jetson evaluation.**
Use the [workflow guide](../../experiments/duration/README.md) for model setup,
training, checkpoint selection and transfer, and paired base-versus-RL evaluation.
Jetson training is retired. The old qualification → 36-group Jetson training →
144-episode evaluation recipe is no longer a supported workflow.

The three standalone Harbor packages remain available for verifier controls and
agent evaluation on Jetson. The published RL gain comes from a separate, shorter
generated repair suite; improvement across all three full Harbor tasks has not
been established.

## Task contracts

| Task | Semantics | Edge cases |
|---|---|---|
| `masked-row-argmax` | Return the first maximum column where `y > 0`, or −1 if none qualify. | Negative values, ties, empty masks, row boundaries |
| `row-prefix-max` | Return the inclusive maximum from column zero through each column in the same row. | All-negative rows, inclusive endpoints, new maxima, independent rows |
| `masked-cumsum` | Return the inclusive sum of values whose binary mask is 1; excluded positions still receive the accumulated sum. | Empty masks, fractional and negative values, inclusive endpoints, independent rows |

The agent may edit only the marked kernel body. The fixed scaffold supplies
allocation, launch code and I/O. The protected verifier scores all 24 cases
across three equally weighted families. Policy violations score zero;
infrastructure failures abort without a reward. There is no speed or binary bonus.

The [task generator](environments.py), independent references and historical
qualification helpers remain available for inspection. The study's
[short-action generator](../learning/tasks.py) defines its separate train,
development and test programs.

## Run the packages on Jetson

Use an idle 8 GB Orin Nano with JetPack 6.2 / L4T R36.4.7, CUDA 12.6 and SM87.
Install Docker with the NVIDIA container runtime, grant your account Docker
access, and install [uv](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root:

```bash
bash rlvr/bootstrap_harbor.sh "$PWD/.venv-harbor"
PYTHONPATH=. .venv-harbor/bin/harbor run --path tasks --agent oracle \
  --env rlvr.harbor_environment:JetsonDockerEnvironment \
  --n-concurrent 1 --job-name repair-oracle
```

All three oracle rewards should be 1.0. Use fresh job names for subsequent runs.
An oracle run validates the packages; it is not a model-improvement result.
The [package documentation](../../tasks/README.md) describes input seeds,
protected grading and regeneration.

For the base-versus-RL comparison, prepare the Jetson policy environment and
transfer the T4-selected adapter using the workflow guide. Both policies must
receive equal harness, token, action and sampling budgets and paired input seeds.
Historical test results are now public; new improvement claims need fresh splits.

## Development checks

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m unittest discover -s rlvr/tests -v
.venv/bin/ruff check rlvr
.venv/bin/ruff format --check rlvr
python3 -m rlvr.repair.packages --check
python3 -m rlvr.tests.validate_contracts --output artifacts/native-controls.json
```

The native validator requires a C++ compiler. CPU checks complement the Jetson
CUDA verifier controls and T4-to-Jetson runtime validation.
