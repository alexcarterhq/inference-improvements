# Contributing

Fork the repository, create a branch and open a pull request against `main`. Keep each new experiment in its own folder. Include the baseline, a command that reproduces the comparison and an example where the method loses accuracy or speed.

For the clustered attention experiment, run these commands from the repository root with Python 3.10 or later.

```sh
cd fixed-memory-clustered-attention
python3 -B -m unittest -v
python3 -B constant_attention.py
```

Include the results in your pull request. For timing claims, report the model, hardware, precision, context length, batch size and baseline. Separate prompt processing from decoding.

Use synthetic or redistributable test data. Keep private prompts, credentials, model weights and raw logs out of commits and pull requests. Follow the [security policy](SECURITY.md) to report a vulnerability.

## Reviewing changes

Inspect the full diff before approving a workflow run from a fork. Check the test code and imported modules as well as workflow files. Use GitHub-hosted runners for pull requests. Keep test jobs read-only, pin actions to a full commit hash and leave secrets out of the workflow.
