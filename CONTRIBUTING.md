# Contributing to BLIP-Live-MoD

We welcome documentation corrections and focused fixes through GitHub pull requests.
From the repository root, install the test dependencies and run the suite.

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests
```

For changes to modality selection, frame sampling, response parsing, or scoring,
describe the expected behavior in the pull request. If a change introduces a new
evaluation protocol, give it a distinct name and document how its results compare
with the reference protocol. [Evaluation protocols](docs/evaluation.md)

## Contributor License Agreement

Contributors must sign the [Salesforce CLA](https://cla.salesforce.com/sign-cla)
before a pull request can be accepted. You only need to sign once to contribute
to Salesforce open-source projects. Contributions are licensed under the
[project license](LICENSE.txt).

Follow our [Code of Conduct](CODE_OF_CONDUCT.md). Report security concerns using
the process in [SECURITY.md](SECURITY.md).
