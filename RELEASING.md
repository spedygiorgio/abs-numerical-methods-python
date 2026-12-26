# How to publish a version

The workflow `publish.yml` builds the files, tests them and uploads them to [PyPI](https://pypi.org). It starts when a
GitHub release is published. No password or token is needed: PyPI recognises this repository.

## Only the first time

1. On PyPI, verify the e-mail address and turn on two-factor authentication
   (<https://pypi.org/manage/account/>).
2. On <https://pypi.org/manage/account/publishing/>, under "Add a new pending publisher", tab "GitHub", write exactly:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `abspack` |
   | Owner | `spedygiorgio` |
   | Repository name | `abs-numerical-methods-python` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   This does not reserve the name: the project is created by the first upload.

## Every version

1. The C++ library in `core/` is at the tag of a published version (README, "Building").
2. `version` in `pyproject.toml` is the new number, `X.Y.Z`, the same as that of the C++ library and of the R package, and `CHANGELOG.md` has its section.
3. The workflow `package` is green on `main` for all the systems.
4. On GitHub: Releases, "Draft a new release", new tag `X.Y.Z` (without "v") on `main`, the section of `CHANGELOG.md`
   as text, "Publish release".
5. Follow the workflow `publish` under "Actions". If the tag and the version differ, or a test fails, nothing is
   uploaded. If GitHub cancels the macOS job for lack of machines, press "Re-run failed jobs".
6. In a new environment: `pip install abspack`, then `python -c "import abspack; print(abspack.__version__)"`.

A version uploaded to PyPI cannot be replaced, not even after deleting it: a correction needs a new number. A faulty version
can be withdrawn ("yank") from its page on PyPI.

## A trial (optional)

[TestPyPI](https://test.pypi.org) is a copy of PyPI for trials, with separate accounts. Add there the same pending publisher, at
<https://test.pypi.org/manage/account/publishing/>, with environment `testpypi`. Then on GitHub: Actions, "publish", "Run
workflow". Development versions such as `2.1.0.dev0` are accepted too. To install the result:

```
pip install numpy
pip install --pre --no-deps --index-url https://test.pypi.org/simple/ abspack
```
