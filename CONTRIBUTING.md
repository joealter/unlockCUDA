# Maintainer and contributor guide

Joe Alter retains administration of the canonical project. Submit proposed upgrades through pull requests. The owner grants and revokes write access individually. The MIT license permits independent forks. Repository write access only controls changes in the canonical repository.

## Settings to apply when publishing

Protect the default branch. Require reviewed pull requests and passing compatibility checks. Limit bypass and release credentials to the owner. Review workflow changes before running them. Use disposable hosted runners without secrets for code from contributors. These settings must be applied by the repository owner. This archive creates no repository or permissions.

## Release checklist

1. Attach the failing input, its provenance, redistribution terms, original reference, and a regression test. Use examples you can distribute.
2. Run the CPU, OpenCL and Vulkan tests. For binary changes, run test_binary.py with the proposed CUDA toolkit and compare against the original kernel on NVIDIA hardware where available. Check newly observed instruction sequences manually before adding patterns. Never loosen the matcher to skip an unknown instruction.
3. Record exact compiler, driver, OS, Python and device versions. Keep software and physical runs separate. Add evidence before changing the support table in docs/guide.md.
4. Review source and generated code. Exclude private sources, model credentials, proprietary binaries and unrelated logs. A registry record includes source code. Specify its actual license and include attribution in the pull request.
5. Update version strings in ucc and unlock.py, rebuild with python3 package.py, test the portable file in a clean directory, and tag the reviewed commit.

## Upgrades

The read-only compatibility workflow runs weekly, on pull requests and on manual dispatch after GitHub Actions is enabled. It tries current distro packages, Python 3.12 and the latest stable 3.x on Ubuntu 24.04 and ubuntu-latest. Dependabot proposes updates to action versions. The workflow does not install anything on user machines. NVIDIA tests need a separately provisioned toolkit. For a new toolkit run the optional test command in docs/guide.md before proposing support. No auto-merge or automatic release.
