# Security policy

The latest stable 0.1.x release receives security fixes. Start by checking the
version with `python -c "import statphys; print(statphys.__version__)"`.

## Private reports

Use **Security → Report a vulnerability** on the [repository security
page](https://github.com/YuboShi666/statphys/security) when available.
If the option is unavailable, open a minimal issue requesting a private
contact channel. Keep the details private until a channel is established.

Include the platform, affected versions, a small synthetic reproducer and
the potential impact in your private report. Remove personal data, credentials
and unpublished research. The maintainer will investigate, coordinate a fix
and agree on disclosure timing with the reporter.

## Running research code

Install from a trusted checkout or verified distribution. Simulations,
callback functions, compilation and documentation examples execute Python
or native code with the permissions of the current process. Review third-party
examples and run unfamiliar experiments in an isolated environment with
resource limits. Report ordinary convergence or accuracy questions through
the physics issue form.
