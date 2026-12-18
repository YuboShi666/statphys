"""Preview missing GitHub settings. Use --apply with the owner's authenticated gh CLI."""
import argparse
import json
import subprocess
import sys

REPO = "YuboShi666/statphys"
ABOUT = {
    "description": ("Python and C++ for high-dimensional classical stochastic dynamics, "
                    "interacting many-body systems and nonequilibrium statistical physics."),
    "homepage": f"https://github.com/{REPO}/tree/main/docs",
}
TOPICS = ("statistical-physics stochastic-processes langevin-dynamics monte-carlo "
          "nonequilibrium-physics active-matter ising-model xy-model scientific-computing "
          "python cpp17 pybind11").split()
RULES = (
    ("Maintain main history", "branch", "refs/heads/main", ["deletion", "non_fast_forward"]),
    ("Preserve version tags", "tag", "refs/tags/v*", ["deletion", "update"]),
)
POLICY = {"protected_branches": False, "custom_branch_policies": True}
TAG = {"name": "v*", "type": "tag"}


def github(method, path="", body=None):
    cmd = ["gh", "api", "--hostname", "github.com", "--method", method, f"repos/{REPO}{path}"]
    if body is not None:
        cmd.extend(["--input", "-"])
    result = subprocess.run(cmd, input=json.dumps(body) if body is not None else None,
                            text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "GitHub API request failed")
    return json.loads(result.stdout or "null")


def configure(apply=False, api=github):
    repo = api("GET")
    if (repo["id"], repo["full_name"], repo["default_branch"]) != (1501863217, REPO, "main"):
        raise ValueError("Unexpected repository or default branch")
    errors = []

    def change(method, path, body):
        print("Apply" if apply else "Preview", method, path or "/", json.dumps(body))
        if apply:
            api(method, path, body)

    def about():
        missing = {k: v for k, v in ABOUT.items() if not repo.get(k)}
        if missing:
            change("PATCH", "", missing)

    def topics():
        existing = api("GET", "/topics")["names"]
        merged = list(dict.fromkeys(existing + TOPICS))
        if len(merged) > 20:
            raise ValueError("Review the 20-topic limit manually")
        if merged != existing:
            change("PUT", "/topics", {"names": merged})

    def protect(name, target, ref, kinds):
        path = "/rulesets"
        existing = api("GET", path + "?per_page=100")
        if len(existing) >= 100:
            raise ValueError("Review existing rulesets manually")
        wanted = dict(name=name, target=target, enforcement="active",
                      conditions={"ref_name": {"include": [ref], "exclude": []}},
                      rules=[{"type": kind} for kind in kinds])
        for item in existing:
            if item["name"] == name:
                current = api("GET", f'{path}/{item["id"]}')
                if (any(current[k] != wanted[k] for k in ("target", "conditions", "enforcement"))
                        or current.get("bypass_actors")
                        or not set(kinds).issubset(r["type"] for r in current["rules"])):
                    raise ValueError("Review the existing ruleset manually")
                return
        change("POST", path, wanted)

    def environment():
        path = "/environments/pypi"
        data = api("GET", "/environments?per_page=100")
        if data["total_count"] > len(data["environments"]):
            raise ValueError("Review repository environments manually")
        if any(e["name"].lower() == "pypi" for e in data["environments"]):
            if api("GET", path)["deployment_branch_policy"] != POLICY:
                raise ValueError("Review the existing pypi deployment policy manually")
            policies = api("GET", path + "/deployment-branch-policies")
            if policies["total_count"]:
                if policies["total_count"] == 1 and all(
                        policies["branch_policies"][0].get(k) == v for k, v in TAG.items()):
                    return
                raise ValueError("Review the existing pypi tag restrictions manually")
        else:
            change("PUT", path, {"deployment_branch_policy": POLICY})
        change("POST", path + "/deployment-branch-policies", TAG)

    for label, task, args in [("About", about, ()), ("Topics", topics, ()),
                              *((rule[0], protect, rule) for rule in RULES),
                              ("PyPI environment", environment, ())]:
        try:
            task(*args)
        except (ValueError, RuntimeError) as error:
            errors.append(f"{label} — {error}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Create missing settings only")
    try:
        issues = configure(parser.parse_args().apply)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
    for issue in issues:
        print(issue, file=sys.stderr)
    sys.exit(bool(issues))
