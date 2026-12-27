# Contributor guidance

## Shared operating rules

Follow [FyberLabs/infra AGENTS.md](https://github.com/FyberLabs/infra/blob/main/AGENTS.md)
for shared operating rules.

Never add or enable a restriction, gate, approval check, CI blocker, allowlist,
path lock, branch lock, actor lock, runner lock, or refusal rule unless the user
explicitly requested that specific restriction in a prompt.

Never invent guards for “safety”, “policy”, or “hardening”. Never describe an
agent-created rule as “locked”, “per user”, or otherwise approved by the user.
A shared account name alone does not establish who gave an instruction.
If you see a risk, report it and let the user decide before implementing a restriction.

## Repository guidance

Use scenario YAML for model inputs. Preserve deterministic runs for a given seed, units on outputs, and explicit throughput assumptions.

See [README.md](README.md) for development instructions. Run unit and contract checks in CI.
