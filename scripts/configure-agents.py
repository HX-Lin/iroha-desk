#!/usr/bin/env python3
"""Safely merge local LFM3 provider & Iroha MCP servers into Pi agent configs (with backup)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PI_MODELS = Path.home() / ".pi" / "agent" / "models.json"
PI_MCP = Path.home() / ".pi" / "agent" / "mcp.json"
PROVIDER_TEMPLATE = ROOT_DIR / "configs" / "pi-lfm3-provider.json"
MCP_TEMPLATE = ROOT_DIR / "configs" / "mcp-servers.json"


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _backup(path: Path) -> None:
    if path.exists():
        bak = path.with_name(path.name + ".bak.iroha")
        if not bak.exists():
            shutil.copy2(path, bak)


def apply_pi(dry_run: bool = False) -> None:
    prov_tpl = _load_json(PROVIDER_TEMPLATE)
    mcp_tpl = _load_json(MCP_TEMPLATE)

    models_data = _load_json(PI_MODELS)
    models_data.setdefault("providers", {})
    models_data["providers"].update(prov_tpl.get("providers", {}))

    mcp_data = _load_json(PI_MCP)
    mcp_data.setdefault("mcpServers", {})
    mcp_data["mcpServers"].update(mcp_tpl.get("mcpServers", {}))

    if dry_run:
        print(f"[dry-run] Would update {PI_MODELS} providers: {list(models_data['providers'].keys())}")
        print(f"[dry-run] Would update {PI_MCP} mcpServers: {list(mcp_data['mcpServers'].keys())}")
        return

    PI_MODELS.parent.mkdir(parents=True, exist_ok=True)
    _backup(PI_MODELS)
    _backup(PI_MCP)
    PI_MODELS.write_text(json.dumps(models_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PI_MCP.write_text(json.dumps(mcp_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {PI_MODELS} (providers: {list(models_data['providers'].keys())})")
    print(f"Updated {PI_MCP} (mcpServers: {list(mcp_data['mcpServers'].keys())})")


def revert_pi() -> None:
    for target in (PI_MODELS, PI_MCP):
        bak = target.with_name(target.name + ".bak.iroha")
        if bak.exists():
            shutil.copy2(bak, target)
            print(f"Reverted {target} from {bak}")
        else:
            print(f"No backup found at {bak}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure Pi Coding Agent for local LFM3 + Iroha MCP.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply-pi", action="store_true")
    parser.add_argument("--revert-pi", action="store_true")
    args = parser.parse_args()

    if args.revert_pi:
        revert_pi()
    elif args.apply_pi or args.dry_run:
        apply_pi(dry_run=args.dry_run)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
