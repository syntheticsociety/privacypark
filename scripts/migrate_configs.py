#!/usr/bin/env python3
"""Recursively migrate PrivacyPark YAML workflows and JSON domains in place.

Run python scripts/migrate_configs.py DIRECTORY [--dry-run]. Relative output and
log paths adopt the workflow directory as their base. A zero CPU count becomes
one. Omitted settings adopt the new defaults. Review reported conflicts and
rerun the script after resolving them. Already migrated files are skipped.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode


def unique_dict(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def migrate_domain(source):
    data = json.loads(source, object_pairs_hook=unique_dict)
    if not isinstance(data, dict) or not isinstance(data.get("features"), dict):
        return source
    policy = data.get("preprocessing")
    old_order = "missing_ordinal_categories"
    old_data = "missing_ordinal_categories_in_data"
    if not isinstance(policy, dict) or not {old_order, old_data}.intersection(policy):
        return source
    if "ordinal" in policy or "nominal" in policy:
        raise ValueError("both old and new category policies are present")
    order = policy.pop(old_order, "warn")
    mismatch = policy.pop(old_data, "error")
    if any(action not in ("error", "warn", "ignore") for action in (order, mismatch)):
        raise ValueError("unknown category policy action")
    declared = data.get("features_categories") or {}
    if not isinstance(declared, dict):
        raise ValueError("features_categories must be a mapping")
    ordinal_lists = {bool(declared.get(k)) for k, v in data["features"].items() if v == "ordinal"}
    if ordinal_lists == {True, False} and order != mismatch:
        raise ValueError(f"ordinal features with and without lists need different actions ({mismatch}, {order}); "
                         "choose ordinal.category_definition")
    absent = "warn" if mismatch == "error" else mismatch
    policy["ordinal"] = {
        "category_definition": order if ordinal_lists == {False} else mismatch,
        "unobserved_categories": absent,
    }
    policy["nominal"] = {"category_definition": mismatch, "unobserved_categories": absent}
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


WORKFLOW_KEYS = {"settings", "dataset", "generators", "modules"}


def migrate_workflow(source):
    root = yaml.compose(source, Loader=yaml.SafeLoader)
    if not isinstance(root, MappingNode) or any(
        not isinstance(k, ScalarNode) or k.value not in WORKFLOW_KEYS for k, _ in root.value
    ):
        return source

    edits = []
    visited = set()

    def edit(node, value):
        edits.append((node.start_mark.index, node.end_mark.index, value))

    def visit(node, path):
        # PyYAML shares the same node for every occurrence of an alias. Inspect
        # a shared mapping if a different schema section gives it new meaning.
        context = path if len(path) <= 3 else None
        mark = (id(node), context)
        if mark in visited:
            return
        visited.add(mark)
        if isinstance(node, MappingNode):
            keys = unique_dict((k.value, v) for k, v in node.value if isinstance(k, ScalarNode))
            for key, value in node.value:
                if not isinstance(key, ScalarNode):
                    raise ValueError("complex workflow keys require manual migration")
                name = key.value
                new = None
                if path == ("modules", "generation") and name == "output_path":
                    new = "output_dir"
                if len(path) == 2 and path[0] == "generators" and name == "num_gpus":
                    new = "gpu_share"
                    if isinstance(value, ScalarNode) and not value.tag.endswith(":null") and "${" not in value.value:
                        try:
                            share = float(value.value)
                        except ValueError as exc:
                            raise ValueError(f"invalid GPU share for {path[1]}") from exc
                        if not 0 <= share <= 1:
                            raise ValueError(f"choose a gpu_share between 0 and 1 for {path[1]}")
                if new:
                    if new in keys:
                        raise ValueError(f"both {name} and {new} are present in {'.'.join(path)}")
                    edit(key, new)
                visit(value, path if key.tag.endswith(":merge") else (*path, name))
        elif isinstance(node, SequenceNode):
            for item in node.value:
                visit(item, (*path, "[]"))
        elif isinstance(node, ScalarNode):
            if path == ("settings", "log_dir") and node.tag.endswith(":null"):
                edit(node, " ./logs/" if not node.value else "./logs/")
            elif path == ("settings", "num_cpus") and node.value.strip() == "0":
                edit(node, "1")
            elif "${" in node.value:
                raw = source[node.start_mark.index:node.end_mark.index]
                updated = raw.replace("${workdir:}", "${config_dir:}").replace(
                    "${modules.generation.output_path}", "${modules.generation.output_dir}"
                )
                updated = re.sub(r"\$\{generators\.([^{}.]+)\.num_gpus\}", r"${generators.\1.gpu_share}", updated)
                if updated != raw:
                    edit(node, updated)

    visit(root, ())
    # A single source edit to an alias target could also change a provider parameter.
    if edits and any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(source)):
        raise ValueError("workflow uses YAML aliases; review the shared settings manually")
    for start, end, new in sorted(edits, reverse=True):
        source = source[:start] + new + source[end:]
    return source


def replace_file(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(content)
        copymode(path, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="list changes without writing files")
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f"{args.directory} is not a directory")
    failed = False
    for folder, dirs, names in os.walk(args.directory):
        dirs[:] = sorted(d for d in dirs if d not in {".git", ".pixi", ".venv"})
        for name in sorted(names):
            path = Path(folder, name)
            suffix = path.suffix.lower()
            if suffix not in {".yaml", ".yml", ".json"} or path.is_symlink() or not path.is_file():
                continue
            try:
                source = path.read_bytes().decode("utf-8")
                if suffix == ".json":
                    if "missing_ordinal_categories" not in source:
                        continue
                    updated = migrate_domain(source)
                else:
                    if not any(token in source for token in ("workdir:", "output_path", "num_gpus", "num_cpus", "log_dir")):
                        continue
                    updated = migrate_workflow(source)
                if updated != source:
                    if not args.dry_run:
                        replace_file(path, updated.encode("utf-8"))
                    print(f"{'Would update' if args.dry_run else 'Updated'} {path}")
            except (OSError, UnicodeError, ValueError, yaml.YAMLError) as error:
                print(f"{path}: {error}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
