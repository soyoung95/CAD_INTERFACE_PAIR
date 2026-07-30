from __future__ import annotations

import argparse
import ast
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the auxiliary feature fusion structure."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("scripts/train_cad_interface_pair.py"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/cad_interface_pair_v1/best_model.pt"),
    )
    return parser.parse_args()


def get_call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = get_call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def contains_name(node: ast.AST, target_name: str) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == target_name
        for child in ast.walk(node)
    )


def assigned_names(node: ast.Assign | ast.AnnAssign) -> list[str]:
    targets: list[ast.AST] = []

    if isinstance(node, ast.Assign):
        targets.extend(node.targets)
    else:
        targets.append(node.target)

    names: list[str] = []

    for target in targets:
        if isinstance(target, ast.Name):
            names.append(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                if isinstance(element, ast.Name):
                    names.append(element.id)

    return names


def find_model_class(
    tree: ast.Module,
    source_text: str,
) -> ast.ClassDef:
    candidates: list[ast.ClassDef] = []

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue

        class_source = ast.get_source_segment(source_text, node) or ""

        required_tokens = (
            "cross_attention",
            "auxiliary_mlp",
            "classifier",
        )

        if all(token in class_source for token in required_tokens):
            candidates.append(node)

    if not candidates:
        raise RuntimeError(
            "Could not find a class containing cross_attention, "
            "auxiliary_mlp, and classifier."
        )

    if len(candidates) > 1:
        print("Multiple candidate classes found:")
        for candidate in candidates:
            print(f"  - {candidate.name}")

    return candidates[0]


def find_forward_method(model_class: ast.ClassDef) -> ast.FunctionDef:
    for node in model_class.body:
        if isinstance(node, ast.FunctionDef) and node.name == "forward":
            return node

    raise RuntimeError(
        f"Forward method not found in class {model_class.name}."
    )


def inspect_forward(
    forward_node: ast.FunctionDef,
    forward_source: str,
) -> dict[str, bool | str | int]:
    auxiliary_variable = ""
    fusion_variable = ""
    auxiliary_line = -1
    fusion_line = -1
    classifier_line = -1

    cat_calls = 0
    has_cross_attention = False
    has_mean_pooling = False
    has_classifier = False
    has_abs_difference = False
    has_elementwise_product = False
    has_interface_matching = False
    auxiliary_fused = False
    classifier_after_fusion = False

    for node in ast.walk(forward_node):
        if isinstance(node, ast.Call):
            call_name = get_call_name(node.func)

            if "cross_attention" in call_name:
                has_cross_attention = True

            if (
                "global_mean_pool" in call_name
                or "mean_pool" in call_name
                or call_name.endswith(".pool")
            ):
                has_mean_pooling = True

            if "interface_matching" in call_name:
                has_interface_matching = True

            if call_name.endswith("classifier"):
                has_classifier = True
                classifier_line = max(
                    classifier_line,
                    getattr(node, "lineno", -1),
                )

            if (
                call_name.endswith("torch.abs")
                or call_name.endswith(".abs")
                or call_name == "abs"
            ):
                has_abs_difference = True

            if call_name.endswith("torch.cat") or call_name == "cat":
                cat_calls += 1

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Sub):
                has_abs_difference = (
                    has_abs_difference or "abs" in forward_source
                )

            if isinstance(node.op, ast.Mult):
                has_elementwise_product = True

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value

            if isinstance(value, ast.Call):
                call_name = get_call_name(value.func)

                if call_name.endswith("auxiliary_mlp"):
                    names = assigned_names(node)
                    if names:
                        auxiliary_variable = names[0]
                        auxiliary_line = getattr(node, "lineno", -1)

            for child in ast.walk(value):
                if not isinstance(child, ast.Call):
                    continue

                call_name = get_call_name(child.func)

                if not (
                    call_name.endswith("torch.cat")
                    or call_name == "cat"
                ):
                    continue

                if auxiliary_variable and contains_name(
                    child,
                    auxiliary_variable,
                ):
                    auxiliary_fused = True
                    names = assigned_names(node)
                    if names:
                        fusion_variable = names[0]
                    fusion_line = getattr(node, "lineno", -1)

    if fusion_line >= 0 and classifier_line >= 0:
        classifier_after_fusion = classifier_line > fusion_line

    return {
        "has_cross_attention": has_cross_attention,
        "has_mean_pooling": has_mean_pooling,
        "has_abs_difference": has_abs_difference,
        "has_elementwise_product": has_elementwise_product,
        "has_auxiliary_mlp": bool(auxiliary_variable),
        "auxiliary_variable": auxiliary_variable,
        "auxiliary_line": auxiliary_line,
        "auxiliary_fused": auxiliary_fused,
        "fusion_variable": fusion_variable,
        "fusion_line": fusion_line,
        "has_classifier": has_classifier,
        "classifier_line": classifier_line,
        "classifier_after_fusion": classifier_after_fusion,
        "has_interface_matching": has_interface_matching,
        "cat_calls": cat_calls,
    }


def inspect_checkpoint(checkpoint_path: Path) -> list[str]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint),
    )

    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint does not contain a state dictionary.")

    return sorted(
        {key.split(".")[0] for key in state_dict.keys()}
    )


def print_check(
    label: str,
    passed: bool,
    detail: str = "",
) -> None:
    status = "PASS" if passed else "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"{label:<42}: {status}{suffix}")


def main() -> None:
    args = parse_args()

    if not args.source.exists():
        raise FileNotFoundError(args.source)

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)

    source_text = args.source.read_text(encoding="utf-8")
    tree = ast.parse(source_text)

    model_class = find_model_class(tree, source_text)
    forward_node = find_forward_method(model_class)
    forward_source = (
        ast.get_source_segment(source_text, forward_node) or ""
    )

    checkpoint_modules = inspect_checkpoint(args.checkpoint)
    forward_checks = inspect_forward(
        forward_node=forward_node,
        forward_source=forward_source,
    )

    has_checkpoint_auxiliary = any(
        name.startswith("auxiliary") or name.startswith("aux_")
        for name in checkpoint_modules
    )
    has_checkpoint_interface = any(
        "interface_matching" in name
        for name in checkpoint_modules
    )

    print("=" * 100)
    print("AUXILIARY FEATURE FUSION STRUCTURE VERIFICATION")
    print("=" * 100)
    print(f"Source file            : {args.source}")
    print(f"Checkpoint             : {args.checkpoint}")
    print(f"Detected model class   : {model_class.name}")
    print()

    print("CHECKPOINT MODULES")
    print("-" * 100)
    for module_name in checkpoint_modules:
        print(module_name)

    print()
    print("FORWARD STRUCTURE CHECK")
    print("-" * 100)

    print_check(
        "Cross-attention is used",
        bool(forward_checks["has_cross_attention"]),
    )
    print_check(
        "Global mean pooling is used",
        bool(forward_checks["has_mean_pooling"]),
    )
    print_check(
        "Absolute difference is used",
        bool(forward_checks["has_abs_difference"]),
    )
    print_check(
        "Element-wise product is used",
        bool(forward_checks["has_elementwise_product"]),
    )
    print_check(
        "Auxiliary MLP is used",
        bool(forward_checks["has_auxiliary_mlp"]),
        f"variable={forward_checks['auxiliary_variable']}",
    )
    print_check(
        "Auxiliary representation is fused",
        bool(forward_checks["auxiliary_fused"]),
        f"fusion_variable={forward_checks['fusion_variable']}",
    )
    print_check(
        "Final classifier is used",
        bool(forward_checks["has_classifier"]),
    )
    print_check(
        "Classifier is called after fusion",
        bool(forward_checks["classifier_after_fusion"]),
    )
    print_check(
        "Checkpoint contains auxiliary branch",
        has_checkpoint_auxiliary,
    )
    print_check(
        "Forward has no interface matching",
        not bool(forward_checks["has_interface_matching"]),
    )
    print_check(
        "Checkpoint has no interface matching",
        not has_checkpoint_interface,
    )

    required_checks = [
        bool(forward_checks["has_cross_attention"]),
        bool(forward_checks["has_mean_pooling"]),
        bool(forward_checks["has_auxiliary_mlp"]),
        bool(forward_checks["auxiliary_fused"]),
        bool(forward_checks["has_classifier"]),
        bool(forward_checks["classifier_after_fusion"]),
        has_checkpoint_auxiliary,
        not bool(forward_checks["has_interface_matching"]),
        not has_checkpoint_interface,
    ]

    print()
    print("DETECTED ORDER")
    print("-" * 100)
    print(
        f"Auxiliary MLP line      : "
        f"{forward_checks['auxiliary_line']}"
    )
    print(
        f"Feature fusion line     : "
        f"{forward_checks['fusion_line']}"
    )
    print(
        f"Final classifier line   : "
        f"{forward_checks['classifier_line']}"
    )
    print(
        f"torch.cat call count    : "
        f"{forward_checks['cat_calls']}"
    )

    print()
    print("FORWARD METHOD")
    print("-" * 100)
    print(forward_source)

    print()
    print("=" * 100)

    if all(required_checks):
        print(
            "RESULT: VERIFIED - Auxiliary features are fused "
            "before the final MLP classifier."
        )
    else:
        print(
            "RESULT: NOT VERIFIED - Review the failed checks "
            "and the printed forward method."
        )
        raise RuntimeError(
            "The requested auxiliary fusion structure was not verified."
        )


if __name__ == "__main__":
    main()