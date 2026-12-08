import ast
import importlib
import inspect
import textwrap


def extract_call_names(source: str):
    """
    Parse `source` and return a sorted, deduplicated list of all
    function-call names as dotted strings.
    """
    try:
        tree = ast.parse(source)
    except (IndentationError, SyntaxError):
        # Try to fix indentation issues
        try:
            tree = ast.parse(textwrap.dedent(source))
        except (IndentationError, SyntaxError):
            return []

    calls = set()

    def get_full_name(node):
        # Recursively reconstruct dotted name from ast.Attribute/Name
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = get_full_name(node.value)
            return f"{parent}.{node.attr}" if parent else None
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fname = get_full_name(node.func)
            if fname:
                calls.add(fname)
    return sorted(calls)


def resolve_obj(fqname: str):
    """Import the top-level module of a dotted name and walk its attributes.

    Only imports the module; it never executes the analyzed code, so model-written
    cells can't have side effects in this process.
    """
    parts = fqname.split(".")
    obj = importlib.import_module(parts[0])
    for attr in parts[1:]:
        obj = getattr(obj, attr)
    return obj


def get_documentation(code: str, max_characters: int = 10000) -> str:
    """Docstrings of the scanpy functions called in `code` (as `sc.*` or `scanpy.*`)."""
    try:
        call_names = extract_call_names(code)
    except Exception as e:
        return f"<documentation extraction failed: {str(e)}>"

    docs = []
    for name in sorted(set(call_names)):
        # Only scanpy functions are documented.
        if name.startswith("sc."):
            name = "scanpy." + name[len("sc."):]
        elif not name.startswith("scanpy."):
            continue
        try:
            doc = inspect.getdoc(resolve_obj(name)) or "<no docstring>"
        except Exception as e:
            doc = f"<could not resolve: {e}>"
        docs.append(f"{name}:\n{doc}")

    return "\n\n".join(docs)[:max_characters]
