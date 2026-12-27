"""Sphinx helpers for public type names and source links."""

from typing import Any


class PublicTypeFormatter:
    """Provide a pickleable Sphinx formatter; bare function config is not cached."""

    def __call__(self, annotation: Any, config: Any = None) -> str | None:
        """Link public types, leaving all other annotation formatting to Sphinx."""
        names = {
            "pandas.core.frame.DataFrame": "pandas.DataFrame",
            "pandas.core.series.Series": "pandas.Series",
            "numpy.random._generator.Generator": "numpy.random.Generator",
            "pd.DataFrame": "pandas.DataFrame",
            "pd.Series": "pandas.Series",
        }
        name = (
            annotation
            if isinstance(annotation, str)
            else getattr(annotation, "__forward_arg__", None)
            or f"{getattr(annotation, '__module__', '')}.{getattr(annotation, '__qualname__', '')}"
        )
        if public_name := names.get(name):
            return f":py:class:`{public_name}`"
        # Eventkit indexes Event, but not its Timer implementation.
        if name == "eventkit.ops.create.Timer":
            return "``eventkit.Timer`` (:class:`eventkit.event.Event`)"
        return None


def link_viewcode_to_signatures(
    app: Any, pagename: str, template: str, context: dict[str, Any], doctree: Any
) -> None:
    """Link each source block back to the signature that linked to it."""
    from sphinx.ext.viewcode import viewcode_anchor

    if not pagename.startswith("_modules/"):
        return
    # Sphinx 8.2 stores one import path per implementation module. Its
    # re-exports can have different public paths, even on the same page.
    module = pagename.removeprefix("_modules/").replace("/", ".")
    entry = app.env._viewcode_modules.get(module)
    if not entry:
        return
    _, _, used, prefix = entry
    for doc in set(used.values()):
        uri = app.builder.get_relative_uri(pagename, doc)
        for link in app.env.get_doctree(doc).findall(viewcode_anchor):
            if link["reftarget"] != pagename or not link.parent["ids"]:
                continue
            fragment = f'{prefix}.{link["refid"]}'
            anchor = link.parent["ids"][0]
            if fragment != anchor:
                context["body"] = context["body"].replace(
                    f'href="{uri}#{fragment}"', f'href="{uri}#{anchor}"'
                )
