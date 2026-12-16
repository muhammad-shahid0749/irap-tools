"""Tables whose rows are selected with a click or, while the table has focus, the up and down
arrow keys: the HTML of the table is set by the page (`set_content`), and its rows have a data
attribute with the value that identifies them, e.g. `data-attribute-row="Lane width"`. The page
marks the selected row with the `selected` class. The table scrolls in its own box
(`styles.css`).

The browser marks the selected row at once, before the page shows it. A held arrow key selects
a row after another, so the page is told of a key's row only when no key follows within
`_KEY_SELECTION_DELAY_MS`, and it then shows only that row.
"""

import typing as T

from nicegui import ui
from nicegui.events import GenericEventArguments

_KEY_SELECTION_DELAY_MS = 120


def _make_selection_js_handler(data_attribute: str) -> str:
    """Make the JavaScript handler of the clicks and the key presses in a table whose rows have
    `data_attribute`, which marks the selected row, scrolls to it below the sticky header, and
    emits its value of `data_attribute`. The timer of the delayed emission is kept on the
    element of the table's box, which the page does not replace when it sets the table HTML."""
    return f"""(e) => {{
  const box = e.currentTarget;
  const rows = [...box.querySelectorAll('[{data_attribute}]')];
  const selectedIndex = rows.findIndex((row) => row.classList.contains('selected'));
  let row;
  if (e.type === 'click') {{
    row = e.target.closest('[{data_attribute}]');
  }} else {{
    const step = {{ArrowUp: -1, ArrowDown: 1}}[e.key];
    if (!step || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    e.preventDefault();
    row = rows[selectedIndex + step];
  }}
  if (!row) return;
  rows[selectedIndex]?.classList.remove('selected');
  row.classList.add('selected');
  box.style.scrollPaddingTop = `${{box.querySelector('thead')?.offsetHeight ?? 0}}px`;
  row.scrollIntoView({{block: 'nearest'}});
  clearTimeout(box.selectionTimer);
  const value = row.getAttribute('{data_attribute}');
  if (e.type === 'click') emit(value);
  else box.selectionTimer = setTimeout(() => emit(value), {_KEY_SELECTION_DELAY_MS});
}}"""


def create_selectable_rows(data_attribute: str, on_selected: T.Callable[[str], None],
                           content: str = "") -> ui.html:
    """Create the element of a table whose rows are selected with a click or the arrow keys.

    Args:
        data_attribute: The attribute of the rows with their values, e.g. 'data-attribute-row'.
        on_selected: Called with the value of the selected row, which the page then marks.
        content: The HTML until the page sets the table, e.g. a loading note.
    """
    js_handler = _make_selection_js_handler(data_attribute)

    def handler(e: GenericEventArguments) -> None:
        on_selected(e.args)

    return (ui.html(content, sanitize=False).classes("selectable-rows").props("tabindex=0")
            .on("click", handler, js_handler=js_handler)
            .on("keydown", handler, js_handler=js_handler))
