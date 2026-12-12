"""Studio: build and *verify* real 3D web projects locally.

Nothing here trusts the model's word that a page "works". A page is served over
localhost, loaded in a real headless browser, and its own report is read back:
WebGL context, rendered frames, draw calls, console errors, plus a screenshot
that must not be blank.
"""

from .webcheck import WebCheck, check_page

__all__ = ["WebCheck", "check_page"]
