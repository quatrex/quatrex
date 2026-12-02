# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

import json


def define_env(env):
    def _site_root():
        """Relative prefix from the current page back to the site root."""
        url = (env.page.url or "").lstrip("/")
        segments = [s for s in url.split("/") if s]
        # With use_directory_urls = false, the last segment is a file
        # like "cnt.html" and does not add a directory level.
        if segments and url.endswith(".html"):
            segments = segments[:-1]
        return "../" * len(segments)

    @env.macro
    def mol3d(href, type="xyz", height="25em", backgroundalpha=0, style=None, ui=False):
        """Render a 3Dmol.js viewer div for a structure file."""
        if style is None:
            style = {"stick": {"radius": 0.15}, "sphere": {"scale": 0.25}}

        href = href.removeprefix("docs/")
        url = _site_root() + href

        return f"""<div style="height: {height}; position: relative;"
     class="viewer_3Dmoljs"
     data-href="{url}"
     data-type="{type}"
     data-backgroundalpha="{backgroundalpha}"
     data-style='{json.dumps(style)}'
     data-ui="{str(ui).lower()}">
</div>"""
