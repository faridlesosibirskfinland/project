"""Approval anchor supplied only by a reviewed scientific code release.

This separate module avoids a hash cycle between the release manifest and its
loader. The application distribution manifest pins this module. It is not a
runtime setting, and no UI or command-line option changes it.
"""

REVIEWED_RELEASE_SHA256 = None

# Scoped admission. Only registered A3 releases will be enabled.
EDITIONS = {}
SELECTED_PATH = "MAG_REAL/science/A2.json"
SELECTED_SHA256 = "2fe5d3e1507fa80587df46d8d0ed499a31cd03f0c880590096043b48e278af2a"
