"""Approval anchor supplied only by a reviewed scientific code release.

This separate module avoids a hash cycle between the release manifest and its
loader. The application distribution manifest pins this module. It is not a
runtime setting, and no UI or command-line option changes it.
"""

REVIEWED_RELEASE_SHA256 = None

# Scoped admission is independent of the still unapproved 538-cell package.
SELECTED_PATH = "MAG_REAL/science/A1.json"
SELECTED_SHA256 = "7a80cf15864cf5524fb21afc6ef5e7f1e7e98f942f9daff8d3dd0c3b141d7f55"
