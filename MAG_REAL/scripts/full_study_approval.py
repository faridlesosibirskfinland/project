"""Approval anchor supplied only by a reviewed scientific code release.

This separate module avoids a hash cycle between the release manifest and its
loader. The application distribution manifest pins this module. It is not a
runtime setting, and no UI or command-line option changes it.
"""

REVIEWED_RELEASE_SHA256 = None
