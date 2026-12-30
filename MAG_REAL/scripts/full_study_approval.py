"""Approval anchor supplied only by a reviewed scientific code release.

This separate module avoids a hash cycle between the release manifest and its
loader. The application distribution manifest pins this module. It is not a
runtime setting, and no UI or command-line option changes it.
"""

REVIEWED_RELEASE_SHA256 = None

# Scoped admission. Only the pinned A3 series can run.
EDITIONS = {
    "A3": {
        "path": "MAG_REAL/science/A3.json",
        "sha256": "0659436de215d1b1686f1a2477ca1a9cf5d34f566ae25f15d030506e6120747f"
    },
    "A3B": {
        "path": "MAG_REAL/science/A3B.json",
        "sha256": "6256d76ab7a651a80db08c75e8ce52537634ac07a57cc4b442694a3180653611"
    },
    "A3C": {
        "path": "MAG_REAL/science/A3C.json",
        "sha256": "1e76dc0bce9845eedec0fd1ac1b3da58c3ed3466764660c8db3186133b296862"
    }
}
SELECTED_PATH = EDITIONS["A3"]["path"]
SELECTED_SHA256 = EDITIONS["A3"]["sha256"]
