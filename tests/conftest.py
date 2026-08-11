"""Root conftest.

Importing privacypark preloads the environment's libstdc++ (see ``privacypark._libstdcxx``) before test modules import PyPI wheels.
"""

import privacypark  # noqa: F401
