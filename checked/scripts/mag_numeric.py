"""Native NumPy input. Confine the optional import filter to this CPU process."""
import sys

class NumericOnly:
    """Optional integrations are unavailable solely during this worker's LightGBM import."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('dask', 'distributed', 'sklearn', 'pandas', 'pyarrow'):
            raise ModuleNotFoundError('Numeric worker excludes ' + fullname, name=fullname)
        return None


def load_booster():
    guard = NumericOnly()
    sys.meta_path.insert(0, guard)
    try:
        import lightgbm
        return lightgbm
    finally:
        sys.meta_path.remove(guard)
