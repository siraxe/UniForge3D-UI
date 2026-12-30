"""Structured inference failures; no placeholder mesh is returned."""

class GeometryDecodeError(RuntimeError):
    def __init__(self, stage, *, count, limit, layer=None):
        self.stage, self.count, self.limit, self.layer = stage, count, limit, layer
        super().__init__(f"Geometry decode failed at {stage}: count={count}, limit={limit}, layer={layer}")
