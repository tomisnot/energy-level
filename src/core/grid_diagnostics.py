"""Device-side position and momentum diagnostics for a physical grid state."""
import numpy as np


class GridDiagnostics:
    def __init__(self, grid, xp, fft, keep_view):
        self.xp = xp
        self.fft = fft
        self.dv = grid['dv']
        self.z = xp.asarray(grid['z'])
        self.kx, self.ky, self.kz = (xp.asarray(grid['k' + a]) for a in 'xyz')
        self.kx2, self.ky2, self.kz2 = self.kx ** 2, self.ky ** 2, self.kz ** 2
        self.keep_view = keep_view
        if keep_view:
            self.x = xp.asarray(grid['x'])
            self.y = xp.asarray(grid['y'])
            kp = np.sqrt(grid['kx'][:, None] ** 2 + grid['ky'][None, :] ** 2)
            edges = np.linspace(0.0, float(kp.max()), 25)
            bins = np.clip(np.digitize(kp.ravel(), edges) - 1, 0, len(edges) - 2)
            self.kperp_bins = xp.asarray(bins)
            self.kperp_edges = 0.5 * (edges[:-1] + edges[1:])

    def _dot(self, left, right):
        """1D 点积。torch 的 dot 要求两端同 dtype；numpy/cupy 本来就靠提升，
        所以只在 torch 上把短向量提到宿主 dtype，默认路径逐位不变。"""
        if getattr(self.xp, 'is_torch', False):
            left = self.xp.asarray(left, dtype=self.xp.numpy_dtype(right.dtype))
        return left @ right

    def observe(self, amp, detection=None):
        """Return populations, moments and optional views, with one host transfer.

        Reductions go through ``xp.sum`` rather than the array method: numpy, cupy
        and torch tensors share the ``sum(axis=..., dtype=...)`` signature only on
        the namespace function (torch uses ``dim``).
        """
        xp = self.xp
        # Put the spatial dimensions last for the batched FFT.
        wave = xp.moveaxis(amp, -1, 0)
        density = xp.abs(wave) ** 2
        pops = xp.sum(density, axis=(1, 2, 3), dtype=xp.float64) * self.dv
        detected = (xp.sum(density[detection], dtype=xp.float64) * self.dv
                    if detection is not None else None)
        rho = xp.sum(density, axis=0)
        del density
        transformed = self.fft(wave, axes=(1, 2, 3))
        spec = xp.sum(xp.abs(transformed) ** 2, axis=0)
        del transformed
        kz = xp.sum(spec, axis=(0, 1))
        kxy = xp.sum(spec, axis=2)
        kx, ky = xp.sum(kxy, axis=1), xp.sum(kxy, axis=0)
        total = xp.sum(spec)
        kz_mean = self._dot(kz, self.kz) / xp.sum(kz)
        kz_var = self._dot(kz, (self.kz - kz_mean) ** 2) / xp.sum(kz)
        moments = (xp.sum(rho * self.z) * self.dv, kz_mean, kz_var,
                   (self._dot(kx, self.kx2) + self._dot(ky, self.ky2)
                    + self._dot(kz, self.kz2)) / total)
        moments = xp.stack(moments if detected is None else (*moments, detected))
        view = self._view(rho, kxy, kx, ky, kz, total) if self.keep_view else {}
        if xp is not np:
            pops, moments, *values = self._to_host((pops, moments, *view.values()))
            view = dict(zip(view, values))
        return pops, moments, view

    @staticmethod
    def _size(value):
        """numpy 的 `.size` 是属性，torch 的是 `.size()` 方法。"""
        size = value.size
        return int(value.numel()) if callable(size) else int(size)

    def _host_dtype(self, dtype):
        translate = getattr(self.xp, 'numpy_dtype', None)
        return dtype if translate is None else translate(dtype)

    def _to_host(self, values):
        xp = self.xp
        packed = xp.asnumpy(xp.concatenate([value.reshape(-1) for value in values]))
        offset = 0
        for value in values:
            end = offset + self._size(value)
            yield packed[offset:end].astype(self._host_dtype(value.dtype),
                                            copy=False).reshape(value.shape)
            offset = end

    def _view(self, rho, kxy, kx, ky, kz, total):
        xp = self.xp
        rz = xp.sum(rho, axis=(0, 1)) * self.dv
        rx = xp.sum(rho, axis=(1, 2)) * self.dv
        ry = xp.sum(rho, axis=(0, 2)) * self.dv
        total = xp.maximum(total, 1e-30)
        kzm = kz / total
        kxm = kx / total
        kym = ky / total
        kz_mean = self._dot(kzm, self.kz)
        kx_mean = self._dot(kxm, self.kx)
        ky_mean = self._dot(kym, self.ky)
        kperp = xp.bincount(self.kperp_bins, weights=(kxy / total).ravel(),
                           minlength=len(self.kperp_edges))
        return dict(rz=rz, rx=rx, ry=ry,
                    sl=xp.sum(rho, axis=1).T * self.dv,
                    sl_yz=xp.sum(rho, axis=0).T * self.dv,
                    sl_xy=xp.sum(rho, axis=2).T * self.dv,
                    kz_marg=xp.fft.fftshift(kzm),
                    z2=self._dot(rz, self.z ** 2), x2=self._dot(rx, self.x ** 2),
                    y2=self._dot(ry, self.y ** 2),
                    kz_m=kz_mean, kx_m=kx_mean, ky_m=ky_mean,
                    kz_v=self._dot(kzm, (self.kz - kz_mean) ** 2),
                    kx_v=self._dot(kxm, (self.kx - kx_mean) ** 2),
                    ky_v=self._dot(kym, (self.ky - ky_mean) ** 2), kperp=kperp)
