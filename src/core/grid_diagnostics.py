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

    def observe(self, amp, detection=None):
        """Return populations, moments and optional views, with one host transfer."""
        xp = self.xp
        # Put the spatial dimensions last for the batched FFT.
        wave = xp.moveaxis(amp, -1, 0)
        density = xp.abs(wave) ** 2
        pops = density.sum(axis=(1, 2, 3), dtype=xp.float64) * self.dv
        detected = (density[detection].sum(dtype=xp.float64) * self.dv
                    if detection is not None else None)
        rho = density.sum(axis=0)
        del density
        transformed = self.fft(wave, axes=(1, 2, 3))
        spec = (xp.abs(transformed) ** 2).sum(axis=0)
        del transformed
        kz = spec.sum(axis=(0, 1))
        kxy = spec.sum(axis=2)
        kx, ky = kxy.sum(axis=1), kxy.sum(axis=0)
        total = spec.sum()
        kz_mean = (kz @ self.kz) / kz.sum()
        kz_var = (kz @ (self.kz - kz_mean) ** 2) / kz.sum()
        moments = ((rho * self.z).sum() * self.dv, kz_mean, kz_var,
                   (kx @ self.kx2 + ky @ self.ky2 + kz @ self.kz2) / total)
        moments = xp.stack(moments if detected is None else (*moments, detected))
        view = self._view(rho, kxy, kx, ky, kz, total) if self.keep_view else {}
        if xp is not np:
            pops, moments, *values = self._to_host((pops, moments, *view.values()))
            view = dict(zip(view, values))
        return pops, moments, view

    def _to_host(self, values):
        xp = self.xp
        packed = xp.asnumpy(xp.concatenate([value.reshape(-1) for value in values]))
        offset = 0
        for value in values:
            end = offset + value.size
            yield packed[offset:end].astype(value.dtype, copy=False).reshape(value.shape)
            offset = end

    def _view(self, rho, kxy, kx, ky, kz, total):
        xp = self.xp
        rz = rho.sum(axis=(0, 1)) * self.dv
        rx = rho.sum(axis=(1, 2)) * self.dv
        ry = rho.sum(axis=(0, 2)) * self.dv
        total = xp.maximum(total, 1e-30)
        kzm = kz / total
        kxm = kx / total
        kym = ky / total
        kz_mean = kzm @ self.kz
        kx_mean = kxm @ self.kx
        ky_mean = kym @ self.ky
        kperp = xp.bincount(self.kperp_bins, weights=(kxy / total).ravel(),
                           minlength=len(self.kperp_edges))
        return dict(rz=rz, rx=rx, ry=ry,
                    sl=rho.sum(axis=1).T * self.dv,
                    sl_yz=rho.sum(axis=0).T * self.dv,
                    sl_xy=rho.sum(axis=2).T * self.dv,
                    kz_marg=xp.fft.fftshift(kzm),
                    z2=rz @ self.z ** 2, x2=rx @ self.x ** 2, y2=ry @ self.y ** 2,
                    kz_m=kz_mean, kx_m=kx_mean, ky_m=ky_mean,
                    kz_v=kzm @ (self.kz - kz_mean) ** 2,
                    kx_v=kxm @ (self.kx - kx_mean) ** 2,
                    ky_v=kym @ (self.ky - ky_mean) ** 2, kperp=kperp)
