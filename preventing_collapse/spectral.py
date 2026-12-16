"""Scale-aware, rank-aware covariance penalties; no spectral backward is used."""
import math

import torch
import torch.nn.functional as F


class MultilevelSpectralLoss:
    def __init__(self, sim_coeff=2., variance_coeff=1., spectral_coeff=1.,
                 channel_weight=1., sample_weight=.1, variance_target=1.,
                 epsilon_relative=1e-6, diagnostic_interval=100):
        values = (sim_coeff, variance_coeff, spectral_coeff, channel_weight, sample_weight)
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('Loss coefficients must be finite and nonnegative')
        if any(not math.isfinite(v) or v <= 0 for v in (variance_target, epsilon_relative)):
            raise ValueError('Variance target and epsilon must be finite and positive')
        if int(diagnostic_interval) != diagnostic_interval or diagnostic_interval < 1:
            raise ValueError('diagnostic_interval must be a positive integer')
        self.sim_coeff, self.variance_coeff, self.spectral_coeff = values[:3]
        self.channel_weight, self.sample_weight = values[3:]
        self.variance_target = variance_target
        self.epsilon_relative = epsilon_relative
        self.diagnostic_interval = int(diagnostic_interval)
        self.calls = 0

    def state_dict(self):
        return {'calls': self.calls}

    def load_state_dict(self, state):
        self.calls = int(state['calls'])

    @staticmethod
    def covariance(z, level):
        if z.ndim != 5:
            raise ValueError('Expected B,C,T,H,W representations')
        if level == 'channel':
            a = z.movedim(1, -1).reshape(-1, z.shape[1])
        elif level == 'sample':
            a = z.flatten(1)
        else:
            raise ValueError('Unknown representation level')
        n, d = a.shape
        if n < 2 or d < 1:
            raise ValueError('Enabled covariance requires at least two observations')
        x = a - a.mean(0)
        if level == 'sample':
            m = (x @ x.T) / ((n - 1) * d)
            q = m.trace()
        else:
            m = (x.T @ x) / (n - 1)
            q = m.trace() / d
        return m, q, min(n - 1, d)

    def penalties(self, z, level, diagnostics=False):
        m, q, r = self.covariance(z, level)
        t = m.trace()
        v = F.relu(1 - q / self.variance_target).square()
        reference = self.variance_target * (m.shape[0] if level == 'channel' else 1)
        if r > 1:
            numerator = (r * m.square().sum() - t.square()).clamp_min(0)
            s = numerator / ((r - 1) * (t + self.epsilon_relative * reference).square())
        else:
            s = t * 0
        out = {'variance': v, 'spectral': s}
        if diagnostics:
            with torch.no_grad():
                eigenvalues = torch.linalg.eigvalsh((m.detach() + m.detach().T) / 2)
                # Preserve evidence of non-PSD numerical errors in logs.
                out['min_eigenvalue'] = eigenvalues.min()
                eigenvalues = eigenvalues.clamp_min(0)
                trace = eigenvalues.sum()
                p = eigenvalues / trace.clamp_min(torch.finfo(m.dtype).tiny)
                entropy = -(p * p.clamp_min(torch.finfo(m.dtype).tiny).log()).sum()
                covariance_trace = t * z.flatten(1).shape[1] if level == 'sample' else t
                out.update(trace=covariance_trace.detach(), mean_variance=q.detach(),
                           effective_rank=torch.where(trace > 0, entropy.exp(), trace),
                           zero_trace=(trace == 0).to(m.dtype))
        return out

    def __call__(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError('Prediction and target shapes must agree')
        diagnostics = self.calls % self.diagnostic_interval == 0
        self.calls += 1
        # Explicit autocast exclusion protects covariance products, not just inputs.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
            x, y = prediction.to(dtype), target.to(dtype)
            raw_prediction = F.mse_loss(x, y)
            result = {'prediction': raw_prediction}
            total = self.sim_coeff * raw_prediction
            for level, weight in [('channel', self.channel_weight), ('sample', self.sample_weight)]:
                enabled = weight != 0 and (self.variance_coeff != 0 or self.spectral_coeff != 0)
                if not enabled:
                    # Diagnostics are observations, not regularization. Keep disabled levels
                    # visible at the same interval without building an optimization graph.
                    if diagnostics:
                        with torch.no_grad():
                            observations = (0 if x.ndim != 5 else
                                            x.shape[0] if level == 'sample' else x.numel() // x.shape[1])
                            if observations < 2:
                                result[f'{level}_diagnostics_unavailable'] = x.new_ones(())
                            else:
                                try:
                                    views = [self.penalties(z, level, True) for z in (x, y)]
                                except torch.linalg.LinAlgError:
                                    # A diagnostic-only eigensolver failure cannot affect loss.
                                    # Flag it rather than inventing a spectrum or zero variance.
                                    result[f'{level}_diagnostics_unavailable'] = x.new_ones(())
                                else:
                                    for name in views[0]:
                                        result[f'{level}_{name}'] = (views[0][name] + views[1][name]) / 2
                        for name in ('variance', 'spectral'):
                            result[f'{level}_{name}_weighted'] = x.new_zeros(())
                    continue
                views = [self.penalties(z, level, diagnostics) for z in (x, y)]
                for name in views[0]:
                    value = (views[0][name] + views[1][name]) / 2
                    result[f'{level}_{name}'] = value
                for name, coefficient in [('variance', self.variance_coeff), ('spectral', self.spectral_coeff)]:
                    if coefficient == 0:
                        # Never form 0 * raw: a nonfinite disabled value must not
                        # enter the objective or its backward graph.
                        result[f'{level}_{name}_weighted'] = x.new_zeros(())
                        result[f'{level}_{name}'] = result[f'{level}_{name}'].detach()
                        continue
                    weighted = result[f'{level}_{name}'] * coefficient * weight
                    result[f'{level}_{name}_weighted'] = weighted
                    total = total + weighted
            result['loss'] = total
        return result
