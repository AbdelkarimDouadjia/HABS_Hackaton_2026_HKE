"""L1 boosting loss with the valid zero subgradient at exact target/prediction ties.

The pinned sklearn backend chooses -1 at ties. With a median initializer that
can make all gradients equal and prevent learning even a separable signal.
The objective, weighted-median line search and approximate Hessian are unchanged.
"""
import numpy as np
from sklearn._loss.loss import AbsoluteError


class ZeroTieAbsoluteError(AbsoluteError):
    @staticmethod
    def zero_ties(gradient, y_true, raw_prediction):
        mask = np.asarray(y_true).reshape(-1) == np.asarray(raw_prediction).reshape(-1)
        gradient[mask.reshape(gradient.shape)] = 0
        return gradient

    def gradient(self, y_true, raw_prediction, **kwargs):
        gradient = super().gradient(y_true, raw_prediction, **kwargs)
        return self.zero_ties(gradient, y_true, raw_prediction)

    def gradient_hessian(self, y_true, raw_prediction, **kwargs):
        gradient, hessian = super().gradient_hessian(y_true, raw_prediction, **kwargs)
        return self.zero_ties(gradient, y_true, raw_prediction), hessian

    def loss_gradient(self, y_true, raw_prediction, **kwargs):
        loss, gradient = super().loss_gradient(y_true, raw_prediction, **kwargs)
        return loss, self.zero_ties(gradient, y_true, raw_prediction)
