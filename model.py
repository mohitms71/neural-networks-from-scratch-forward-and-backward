"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    grad = np.zeros_like(x, dtype=float)
    for i in np.ndindex(x.shape):
        org = x[i]
        x[i] = org + eps
        f_plus = f(x)
        x[i] = org - eps
        f_minus = f(x)
        grad[i] = (f_plus - f_minus)/(2.0*eps)
    return grad
    pass

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    analytic_grad = np.asarray(analytic_grad)
    numeric_grad = np.asarray(numeric_grad)
    diff = np.abs(analytic_grad - numeric_grad)
    error = diff / np.maximum(np.maximum(np.abs(analytic_grad), np.abs(numeric_grad)), tol)
    return np.max(error)
    pass

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):

    W, b = weight_init_fn(in_dim, out_dim)

    params = {
        'W': W,
        'b': b
    }

    def forward(x):

        # Read current parameters every time
        y = x @ params['W'] + params['b']

        cache = (x, params['W'])

        return y, cache

    def backward(dout, cache):

        x, W = cache

        dx = dout @ W.T
        dW = x.T @ dout
        db = np.sum(dout, axis=0)

        return dx, {
            'W': dW,
            'b': db
        }

    return {
        'params': params,
        'forward': forward,
        'backward': backward
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def forward(x):
      y = np.maximum(x,0.0)
      cache = x
      return y, cache

    def backward(dout, cache):
      x = cache
      dx = dout*(x>0)
      return dx,{}

    return {
      'params':{},
      'forward':forward,
      'backward':backward
    }
    pass

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    std = np.sqrt(2/in_dim)
    W = np.random.randn(in_dim, out_dim)*std
    b = np.zeros(out_dim)
    return W, b
    pass

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):

    def loss_fn(logits, labels):

        # Numerical stability
        m = np.max(logits, axis=1, keepdims=True)
        logits = logits - m

        # Softmax
        exp_logits = np.exp(logits)
        p = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        # Log-Sum-Exp cross entropy
        loss = np.mean(
            np.log(np.sum(exp_logits, axis=1))
            - logits[np.arange(len(labels)), labels]
        )

        # Gradient
        p[np.arange(len(labels)), labels] -= 1
        d_logits = p / len(labels)

        return float(loss), d_logits

    return loss_fn

# Step 7 - make_sequential (not yet solved)
# TODO: implement

# Step 8 - forward_backward (not yet solved)
# TODO: implement

# Step 9 - make_optimizer (not yet solved)
# TODO: implement

# Step 10 - train_step (not yet solved)
# TODO: implement

# Step 11 - train (not yet solved)
# TODO: implement

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

