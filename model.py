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
        x[i]=org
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

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    def forward(x):
      caches = []
      for layer in layers:
        x, cachei = layer['forward'](x)
        caches.append(cachei)
        
      return x,caches
      

    def backward(dout, cache):
      grad_list = [{} for i in layers]
      for i in range(len(layers)-1,-1,-1):
        dout, grads = layers[i]['backward'](dout, cache[i])
        grad_list[i] = grads

      dx = dout
      return dout, grad_list

    return {
      'params':[layer['params'] for layer in layers],
      'forward':forward,
      'backward':backward
    }
    pass

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits, y)
    dx, param_grads = model['backward'](d_logits, caches)

    return loss, param_grads

    pass

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    def optimiser(grads):
      
      if isinstance(params, dict):
        for key in params:
          params[key]-= lr*grads[key]
          
      elif isinstance(params, list):

            for i in range(len(params)):

                if isinstance(params[i], dict):
                    for key in params[i]:
                        params[i][key] -= lr * grads[i][key]

                else:
                    params[i] -= lr * grads[i]

    return {
      'step':optimiser
    }


    pass

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    loss, grads = forward_backward(model, loss_fn, x_batch, y_batch)
    optimizer['step'](grads)
    return loss

    pass

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):

    rng = np.random.default_rng(seed)
    n = len(x)
    history = []

    for epoch in range(epochs):

        # 1. Shuffle training data
        indices = rng.permutation(n)
        x_shuffled = x[indices]
        y_shuffled = y[indices]

        total_loss = 0.0
        num_batches = 0

        # 2. Divide data into minibatches
        for start in range(0, n, batch_size):

            end = start + batch_size

            x_batch = x_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # 3. Perform one optimization step
            loss = train_step(
                model, loss_fn, optimizer,
                x_batch, y_batch
            )

            total_loss += loss
            num_batches += 1

        # 4. Calculate mean batch loss for this epoch
        epoch_loss = total_loss / num_batches
        history.append(float(epoch_loss))

    return history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):

    # Reproducibility
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    bins = 2 * num_classes

    # Generate checkerboard dataset
    def generate_data(n):

        # Randomly select grid cells
        i = rng.integers(0, bins, n)
        j = rng.integers(0, bins, n)

        # Keep points away from cell boundaries
        margin = 0.12

        x1 = (i + rng.uniform(margin, 1-margin, n)) / bins
        x2 = (j + rng.uniform(margin, 1-margin, n)) / bins

        # Scale features
        x1 = 2 * x1 - 1
        x2 = 2 * x2 - 1

        # Construct input
        x = np.zeros((n, input_dim))
        x[:, 0] = x1

        if input_dim >= 2:
            x[:, 1] = x2

        # Assign classes
        y = (i + j) % num_classes

        return x, y.astype(int)

    # 1. Generate training and evaluation data
    x_train, y_train = generate_data(12000)
    x_eval, y_eval = generate_data(3000)

    # 2. Build neural network
    width = max(64, 16 * num_classes)

    layers = [
        make_dense(input_dim, width, initialize_weights),
        make_activation('relu'),

        make_dense(width, width, initialize_weights),
        make_activation('relu'),

        make_dense(width, num_classes, initialize_weights)
    ]

    model = make_sequential(layers)

    # 3. Loss and optimizer
    loss_fn = make_loss('cross_entropy')

    optimizer = make_optimizer(
        model['params'],
        lr=0.03,
        kind='sgd'
    )

    # 4. Train
    history = train(
        model,
        loss_fn,
        optimizer,
        x_train,
        y_train,
        epochs=250,
        batch_size=256,
        seed=seed
    )

    # 5. Evaluate
    logits, _ = model['forward'](x_eval)

    predictions = np.argmax(logits, axis=1)

    accuracy = np.mean(predictions == y_eval)

    metrics = {
        'accuracy': float(accuracy),
        'x': x_eval,
        'y': y_eval
    }

    return model, metrics

# Step 13 - improve_generalization
def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline.

    Inputs:
      baseline_model_fn: zero-arg callable -> fresh untrained sequential model
        (dict with 'forward', 'backward', 'params') matching the data dims.
      x_train, y_train: training features (N, D) and int labels (N,).
      x_val, y_val: validation features (N_val, D) and int labels (N_val,).
      seed: int for deterministic training.

    Returns:
      dict with keys:
        'val_accuracy': float accuracy of the improved model on x_val/y_val
        'baseline_val_accuracy': float val accuracy of plain unregularized SGD
        'predictions': np.ndarray shape (N_val,) int preds from improved model
        'model': the trained improved model

    Required behavior:
      val_accuracy > baseline_val_accuracy
      predictions == argmax(model.forward(x_val), axis=1)
      val_accuracy == mean(predictions == y_val)
      predictions are non-constant (not a trivial single-class predictor)
    """
    # TODO: your approach here

def improve_generalization(baseline_model_fn, x_train, y_train,
                           x_val, y_val, seed=0):

    import copy

    # Ensure reproducible initialization where the factory uses NumPy's
    # global random generator.
    np.random.seed(seed)
    baseline_model = baseline_model_fn()

    # ------------------------------------------------
    # 1. Train plain unregularized baseline
    # ------------------------------------------------
    loss_fn = make_loss('cross_entropy')

    baseline_optimizer = make_optimizer(
        baseline_model['params'],
        lr=0.01,
        kind='sgd'
    )

    batch_size = min(64, len(x_train))

    train(
        baseline_model,
        loss_fn,
        baseline_optimizer,
        x_train,
        y_train,
        epochs=150,
        batch_size=batch_size,
        seed=seed
    )

    baseline_logits, _ = baseline_model['forward'](x_val)
    baseline_preds = np.argmax(baseline_logits, axis=1)

    baseline_accuracy = np.mean(baseline_preds == y_val)

    # ------------------------------------------------
    # 2. Create a fresh improved model
    # ------------------------------------------------
    np.random.seed(seed)
    model = baseline_model_fn()

    # Ordinary SGD optimizer
    base_optimizer = make_optimizer(
        model['params'],
        lr=0.01,
        kind='sgd'
    )

    # Weight decay wrapper
    weight_decay = 0.001

    def regularized_step(grads):

        # First perform the normal SGD update
        base_optimizer['step'](grads)

        # Then shrink weights slightly
        for layer_params in model['params']:
            if isinstance(layer_params, dict):
                if 'W' in layer_params:
                    layer_params['W'] -= (
                        0.01 * weight_decay * layer_params['W']
                    )

    optimizer = {'step': regularized_step}

    # ------------------------------------------------
    # 3. Train one epoch at a time
    # ------------------------------------------------
    best_accuracy = -1
    best_params = None
    patience = 25
    patience_count = 0

    for epoch in range(200):

        train(
            model,
            loss_fn,
            optimizer,
            x_train,
            y_train,
            epochs=1,
            batch_size=batch_size,
            seed=seed + epoch
        )

        # Evaluate on validation data
        logits, _ = model['forward'](x_val)
        predictions = np.argmax(logits, axis=1)

        accuracy = np.mean(predictions == y_val)

        # Save best parameters
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_params = copy.deepcopy(model['params'])
            patience_count = 0
        else:
            patience_count += 1

        # Early stopping
        if patience_count >= patience:
            break

    # ------------------------------------------------
    # 4. Restore best parameters
    # ------------------------------------------------
    for i, layer_params in enumerate(model['params']):
        for key in layer_params:
            layer_params[key][...] = best_params[i][key]

    # ------------------------------------------------
    # 5. Final evaluation
    # ------------------------------------------------
    logits, _ = model['forward'](x_val)
    predictions = np.argmax(logits, axis=1)

    val_accuracy = np.mean(predictions == y_val)

    return {
        'val_accuracy': float(val_accuracy),
        'baseline_val_accuracy': float(baseline_accuracy),
        'predictions': predictions,
        'model': model
    }

    pass

