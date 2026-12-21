from .gradient_buffer import GradientBuffer


class Operation:
    """One recorded step of the forward pass."""

    def __init__(self, inputs, output, gradients_to_update, backward_operation):
        self.inputs = inputs
        self.output = output
        self.gradients_to_update = gradients_to_update
        self.backward_operation = backward_operation

    def __repr__(self):
        shapes = ", ".join(str(x.shape) for x in self.inputs)
        return f"Operation({self.backward_operation.__name__}: {shapes} -> {self.output.shape})"


class Autograd:
    """
    A tape. Layers record operations as they run and ``backward`` replays them in
    reverse, applying the chain rule at each step.
    """

    def __init__(self):
        self.gradient_buffer = GradientBuffer()
        self.operation_list = []

    def add_operation(self, inputs, output, gradients_to_update, backward_operation):
        """
        Record one operation.

        :param inputs: arrays used by the operation, exactly as they were used
            (pass ``W.T``, not ``W``, if the operation multiplied by ``W.T``)
        :param output: the resulting array
        :param gradients_to_update: one entry per input. ``None`` keeps the gradient
            in the gradient buffer. An array, such as ``layer.dW``, has the gradient
            added to it in place
        :param backward_operation: called as ``f(grad_output, *inputs)``; returns one
            gradient per input, or a bare array when there is a single input
        """
        if len(inputs) != len(gradients_to_update):
            raise ValueError("expected one gradients_to_update entry per input")

        for array in inputs:
            self.gradient_buffer.add_spot(array)
        self.operation_list.append(
            Operation(inputs, output, gradients_to_update, backward_operation))

    def backward(self, divergence):
        """Backpropagate from the last operation, whose output gradient is ``divergence``."""
        last = len(self.operation_list) - 1
        for index in range(last, -1, -1):
            operation = self.operation_list[index]
            if index == last:
                grad_output = divergence
            else:
                grad_output = self.gradient_buffer.get_param(operation.output)

            input_grads = operation.backward_operation(grad_output, *operation.inputs)
            if len(operation.inputs) == 1:
                input_grads = (input_grads,)

            for array, grad, target in zip(
                    operation.inputs, input_grads, operation.gradients_to_update):
                if target is None:
                    self.gradient_buffer.update_param(array, grad)
                else:
                    target += grad

    def zero_grad(self):
        """Forget the recorded operations and every buffered gradient."""
        self.gradient_buffer.clear()
        self.operation_list = []
