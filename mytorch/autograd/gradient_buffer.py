import numpy as np


class GradientBuffer:
    """
    Stores one gradient per array, keyed by the address of the array's data.

    The buffer covers inputs and intermediate results. Parameters keep their
    gradients on the layer itself, for example ``Linear.dW``.
    """

    def __init__(self):
        self.memory = {}

    @staticmethod
    def get_memory_loc(np_array):
        return np_array.__array_interface__["data"][0]

    def is_in_memory(self, np_array):
        return self.get_memory_loc(np_array) in self.memory

    def add_spot(self, np_array):
        """Start tracking an array. An existing gradient is left untouched."""
        loc = self.get_memory_loc(np_array)
        if loc not in self.memory:
            self.memory[loc] = np.zeros(np_array.shape)
        elif self.memory[loc].shape != np_array.shape:
            raise ValueError("the same data is already tracked under a different shape")

    def update_param(self, np_array, gradient):
        """Accumulate, never overwrite: an array may feed several operations."""
        if gradient is None:
            return
        self._require(np_array)
        self.memory[self.get_memory_loc(np_array)] += gradient

    def get_param(self, np_array):
        self._require(np_array)
        return self.memory[self.get_memory_loc(np_array)]

    def set_param(self, np_array, gradient):
        self._require(np_array)
        self.memory[self.get_memory_loc(np_array)] = gradient

    def clear(self):
        self.memory = {}

    def _require(self, np_array):
        if not self.is_in_memory(np_array):
            raise KeyError("this array is not tracked by the gradient buffer")
