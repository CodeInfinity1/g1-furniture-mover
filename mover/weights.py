"""The file format for trained networks that src/network.cpp reads: named matrices, nothing else."""

import struct

import numpy as np


def save_weights(path, matrices):
    """matrices: name -> array with one or two dimensions. A vector becomes a matrix with one row."""
    with open(path, "wb") as file:
        file.write(struct.pack("<I", len(matrices)))
        for name, matrix in matrices.items():
            matrix = np.atleast_2d(np.asarray(matrix, dtype=np.float32))
            file.write(struct.pack("<I", len(name)) + name.encode())
            file.write(struct.pack("<II", *matrix.shape))
            file.write(matrix.tobytes())
